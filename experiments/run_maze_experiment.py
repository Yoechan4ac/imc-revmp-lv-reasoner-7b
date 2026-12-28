"""Numerical Experiment: Compressing Non-Markovian Maze Search into a Markov Policy.

Compares:
  0. Teacher (Non-Markovian Backtracking DFS with O(T) visited memory)
  1. Forward BC (Naive behavioral cloning on raw solved trajectories)
  2. Reverse-Time Markovian Projection (RevMP -> Reverse Rollout -> FwdMP, IMF)
  3. Log-Variance Objective (Replay-Buffer / Mixed Off+On-Policy LV on ALL logs)
  4. RevMP + Log-Variance (Hybrid: RevMP init + Off-Policy LV refinement)
"""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


# ---------------------------------------------------------------------------
# 1. 7x7 Dead-End Grid Maze Environment
# ---------------------------------------------------------------------------
MAZE_GRID = np.array(
    [
        [0, 0, 0, 0, 0, 0, 0],  # row 0: long dead-end to (0,6)->(2,6)
        [0, 1, 1, 0, 1, 1, 0],
        [0, 0, 0, 0, 1, 0, 0],  # row 2: dead-end pocket at (2,5)-(2,6)
        [1, 1, 0, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0],  # row 4: dead-end branch left to (4,0)->(6,0)
        [0, 1, 1, 0, 1, 1, 0],
        [0, 1, 0, 0, 0, 1, 0],  # row 6: dead-end at (6,0) and (6,2)-(6,4); Goal (6,6)
    ],
    dtype=int,
)

ROWS, COLS = MAZE_GRID.shape
START = (0, 0)
GOAL = (6, 6)
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # U, D, L, R


def build_env():
    states = [
        (r, c)
        for r in range(ROWS)
        for c in range(COLS)
        if MAZE_GRID[r, c] == 0
    ]
    state_to_idx = {s: i for i, s in enumerate(states)}
    n_states = len(states)
    adj = [[] for _ in range(n_states)]
    valid_mask = np.zeros((n_states, 4), dtype=bool)
    next_state = np.full((n_states, 4), -1, dtype=int)

    for i, (r, c) in enumerate(states):
        for a, (dr, dc) in enumerate(DIRS):
            nr, nc = r + dr, c + dc
            if 0 <= nr < ROWS and 0 <= nc < COLS and MAZE_GRID[nr, nc] == 0:
                j = state_to_idx[(nr, nc)]
                adj[i].append((a, j))
                valid_mask[i, a] = True
                next_state[i, a] = j

    start_idx = state_to_idx[START]
    goal_idx = state_to_idx[GOAL]

    dist_to_goal = np.full(n_states, 999, dtype=int)
    dist_to_goal[goal_idx] = 0
    q = deque([goal_idx])
    while q:
        u = q.popleft()
        for _, v in adj[u]:
            if dist_to_goal[v] > dist_to_goal[u] + 1:
                dist_to_goal[v] = dist_to_goal[u] + 1
                q.append(v)

    on_simple_path = set()

    def dfs_simple(u, visited):
        if u == goal_idx:
            on_simple_path.update(visited)
            return
        for _, v in adj[u]:
            if v not in visited:
                visited.add(v)
                dfs_simple(v, visited)
                visited.remove(v)

    dfs_simple(start_idx, {start_idx})
    dead_end_states = set(range(n_states)) - on_simple_path

    return {
        "states": states,
        "state_to_idx": state_to_idx,
        "n_states": n_states,
        "adj": adj,
        "valid_mask": valid_mask,
        "next_state": next_state,
        "start_idx": start_idx,
        "goal_idx": goal_idx,
        "dist_to_goal": dist_to_goal,
        "dead_end_states": dead_end_states,
    }


# ---------------------------------------------------------------------------
# 2. Non-Markovian Teacher: Randomized Backtracking DFS (uses visited memory)
# ---------------------------------------------------------------------------
def run_non_markov_search(env, rng: np.random.Generator, max_steps: int = 26):
    start = env["start_idx"]
    goal = env["goal_idx"]
    adj = env["adj"]

    curr = start
    visited = {start}
    stack = [start]
    traj_states = [curr]
    traj_actions = []

    for _ in range(max_steps):
        if curr == goal:
            break
        unvisited = [(a, nxt) for a, nxt in adj[curr] if nxt not in visited]
        if unvisited:
            a, nxt = unvisited[rng.integers(len(unvisited))]
            visited.add(nxt)
            stack.append(nxt)
            traj_actions.append(a)
            curr = nxt
            traj_states.append(curr)
        else:
            if len(stack) <= 1:
                break
            stack.pop()
            prev = stack[-1]
            back_a = next(a for a, nxt in adj[curr] if nxt == prev)
            traj_actions.append(back_a)
            curr = prev
            traj_states.append(curr)

    return {
        "states": traj_states,
        "actions": traj_actions,
        "solved": (curr == goal),
        "steps": len(traj_actions),
    }


# ---------------------------------------------------------------------------
# 3. Tabular Softmax Markov Policy + Rollout + Adam
# ---------------------------------------------------------------------------
def policy_probs(theta: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    masked = np.where(valid_mask, theta, -1e9)
    shifted = masked - np.max(masked, axis=1, keepdims=True)
    exps = np.where(valid_mask, np.exp(shifted), 0.0)
    return exps / np.sum(exps, axis=1, keepdims=True)


def rollout_markov_policy(env, theta: np.ndarray, rng: np.random.Generator, max_steps: int = 26):
    probs = policy_probs(theta, env["valid_mask"])
    next_state = env["next_state"]
    s = env["start_idx"]
    goal = env["goal_idx"]
    st = [s]
    ac = []
    for _ in range(max_steps):
        if s == goal:
            break
        a = int(rng.choice(4, p=probs[s]))
        ac.append(a)
        s = int(next_state[s, a])
        st.append(s)
    return {"states": st, "actions": ac, "solved": (s == goal), "steps": len(ac)}


def evaluate_policy(env, theta: np.ndarray, rng: np.random.Generator, n_episodes: int = 1000, max_steps: int = 30):
    probs = policy_probs(theta, env["valid_mask"])
    next_state = env["next_state"]
    start = env["start_idx"]
    goal = env["goal_idx"]
    dead_ends = env["dead_end_states"]

    solved_steps = []
    dead_end_hits = 0
    visit_counts = np.zeros(env["n_states"], dtype=float)

    for _ in range(n_episodes):
        s = start
        hit_dead = False
        visit_counts[s] += 1
        for step in range(1, max_steps + 1):
            if s == goal:
                solved_steps.append(step - 1)
                break
            a = int(rng.choice(4, p=probs[s]))
            s = int(next_state[s, a])
            visit_counts[s] += 1
            if s in dead_ends:
                hit_dead = True
            if s == goal:
                solved_steps.append(step)
                break
        if hit_dead:
            dead_end_hits += 1

    return {
        "solve_rate": 100.0 * len(solved_steps) / n_episodes,
        "mean_steps": float(np.mean(solved_steps)) if solved_steps else float("nan"),
        "dead_end_rate": 100.0 * dead_end_hits / n_episodes,
        "visit_freq": visit_counts / n_episodes,
    }


class Adam:
    def __init__(self, shape, lr=0.08, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = np.zeros(shape, dtype=float)
        self.v = np.zeros(shape, dtype=float)
        self.t = 0

    def step(self, params: np.ndarray, grad: np.ndarray) -> np.ndarray:
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1 - self.beta2) * (grad ** 2)
        m_hat = self.m / (1 - self.beta1 ** self.t)
        v_hat = self.v / (1 - self.beta2 ** self.t)
        return params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# ---------------------------------------------------------------------------
# Method 1: Naive Forward BC
# ---------------------------------------------------------------------------
def train_forward_bc(env, solved_trajs, n_epochs=120, lr=0.1, seed=0, init_theta=None):
    rng = np.random.default_rng(seed)
    theta = np.zeros((env["n_states"], 4), dtype=float) if init_theta is None else init_theta.copy()
    opt = Adam(theta.shape, lr=lr)
    valid_mask = env["valid_mask"]

    sa_counts = np.zeros((env["n_states"], 4), dtype=float)
    for tr in solved_trajs:
        for s, a in zip(tr["states"][:-1], tr["actions"]):
            sa_counts[s, a] += 1.0
    total_pairs = np.sum(sa_counts)

    history = []
    for ep in range(n_epochs):
        p = policy_probs(theta, valid_mask)
        s_counts = np.sum(sa_counts, axis=1, keepdims=True)
        grad = (s_counts * p - sa_counts) / total_pairs
        grad = np.where(valid_mask, grad, 0.0)
        theta = opt.step(theta, grad)
        if ep % 5 == 0 or ep == n_epochs - 1:
            ev = evaluate_policy(env, theta, rng, n_episodes=200, max_steps=30)
            history.append((ep, ev["solve_rate"], ev["mean_steps"]))
    return theta, history


# ---------------------------------------------------------------------------
# Method 2: Reverse-Time Markovian Projection (IMF)
# ---------------------------------------------------------------------------
def train_reverse_mp_imf(env, solved_trajs, n_imf_iters=3, n_rollouts=400, seed=0):
    rng = np.random.default_rng(seed)
    n_states = env["n_states"]
    valid_mask = env["valid_mask"]
    next_state = env["next_state"]
    start = env["start_idx"]
    goal = env["goal_idx"]
    opp = {0: 1, 1: 0, 2: 3, 3: 2}

    current_trajs = solved_trajs
    theta_fwd = np.zeros((n_states, 4), dtype=float)
    history = []

    for it in range(n_imf_iters):
        rev_counts = np.zeros((n_states, 4), dtype=float)
        for tr in current_trajs:
            for s, a, s_nxt in zip(tr["states"][:-1], tr["actions"], tr["states"][1:]):
                rev_counts[s_nxt, opp[a]] += 1.0

        rev_probs = np.zeros((n_states, 4), dtype=float)
        for s in range(n_states):
            row = rev_counts[s]
            if np.sum(row) > 0:
                rev_probs[s] = row / np.sum(row)
            else:
                rev_probs[s] = valid_mask[s].astype(float) / np.sum(valid_mask[s])

        rev_bridge_trajs = []
        for _ in range(n_rollouts):
            s = goal
            path = [s]
            for _step in range(30):
                if s == start:
                    break
                a_rev = int(rng.choice(4, p=rev_probs[s]))
                s = int(next_state[s, a_rev])
                if s in path:
                    path = path[: path.index(s) + 1]
                else:
                    path.append(s)
            if path[-1] == start:
                fwd_states = list(reversed(path))
                fwd_actions = [
                    next(a for a, nxt in env["adj"][u] if nxt == v)
                    for u, v in zip(fwd_states[:-1], fwd_states[1:])
                ]
                rev_bridge_trajs.append(
                    {"states": fwd_states, "actions": fwd_actions, "solved": True, "steps": len(fwd_actions)}
                )

        theta_fwd, sub_hist = train_forward_bc(
            env, rev_bridge_trajs, n_epochs=40, lr=0.12, seed=seed + it, init_theta=theta_fwd
        )
        for ep, sr, ms in sub_hist:
            history.append((it * 40 + ep, sr, ms))

        next_trajs = [
            tr for tr in (rollout_markov_policy(env, theta_fwd, rng, max_steps=30) for _ in range(n_rollouts))
            if tr["solved"]
        ]
        if next_trajs:
            current_trajs = next_trajs

    return theta_fwd, history


# ---------------------------------------------------------------------------
# Method 3: Log-Variance Objective (with Replay Buffer for P^v Support)
# ---------------------------------------------------------------------------
def train_log_variance(
    env,
    initial_trajs,
    init_theta: np.ndarray | None = None,
    use_replay_refresh: bool = True,
    n_epochs: int = 120,
    batch_size: int = 64,
    lr: float = 0.08,
    fail_penalty: float = 8.0,
    step_cost: float = 0.25,
    dist_cost: float = 0.6,
    seed: int = 0,
):
    """Optimize discrete-path Log-Variance Objective with exact analytical gradients.

    When `use_replay_refresh=True`, mixes current policy rollouts into the
    reference buffer P^v so that Markovian loops absent from the teacher DFS
    receive explicit support and penalty.
    """
    rng = np.random.default_rng(seed)
    n_states = env["n_states"]
    valid_mask = env["valid_mask"]
    dist_to_goal = env["dist_to_goal"]

    pi0 = valid_mask.astype(float) / np.sum(valid_mask, axis=1, keepdims=True)
    log_pi0 = np.where(valid_mask, np.log(np.maximum(pi0, 1e-12)), 0.0)

    def traj_meta(tr):
        ref_lp = sum(log_pi0[s, a] for s, a in zip(tr["states"][:-1], tr["actions"]))
        end_s = tr["states"][-1]
        if tr["solved"]:
            v_t = step_cost * tr["steps"]
        else:
            v_t = fail_penalty + dist_cost * dist_to_goal[end_s] + step_cost * tr["steps"]
        return ref_lp, v_t

    buffer = [(tr, *traj_meta(tr)) for tr in initial_trajs]
    max_buffer = 800

    theta = np.zeros((n_states, 4), dtype=float) if init_theta is None else init_theta.copy()
    opt = Adam(theta.shape, lr=lr)

    history = []
    lv_losses = []

    for ep in range(n_epochs):
        # Periodically add on-policy rollouts into P^v replay buffer
        if use_replay_refresh and ep > 0 and ep % 4 == 0:
            for _ in range(24):
                tr_new = rollout_markov_policy(env, theta, rng, max_steps=26)
                buffer.append((tr_new, *traj_meta(tr_new)))
            if len(buffer) > max_buffer:
                # Keep original teacher logs + newest policy rollouts
                buffer = buffer[: len(initial_trajs)] + buffer[-(max_buffer - len(initial_trajs)) :]

        idx = rng.choice(len(buffer), size=min(batch_size, len(buffer)), replace=False)
        p = policy_probs(theta, valid_mask)
        log_p = np.where(valid_mask, np.log(np.maximum(p, 1e-12)), 0.0)

        scores = np.zeros(len(idx), dtype=float)
        dS_list = []
        for b_i, t_i in enumerate(idx):
            tr, ref_lp, v_t = buffer[t_i]
            lp_u = 0.0
            dS = np.zeros_like(theta)
            for s, a in zip(tr["states"][:-1], tr["actions"]):
                lp_u += log_p[s, a]
                dS[s] -= p[s]
                dS[s, a] += 1.0
            scores[b_i] = (lp_u - ref_lp) + v_t
            dS_list.append(dS)

        mean_S = np.mean(scores)
        diff = scores - mean_S
        lv_loss = float(np.mean(diff ** 2))

        grad = np.zeros_like(theta)
        for b_i in range(len(idx)):
            grad += diff[b_i] * dS_list[b_i]
        grad *= (2.0 / len(idx))
        grad = np.where(valid_mask, grad, 0.0)

        theta = opt.step(theta, grad)
        lv_losses.append(lv_loss)

        if ep % 5 == 0 or ep == n_epochs - 1:
            ev = evaluate_policy(env, theta, rng, n_episodes=200, max_steps=30)
            history.append((ep, ev["solve_rate"], ev["mean_steps"]))

    return theta, history, lv_losses


# ---------------------------------------------------------------------------
# 4. Run Full Experiment & Plot
# ---------------------------------------------------------------------------
def main():
    env = build_env()
    rng = np.random.default_rng(42)

    shortest_dist = int(env["dist_to_goal"][env["start_idx"]])
    all_trajs = [run_non_markov_search(env, rng, max_steps=26) for _ in range(400)]
    solved_trajs = [t for t in all_trajs if t["solved"]]

    teacher_sr = 100.0 * len(solved_trajs) / len(all_trajs)
    teacher_steps = float(np.mean([t["steps"] for t in solved_trajs]))
    teacher_dead = 100.0 * np.mean(
        [any(s in env["dead_end_states"] for s in t["states"]) for t in all_trajs]
    )

    theta_bc, hist_bc = train_forward_bc(env, solved_trajs, n_epochs=120, lr=0.1, seed=1)
    theta_revmp, hist_revmp = train_reverse_mp_imf(env, solved_trajs, n_imf_iters=3, n_rollouts=400, seed=2)
    theta_lv_static, _hist_lv_s, _ = train_log_variance(
        env, all_trajs, init_theta=None, use_replay_refresh=False, n_epochs=120, batch_size=64, lr=0.08, seed=3
    )
    theta_lv_replay, hist_lv_r, _ = train_log_variance(
        env, all_trajs, init_theta=None, use_replay_refresh=True, n_epochs=120, batch_size=64, lr=0.08, seed=3
    )
    theta_hybrid, _hist_hyb, _ = train_log_variance(
        env, all_trajs, init_theta=theta_revmp, use_replay_refresh=True, n_epochs=60, batch_size=64, lr=0.05, seed=4
    )

    eval_rng = np.random.default_rng(999)
    res_bc = evaluate_policy(env, theta_bc, eval_rng, n_episodes=1000, max_steps=30)
    res_revmp = evaluate_policy(env, theta_revmp, eval_rng, n_episodes=1000, max_steps=30)
    res_lv_static = evaluate_policy(env, theta_lv_static, eval_rng, n_episodes=1000, max_steps=30)
    res_lv_replay = evaluate_policy(env, theta_lv_replay, eval_rng, n_episodes=1000, max_steps=30)
    res_hybrid = evaluate_policy(env, theta_hybrid, eval_rng, n_episodes=1000, max_steps=30)

    summary = {
        "shortest_path": shortest_dist,
        "teacher": {"solve_rate": teacher_sr, "mean_steps": teacher_steps, "dead_end_rate": teacher_dead},
        "forward_bc": {k: v for k, v in res_bc.items() if k != "visit_freq"},
        "reverse_mp": {k: v for k, v in res_revmp.items() if k != "visit_freq"},
        "lv_static_offpolicy": {k: v for k, v in res_lv_static.items() if k != "visit_freq"},
        "lv_replay_buffer": {k: v for k, v in res_lv_replay.items() if k != "visit_freq"},
        "revmp_plus_lv": {k: v for k, v in res_hybrid.items() if k != "visit_freq"},
    }
    print(json.dumps(summary, indent=2))

    # --- Plot Figure ---
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.linewidth": 0.8})
    fig = plt.figure(figsize=(14.5, 8.8), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15], hspace=0.38, wspace=0.28)

    colors = {
        "Teacher": "#6b7280",
        "Forward BC": "#ef4444",
        "RevMP (IMF)": "#2563eb",
        "LV (Replay)": "#059669",
        "RevMP + LV": "#7c3aed",
    }

    labels = ["Teacher\n(O(T))", "Forward\nBC", "RevMP\n(IMF)", "Log-Var\n(Replay)", "RevMP +\nLog-Var"]
    solve_vals = [teacher_sr, res_bc["solve_rate"], res_revmp["solve_rate"], res_lv_replay["solve_rate"], res_hybrid["solve_rate"]]
    bar_colors = [colors["Teacher"], colors["Forward BC"], colors["RevMP (IMF)"], colors["LV (Replay)"], colors["RevMP + LV"]]

    # Panel A: Solve Rate
    ax1 = fig.add_subplot(gs[0, 0])
    bars = ax1.bar(labels, solve_vals, color=bar_colors, width=0.58)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Solve Rate (%)")
    ax1.set_title("A. Solve Rate (1,000 Eval Rollouts)", fontweight="bold", pad=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="x", labelsize=8.5)
    for b, v in zip(bars, solve_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel B: Mean Steps to Goal
    ax2 = fig.add_subplot(gs[0, 1])
    step_vals = [teacher_steps, res_bc["mean_steps"], res_revmp["mean_steps"], res_lv_replay["mean_steps"], res_hybrid["mean_steps"]]
    bars2 = ax2.bar(labels, step_vals, color=bar_colors, width=0.58)
    ax2.axhline(shortest_dist, color="#111827", linestyle=":", linewidth=1.4, label=f"Optimal shortest ({shortest_dist} steps)")
    ax2.set_ylim(0, max(step_vals) * 1.24)
    ax2.set_ylabel("Mean Steps (Solved)")
    ax2.set_title("B. Path Compression Efficiency", fontweight="bold", pad=8)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="x", labelsize=8.5)
    for b, v in zip(bars2, step_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.45, f"{v:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel C: Learning Curves
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot([x[0] for x in hist_bc], [x[1] for x in hist_bc], color=colors["Forward BC"], lw=2.0, label="Forward BC")
    ax3.plot([x[0] for x in hist_revmp], [x[1] for x in hist_revmp], color=colors["RevMP (IMF)"], lw=2.0, label="RevMP (IMF)")
    ax3.plot([x[0] for x in hist_lv_r], [x[1] for x in hist_lv_r], color=colors["LV (Replay)"], lw=2.0, label="Log-Variance (Replay)")
    ax3.set_ylim(0, 108)
    ax3.set_xlabel("Training Step / Epoch")
    ax3.set_ylabel("Solve Rate (%)")
    ax3.set_title("C. Training Dynamics (O(1) Markov Policies)", fontweight="bold", pad=8)
    ax3.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    # Bottom Row: Maze Visitation Heatmaps + Greedy Policy Arrows
    def draw_maze_policy(ax, title, visit_freq, theta, dead_rate):
        grid_img = np.zeros((ROWS, COLS))
        for i, (r, c) in enumerate(env["states"]):
            grid_img[r, c] = visit_freq[i]
        masked = np.ma.masked_where(MAZE_GRID == 1, grid_img)
        cmap = plt.cm.YlGnBu.copy()
        cmap.set_bad(color="#1f2937")
        ax.imshow(masked, cmap=cmap, vmin=0, vmax=max(1.2, np.max(visit_freq)))

        probs = policy_probs(theta, env["valid_mask"])
        for i, (r, c) in enumerate(env["states"]):
            if (r, c) == GOAL:
                continue
            best_a = int(np.argmax(probs[i]))
            dr, dc = DIRS[best_a]
            conf = probs[i, best_a]
            ax.arrow(
                c - 0.16 * dc, r - 0.16 * dr,
                0.30 * dc, 0.30 * dr,
                head_width=0.18, head_length=0.16,
                fc="#111827" if conf > 0.5 else "#6b7280",
                ec="none", alpha=min(1.0, 0.45 + 0.55 * conf),
            )

        for i in env["dead_end_states"]:
            r, c = env["states"][i]
            ax.add_patch(Rectangle((c - 0.48, r - 0.48), 0.96, 0.96, fill=False, edgecolor="#ef4444", lw=1.1, ls="--", alpha=0.65))
        ax.text(START[1], START[0], "S", ha="center", va="center", color="#dc2626", fontweight="bold", fontsize=11)
        ax.text(GOAL[1], GOAL[0], "G", ha="center", va="center", color="#047857", fontweight="bold", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{title}\n(Dead-end entry: {dead_rate:.1f}%)", fontweight="bold", fontsize=10, pad=6)

    draw_maze_policy(fig.add_subplot(gs[1, 0]), "D. Forward BC Visitation", res_bc["visit_freq"], theta_bc, res_bc["dead_end_rate"])
    draw_maze_policy(fig.add_subplot(gs[1, 1]), "E. RevMP (IMF) Visitation", res_revmp["visit_freq"], theta_revmp, res_revmp["dead_end_rate"])
    draw_maze_policy(fig.add_subplot(gs[1, 2]), "F. Log-Variance (Replay) Visitation", res_lv_replay["visit_freq"], theta_lv_replay, res_lv_replay["dead_end_rate"])

    fig.suptitle(
        "Compressing Non-Markovian Maze Search into O(1)-Memory Markov Policies",
        fontsize=13.5, fontweight="bold", y=0.98,
    )

    out_path = Path("artifacts/file_generation/ttl=63d/output/markov_compression_experiment.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    print(f"Saved figure to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
