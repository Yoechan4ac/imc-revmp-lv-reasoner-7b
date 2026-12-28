"""Neural Generalization Experiment: NumPy MLP Markov Policy on Unseen Procedural Mazes.

Procedurally generates 60 unique 7x7 braided dead-end mazes (40 train, 20 strictly
unseen test). Trains a 2-layer NumPy MLP Markov policy pi_theta(a | phi(x_t, x_0))
using exact analytical backpropagation + Adam under:
  1. Forward BC (all solved teacher logs)
  2. Filtered BC (top 20% shortest solved logs)
  3. Loop-Erased BC (loop-erased solved logs)
  4. Reverse-Time MP (IMF)
  5. RevMP + Log-Variance (Replay Buffer on train mazes using solved + failed logs)

Evaluates generalization to the 20 held-out unseen test mazes (3 random seeds).
"""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # U, D, L, R
OPP = {0: 1, 1: 0, 2: 3, 3: 2}


# ---------------------------------------------------------------------------
# 1. Procedural 7x7 Braided Dead-End Maze Generator
# ---------------------------------------------------------------------------
def generate_braided_maze(rng: np.random.Generator, size: int = 7, extra_openings: int = 3) -> np.ndarray:
    """Generate a random 7x7 maze with both dead-ends and multiple routes."""
    grid = np.ones((size, size), dtype=int)

    # Randomized recursive backtracker on odd/even grid cells (0, 2, 4, 6)
    def carve(r: int, c: int):
        grid[r, c] = 0
        dirs = [(-2, 0), (2, 0), (0, -2), (0, 2)]
        order = rng.permutation(4)
        for idx in order:
            dr, dc = dirs[idx]
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size and grid[nr, nc] == 1:
                grid[r + dr // 2, c + dc // 2] = 0
                carve(nr, nc)

    carve(0, 0)
    grid[size - 1, size - 1] = 0

    # Add a few extra wall openings to create cycles / multiple routes alongside dead-ends
    wall_candidates = [
        (r, c)
        for r in range(size)
        for c in range(size)
        if grid[r, c] == 1
        and (
            (0 < r < size - 1 and grid[r - 1, c] == 0 and grid[r + 1, c] == 0)
            or (0 < c < size - 1 and grid[r, c - 1] == 0 and grid[r, c + 1] == 0)
        )
    ]
    if wall_candidates:
        pick = rng.choice(len(wall_candidates), size=min(extra_openings, len(wall_candidates)), replace=False)
        for idx in pick:
            r, c = wall_candidates[idx]
            grid[r, c] = 0

    return grid


def build_maze_env(grid: np.ndarray):
    rows, cols = grid.shape
    start = (0, 0)
    goal = (rows - 1, cols - 1)
    states = [(r, c) for r in range(rows) for c in range(cols) if grid[r, c] == 0]
    state_to_idx = {s: i for i, s in enumerate(states)}
    n_states = len(states)
    adj = [[] for _ in range(n_states)]
    valid_mask = np.zeros((n_states, 4), dtype=bool)
    next_state = np.full((n_states, 4), -1, dtype=int)

    for i, (r, c) in enumerate(states):
        for a, (dr, dc) in enumerate(DIRS):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == 0:
                j = state_to_idx[(nr, nc)]
                adj[i].append((a, j))
                valid_mask[i, a] = True
                next_state[i, a] = j

    start_idx = state_to_idx[start]
    goal_idx = state_to_idx[goal]

    dist_to_goal = np.full(n_states, 999, dtype=int)
    dist_to_goal[goal_idx] = 0
    q = deque([goal_idx])
    while q:
        u = q.popleft()
        for _, v in adj[u]:
            if dist_to_goal[v] > dist_to_goal[u] + 1:
                dist_to_goal[v] = dist_to_goal[u] + 1
                q.append(v)

    # Precompute strictly Markovian O(1) feature vector phi(x_t, x_0) for every state (dim = 28)
    feats = np.zeros((n_states, 28), dtype=float)
    gr, gc = goal
    for i, (r, c) in enumerate(states):
        f = []
        # 1. Goal-relative vector (3)
        f.extend([(gr - r) / rows, (gc - c) / cols, (abs(gr - r) + abs(gc - c)) / (rows + cols)])
        # 2. Local 3x3 wall window (9)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = r + dr, c + dc
                is_wall = 1.0 if not (0 <= nr < rows and 0 <= nc < cols) or grid[nr, nc] == 1 else 0.0
                f.append(is_wall)
        # 3. Per-direction Markovian lookahead features (4 x 4 = 16)
        cur_manh = abs(gr - r) + abs(gc - c)
        for a, (dr, dc) in enumerate(DIRS):
            if not valid_mask[i, a]:
                f.extend([0.0, 0.0, 0.0, 0.0])
            else:
                j = next_state[i, a]
                nr, nc = states[j]
                is_valid = 1.0
                deg = len(adj[j]) / 4.0
                # 2-step forward reachability excluding immediate return to i
                two_step = set()
                for _, k in adj[j]:
                    if k != i:
                        two_step.add(k)
                        for _, m in adj[k]:
                            if m != i and m != j:
                                two_step.add(m)
                reach2 = min(len(two_step), 6) / 6.0
                # Goal progress indicator (+1 if closer, -1 if farther)
                nxt_manh = abs(gr - nr) + abs(gc - nc)
                prog = 1.0 if nxt_manh < cur_manh else (-1.0 if nxt_manh > cur_manh else 0.0)
                if j == goal_idx:
                    deg = 1.0
                    reach2 = 1.0
                    prog = 2.0
                f.extend([is_valid, deg, reach2, prog])
        feats[i] = np.array(f, dtype=float)

    return {
        "grid": grid,
        "states": states,
        "n_states": n_states,
        "adj": adj,
        "valid_mask": valid_mask,
        "next_state": next_state,
        "start_idx": start_idx,
        "goal_idx": goal_idx,
        "dist_to_goal": dist_to_goal,
        "feats": feats,
    }


def generate_maze_dataset(n_train: int = 40, n_test: int = 20, seed: int = 0):
    rng = np.random.default_rng(seed)
    seen_hashes = set()
    envs = []
    while len(envs) < n_train + n_test:
        grid = generate_braided_maze(rng, size=7, extra_openings=3)
        h = grid.tobytes()
        if h in seen_hashes:
            continue
        env = build_maze_env(grid)
        # Ensure connected & non-trivial shortest path
        if 12 <= env["dist_to_goal"][env["start_idx"]] <= 22:
            seen_hashes.add(h)
            envs.append(env)
    return envs[:n_train], envs[n_train:]


# ---------------------------------------------------------------------------
# 2. Non-Markovian DFS Teacher
# ---------------------------------------------------------------------------
def run_dfs_teacher(env, rng: np.random.Generator, max_steps: int = 28):
    start = env["start_idx"]
    goal = env["goal_idx"]
    adj = env["adj"]
    curr = start
    visited = {start}
    stack = [start]
    st = [curr]
    ac = []
    for _ in range(max_steps):
        if curr == goal:
            break
        unvisited = [(a, nxt) for a, nxt in adj[curr] if nxt not in visited]
        if unvisited:
            a, nxt = unvisited[rng.integers(len(unvisited))]
            visited.add(nxt)
            stack.append(nxt)
            ac.append(a)
            curr = nxt
            st.append(curr)
        else:
            if len(stack) <= 1:
                break
            stack.pop()
            prev = stack[-1]
            back_a = next(a for a, nxt in adj[curr] if nxt == prev)
            ac.append(back_a)
            curr = prev
            st.append(curr)
    return {"env": env, "states": st, "actions": ac, "solved": (curr == goal), "steps": len(ac)}


def loop_erase(tr: dict) -> dict:
    env = tr["env"]
    path = []
    for s in tr["states"]:
        if s in path:
            path = path[: path.index(s) + 1]
        else:
            path.append(s)
    actions = [next(a for a, nxt in env["adj"][u] if nxt == v) for u, v in zip(path[:-1], path[1:])]
    return {"env": env, "states": path, "actions": actions, "solved": tr["solved"], "steps": len(actions)}


# ---------------------------------------------------------------------------
# 3. 2-Layer NumPy MLP Markov Policy + Exact Backprop + Adam
# ---------------------------------------------------------------------------
class MLPMarkovPolicy:
    """2-layer ReLU MLP: R^28 -> R^64 -> R^4 (masked softmax)."""

    def __init__(self, in_dim: int = 28, hidden_dim: int = 64, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / in_dim), size=(in_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim, dtype=float)
        self.W2 = rng.normal(0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, 4))
        self.b2 = np.zeros(4, dtype=float)

    def clone(self) -> "MLPMarkovPolicy":
        p = MLPMarkovPolicy.__new__(MLPMarkovPolicy)
        p.W1 = self.W1.copy()
        p.b1 = self.b1.copy()
        p.W2 = self.W2.copy()
        p.b2 = self.b2.copy()
        return p

    def forward(self, X: np.ndarray, valid_mask: np.ndarray):
        """Return (probs, cache) for batch X of shape (N, 28)."""
        z1 = X @ self.W1 + self.b1
        h1 = np.maximum(0.0, z1)
        logits = h1 @ self.W2 + self.b2
        masked = np.where(valid_mask, logits, -1e9)
        shifted = masked - np.max(masked, axis=1, keepdims=True)
        exps = np.where(valid_mask, np.exp(shifted), 0.0)
        probs = exps / np.sum(exps, axis=1, keepdims=True)
        return probs, (X, z1, h1, probs, valid_mask)

    def backward_from_dlogits(self, dlogits: np.ndarray, cache) -> dict[str, np.ndarray]:
        X, z1, h1, _probs, valid_mask = cache
        dlogits = np.where(valid_mask, dlogits, 0.0)
        dW2 = h1.T @ dlogits
        db2 = np.sum(dlogits, axis=0)
        dh1 = dlogits @ self.W2.T
        dz1 = np.where(z1 > 0.0, dh1, 0.0)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def probs_for_env(self, env) -> np.ndarray:
        probs, _ = self.forward(env["feats"], env["valid_mask"])
        return probs


class MLPAdam:
    def __init__(self, policy: MLPMarkovPolicy, lr: float = 0.008, weight_decay: float = 1e-4):
        self.lr = lr
        self.wd = weight_decay
        self.m = {k: np.zeros_like(getattr(policy, k)) for k in ("W1", "b1", "W2", "b2")}
        self.v = {k: np.zeros_like(getattr(policy, k)) for k in ("W1", "b1", "W2", "b2")}
        self.t = 0

    def step(self, policy: MLPMarkovPolicy, grads: dict[str, np.ndarray]):
        self.t += 1
        for k in ("W1", "b1", "W2", "b2"):
            g = grads[k]
            if k.startswith("W"):
                g = g + self.wd * getattr(policy, k)
            # Clip gradient norm per tensor for stability
            gn = np.linalg.norm(g)
            if gn > 5.0:
                g = g * (5.0 / gn)
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * (g ** 2)
            m_hat = self.m[k] / (1 - 0.9 ** self.t)
            v_hat = self.v[k] / (1 - 0.999 ** self.t)
            setattr(policy, k, getattr(policy, k) - self.lr * m_hat / (np.sqrt(v_hat) + 1e-8))


def rollout_mlp(env, policy: MLPMarkovPolicy, rng: np.random.Generator, max_steps: int = 30, eps_explore: float = 0.0, greedy: bool = False):
    probs = policy.probs_for_env(env)
    valid_mask = env["valid_mask"]
    next_state = env["next_state"]
    s = env["start_idx"]
    goal = env["goal_idx"]
    st = [s]
    ac = []
    for _ in range(max_steps):
        if s == goal:
            break
        if eps_explore > 0.0 and rng.random() < eps_explore:
            va = np.flatnonzero(valid_mask[s])
            a = int(va[rng.integers(len(va))])
        elif greedy:
            a = int(np.argmax(probs[s]))
        else:
            a = int(rng.choice(4, p=probs[s]))
        ac.append(a)
        s = int(next_state[s, a])
        st.append(s)
    return {"env": env, "states": st, "actions": ac, "solved": (s == goal), "steps": len(ac)}


def evaluate_on_envs(envs: list[dict], policy: MLPMarkovPolicy, rng: np.random.Generator, rollouts_per_env: int = 15, max_steps: int = 30):
    solved_steps = []
    optimal_ratios = []
    total_eps = len(envs) * rollouts_per_env
    for env in envs:
        opt_len = env["dist_to_goal"][env["start_idx"]]
        probs = policy.probs_for_env(env)
        next_state = env["next_state"]
        start = env["start_idx"]
        goal = env["goal_idx"]
        for _ in range(rollouts_per_env):
            s = start
            for step in range(1, max_steps + 1):
                a = int(rng.choice(4, p=probs[s]))
                s = int(next_state[s, a])
                if s == goal:
                    solved_steps.append(step)
                    optimal_ratios.append(step / opt_len)
                    break
    return {
        "solve_rate": 100.0 * len(solved_steps) / total_eps,
        "mean_steps": float(np.mean(solved_steps)) if solved_steps else float("nan"),
        "opt_ratio": float(np.mean(optimal_ratios)) if optimal_ratios else float("nan"),
    }


# ---------------------------------------------------------------------------
# 4. Training Methods (all sharing the exact same 2-layer MLP architecture)
# ---------------------------------------------------------------------------
def train_mlp_bc(trajs: list[dict], n_steps: int = 350, batch_size: int = 128, lr: float = 0.008, seed: int = 0, init_policy: MLPMarkovPolicy | None = None):
    rng = np.random.default_rng(seed)
    policy = MLPMarkovPolicy(seed=seed) if init_policy is None else init_policy.clone()
    if not trajs:
        return policy

    X_list, mask_list, y_list = [], [], []
    for tr in trajs:
        env = tr["env"]
        for s, a in zip(tr["states"][:-1], tr["actions"]):
            X_list.append(env["feats"][s])
            mask_list.append(env["valid_mask"][s])
            y_list.append(a)
    X_all = np.array(X_list, dtype=float)
    M_all = np.array(mask_list, dtype=bool)
    y_all = np.array(y_list, dtype=int)
    n_samples = len(y_all)

    opt = MLPAdam(policy, lr=lr)
    for _ in range(n_steps):
        idx = rng.choice(n_samples, size=min(batch_size, n_samples), replace=False)
        probs, cache = policy.forward(X_all[idx], M_all[idx])
        dlogits = probs.copy()
        dlogits[np.arange(len(idx)), y_all[idx]] -= 1.0
        dlogits /= len(idx)
        grads = policy.backward_from_dlogits(dlogits, cache)
        opt.step(policy, grads)
    return policy


def train_mlp_revmp(train_envs: list[dict], solved_trajs: list[dict], seed: int = 0):
    """Per-train-map Reverse-Time Markovian Projection -> Clean Bridge Rollouts -> MLP Forward MP."""
    rng = np.random.default_rng(seed)
    by_env: dict[int, list[dict]] = {}
    for tr in solved_trajs:
        by_env.setdefault(id(tr["env"]), []).append(tr)

    clean_trajs = []
    for env in train_envs:
        trs = by_env.get(id(env), [])
        if not trs:
            continue
        n_states = env["n_states"]
        valid_mask = env["valid_mask"]
        next_state = env["next_state"]
        start = env["start_idx"]
        goal = env["goal_idx"]

        rev_counts = np.zeros((n_states, 4), dtype=float)
        for tr in trs:
            for s, a, s_nxt in zip(tr["states"][:-1], tr["actions"], tr["states"][1:]):
                rev_counts[s_nxt, OPP[a]] += 1.0
        rev_probs = np.zeros((n_states, 4), dtype=float)
        for s in range(n_states):
            row = rev_counts[s]
            rev_probs[s] = (row / np.sum(row)) if np.sum(row) > 0 else (valid_mask[s].astype(float) / np.sum(valid_mask[s]))

        # Reverse rollouts from GOAL -> START with loop erasure
        for _ in range(25):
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
                fwd_s = list(reversed(path))
                fwd_a = [next(a for a, nxt in env["adj"][u] if nxt == v) for u, v in zip(fwd_s[:-1], fwd_s[1:])]
                clean_trajs.append({"env": env, "states": fwd_s, "actions": fwd_a, "solved": True, "steps": len(fwd_a)})

    return train_mlp_bc(clean_trajs, n_steps=400, batch_size=128, lr=0.008, seed=seed)


def train_mlp_log_variance(
    train_envs: list[dict],
    initial_trajs: list[dict],
    init_policy: MLPMarkovPolicy | None = None,
    n_steps: int = 320,
    envs_per_step: int = 4,
    trajs_per_env: int = 12,
    lr: float = 0.004,
    fail_penalty: float = 10.0,
    step_cost: float = 0.35,
    dist_cost: float = 0.85,
    eps_explore: float = 0.12,
    seed: int = 0,
):
    """Per-problem-grouped Log-Variance Objective with Replay Buffer for an MLP policy."""
    rng = np.random.default_rng(seed)
    policy = MLPMarkovPolicy(seed=seed) if init_policy is None else init_policy.clone()
    opt = MLPAdam(policy, lr=lr)

    # Precompute uniform reference log-probs per env
    ref_log_pi0 = {}
    for env in train_envs:
        vm = env["valid_mask"]
        pi0 = vm.astype(float) / np.sum(vm, axis=1, keepdims=True)
        ref_log_pi0[id(env)] = np.where(vm, np.log(np.maximum(pi0, 1e-12)), 0.0)

    def make_entry(tr):
        env = tr["env"]
        lp0 = ref_log_pi0[id(env)]
        ref_lp = sum(lp0[s, a] for s, a in zip(tr["states"][:-1], tr["actions"]))
        end_s = tr["states"][-1]
        if tr["solved"]:
            v_t = step_cost * tr["steps"]
        else:
            v_t = fail_penalty + dist_cost * env["dist_to_goal"][end_s] + step_cost * tr["steps"]
        return (tr, ref_lp, v_t)

    # Group replay buffer by training maze x_0 (Proposition 1: variance per problem x_0!)
    buffers: dict[int, list] = {id(env): [] for env in train_envs}
    for tr in initial_trajs:
        buffers[id(tr["env"])].append(make_entry(tr))

    max_per_env = 40

    for step in range(n_steps):
        # Refresh replay buffer on a subset of training mazes
        if step % 3 == 0:
            cur_eps = eps_explore * max(0.15, 1.0 - step / n_steps)
            refresh_ids = rng.choice(len(train_envs), size=min(8, len(train_envs)), replace=False)
            for e_idx in refresh_ids:
                env = train_envs[e_idx]
                buf = buffers[id(env)]
                for _ in range(4):
                    tr_new = rollout_mlp(env, policy, rng, max_steps=28, eps_explore=cur_eps)
                    buf.append(make_entry(tr_new))
                if len(buf) > max_per_env:
                    buffers[id(env)] = buf[:10] + buf[-(max_per_env - 10) :]

        # Sample `envs_per_step` training mazes and compute per-maze LV loss + exact gradient
        chosen_envs = rng.choice(len(train_envs), size=envs_per_step, replace=False)
        total_grads = {k: np.zeros_like(getattr(policy, k)) for k in ("W1", "b1", "W2", "b2")}
        valid_groups = 0

        for e_idx in chosen_envs:
            env = train_envs[e_idx]
            buf = buffers[id(env)]
            if len(buf) < 2:
                continue
            b_idx = rng.choice(len(buf), size=min(trajs_per_env, len(buf)), replace=False)
            batch_entries = [buf[i] for i in b_idx]

            # Vectorize all transitions in this maze's trajectory batch
            X_b, M_b, a_b, traj_slices = [], [], [], []
            cursor = 0
            for tr, _, _ in batch_entries:
                L = len(tr["actions"])
                for s, a in zip(tr["states"][:-1], tr["actions"]):
                    X_b.append(env["feats"][s])
                    M_b.append(env["valid_mask"][s])
                    a_b.append(a)
                traj_slices.append((cursor, cursor + L))
                cursor += L
            if cursor == 0:
                continue

            X_arr = np.array(X_b, dtype=float)
            M_arr = np.array(M_b, dtype=bool)
            a_arr = np.array(a_b, dtype=int)
            probs, cache = policy.forward(X_arr, M_arr)
            chosen_p = np.maximum(probs[np.arange(cursor), a_arr], 1e-12)
            chosen_lp = np.log(chosen_p)

            B = len(batch_entries)
            scores = np.zeros(B, dtype=float)
            for i, ((start_c, end_c), (_, ref_lp, v_t)) in enumerate(zip(traj_slices, batch_entries)):
                lp_u = float(np.sum(chosen_lp[start_c:end_c]))
                scores[i] = (lp_u - ref_lp) + v_t

            diff = scores - np.mean(scores)
            # d L_LV / d logits_t = (2 / B) * diff_i * (e_{a_t} - probs_t)
            # Note: since we MINIMIZE Var(S) and d S_i / d logits_t = e_{a_t} - probs_t,
            # d L_LV / d logits_t = (2 / B) * diff_i * (e_{a_t} - probs_t)
            dlogits = np.zeros_like(probs)
            for i, (start_c, end_c) in enumerate(traj_slices):
                if end_c > start_c:
                    w = (2.0 / B) * diff[i]
                    dlogits[start_c:end_c] = -w * probs[start_c:end_c]
                    dlogits[np.arange(start_c, end_c), a_arr[start_c:end_c]] += w

            grads = policy.backward_from_dlogits(dlogits, cache)
            for k in total_grads:
                total_grads[k] += grads[k]
            valid_groups += 1

        if valid_groups > 0:
            for k in total_grads:
                total_grads[k] /= valid_groups
            opt.step(policy, total_grads)

    return policy


# ---------------------------------------------------------------------------
# 5. Run 3-Seed Procedural Generalization Benchmark & Plot
# ---------------------------------------------------------------------------
def main():
    seeds = [1, 2, 3]
    methods = ["forward_bc", "filtered_bc", "loop_erased_bc", "reverse_mp", "revmp_plus_lv"]
    agg = {
        m: {"train_sr": [], "test_sr": [], "test_steps": [], "test_ratio": []}
        for m in methods
    }
    teacher_train_srs = []
    teacher_test_srs = []

    for seed in seeds:
        train_envs, test_envs = generate_maze_dataset(n_train=40, n_test=20, seed=100 + seed)
        rng = np.random.default_rng(200 + seed)

        # Collect 10 non-Markovian DFS rollouts per training maze (= 400 teacher logs)
        all_train_trajs = [
            run_dfs_teacher(env, rng, max_steps=28)
            for env in train_envs
            for _ in range(10)
        ]
        solved_train = [t for t in all_train_trajs if t["solved"]]
        teacher_train_srs.append(100.0 * len(solved_train) / len(all_train_trajs))

        # Teacher baseline on unseen test mazes (same 28-step budget, O(T) memory)
        test_teacher_trajs = [
            run_dfs_teacher(env, rng, max_steps=28)
            for env in test_envs
            for _ in range(15)
        ]
        teacher_test_srs.append(100.0 * np.mean([t["solved"] for t in test_teacher_trajs]))

        # Train 5 MLP Markov policies
        pol_bc = train_mlp_bc(solved_train, n_steps=350, seed=seed)

        # Filtered BC: top 20% shortest solved per train maze (or globally shortest 20%)
        ordered = sorted(solved_train, key=lambda t: t["steps"] / t["env"]["dist_to_goal"][t["env"]["start_idx"]])
        pol_fbc = train_mlp_bc(ordered[: max(1, int(0.20 * len(ordered)))], n_steps=350, seed=seed)

        pol_lebc = train_mlp_bc([loop_erase(t) for t in solved_train], n_steps=350, seed=seed)
        pol_revmp = train_mlp_revmp(train_envs, solved_train, seed=seed)
        pol_hyb = train_mlp_log_variance(
            train_envs, all_train_trajs, init_policy=pol_revmp, n_steps=320, seed=seed
        )

        ev_rng = np.random.default_rng(900 + seed)
        for m, pol in [
            ("forward_bc", pol_bc),
            ("filtered_bc", pol_fbc),
            ("loop_erased_bc", pol_lebc),
            ("reverse_mp", pol_revmp),
            ("revmp_plus_lv", pol_hyb),
        ]:
            tr_ev = evaluate_on_envs(train_envs, pol, ev_rng, rollouts_per_env=10, max_steps=30)
            te_ev = evaluate_on_envs(test_envs, pol, ev_rng, rollouts_per_env=20, max_steps=30)
            agg[m]["train_sr"].append(tr_ev["solve_rate"])
            agg[m]["test_sr"].append(te_ev["solve_rate"])
            agg[m]["test_steps"].append(te_ev["mean_steps"])
            agg[m]["test_ratio"].append(te_ev["opt_ratio"])

    summary = {
        "n_train_mazes": 40,
        "n_unseen_test_mazes": 20,
        "teacher_train_sr": float(np.mean(teacher_train_srs)),
        "teacher_unseen_test_sr": float(np.mean(teacher_test_srs)),
        "methods": {
            m: {
                "train_sr_mean": float(np.mean(agg[m]["train_sr"])),
                "test_sr_mean": float(np.mean(agg[m]["test_sr"])),
                "test_sr_std": float(np.std(agg[m]["test_sr"])),
                "test_steps_mean": float(np.mean(agg[m]["test_steps"])),
                "test_opt_ratio": float(np.mean(agg[m]["test_ratio"])),
            }
            for m in methods
        },
    }
    print(json.dumps(summary, indent=2))

    # --- Plot 1x3 Generalization Figure ---
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.linewidth": 0.8})
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    plt.subplots_adjust(wspace=0.28)

    labels = ["Forward\nBC", "Filtered BC\n(Top 20%)", "Loop-Erased\nBC", "RevMP\n(IMF)", "RevMP +\nLog-Var"]
    palette = ["#ef4444", "#f59e0b", "#06b6d4", "#2563eb", "#7c3aed"]
    x = np.arange(len(methods))

    # Panel A: Train vs Unseen Test Solve Rate
    ax = axes[0]
    tr_vals = [summary["methods"][m]["train_sr_mean"] for m in methods]
    te_vals = [summary["methods"][m]["test_sr_mean"] for m in methods]
    te_stds = [summary["methods"][m]["test_sr_std"] for m in methods]
    w = 0.36
    b1 = ax.bar(x - w / 2, tr_vals, width=w, color="#94a3b8", label="Train Mazes (40)")
    b2 = ax.bar(x + w / 2, te_vals, width=w, yerr=te_stds, capsize=3, color=palette, label="Unseen Test Mazes (20)")
    ax.axhline(summary["teacher_unseen_test_sr"], color="#475569", ls="--", lw=1.2, label=f"Teacher DFS ({summary['teacher_unseen_test_sr']:.1f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Solve Rate (%, 3-Seed Mean)")
    ax.set_title("A. Train vs. Unseen Test Generalization", fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, v in zip(b2, te_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 3.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    # Panel B: Unseen Test Mean Steps
    ax = axes[1]
    st_vals = [summary["methods"][m]["test_steps_mean"] for m in methods]
    bars = ax.bar(labels, st_vals, color=palette, width=0.55)
    ax.set_ylim(0, max(st_vals) * 1.22)
    ax.set_ylabel("Mean Steps to Goal (Unseen Mazes)")
    ax.set_title("B. Unseen Maze Path Length", fontweight="bold", pad=8)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=8.5)
    for bar, v in zip(bars, st_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel C: Optimality Ratio (Steps / Shortest Path on Unseen Mazes)
    ax = axes[2]
    rat_vals = [summary["methods"][m]["test_opt_ratio"] for m in methods]
    bars3 = ax.bar(labels, rat_vals, color=palette, width=0.55)
    ax.axhline(1.0, color="#111827", ls=":", lw=1.4, label="Optimal ratio = 1.00x")
    ax.set_ylim(0.8, max(rat_vals) * 1.12)
    ax.set_ylabel("Path Length / Optimal Shortest Path")
    ax.set_title("C. Unseen Maze Optimality Ratio", fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=8.5)
    for bar, v in zip(bars3, rat_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}x", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.suptitle(
        "Zero-Shot Generalization of O(1)-Memory MLP Markov Policies to Unseen Procedural Mazes",
        fontsize=13.0, fontweight="bold", y=1.03,
    )

    out_path = Path("artifacts/file_generation/ttl=63d/output/mlp_unseen_maze_generalization.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    print(f"Saved figure to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
