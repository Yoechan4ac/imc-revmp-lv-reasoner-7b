"""Ablation: Anchored Joint Optimization (L_FwdMP + beta * L_LV) for Unseen Maze Generalization.

Tests whether anchoring Log-Variance with Forward Markovian Projection
    L_joint(theta) = L_FwdMP(theta) + beta * L_LV(theta)
prevents the training-map overfitting seen under unanchored LV fine-tuning,
across beta in {0.0 (RevMP only), 0.02, 0.05, 0.15, inf (Unanchored LV)}
on the exact same 3 seeds, 40 train mazes, and 20 unseen test mazes.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
import run_mlp_generalization_experiment as base


def extract_revmp_clean_trajs(train_envs: list[dict], solved_trajs: list[dict], seed: int = 0) -> list[dict]:
    """Generate RevMP clean bridge trajectories per training maze."""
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
                rev_counts[s_nxt, base.OPP[a]] += 1.0
        rev_probs = np.zeros((n_states, 4), dtype=float)
        for s in range(n_states):
            row = rev_counts[s]
            rev_probs[s] = (row / np.sum(row)) if np.sum(row) > 0 else (valid_mask[s].astype(float) / np.sum(valid_mask[s]))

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
    return clean_trajs


def train_mlp_anchored_lv(
    train_envs: list[dict],
    clean_revmp_trajs: list[dict],
    initial_all_trajs: list[dict],
    init_policy: base.MLPMarkovPolicy,
    beta: float,
    anchor_weight: float = 1.0,
    n_steps: int = 320,
    bc_batch_size: int = 128,
    envs_per_step: int = 4,
    trajs_per_env: int = 12,
    lr: float = 0.004,
    fail_penalty: float = 10.0,
    step_cost: float = 0.35,
    dist_cost: float = 0.85,
    eps_explore: float = 0.10,
    seed: int = 0,
):
    """Joint optimization of anchor_weight * L_FwdMP + beta * L_LV (normalized by path length)."""
    rng = np.random.default_rng(seed)
    policy = init_policy.clone()
    opt = base.MLPAdam(policy, lr=lr)

    # Pre-pack FwdMP anchor dataset
    X_list, M_list, y_list = [], [], []
    for tr in clean_revmp_trajs:
        env = tr["env"]
        for s, a in zip(tr["states"][:-1], tr["actions"]):
            X_list.append(env["feats"][s])
            M_list.append(env["valid_mask"][s])
            y_list.append(a)
    X_anc = np.array(X_list, dtype=float)
    M_anc = np.array(M_list, dtype=bool)
    y_anc = np.array(y_list, dtype=int)
    n_anc = len(y_anc)

    # Precompute reference uniform log-probs per env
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

    buffers: dict[int, list] = {id(env): [] for env in train_envs}
    for tr in initial_all_trajs:
        buffers[id(tr["env"])].append(make_entry(tr))
    max_per_env = 40

    for step in range(n_steps):
        if beta > 0.0 and step % 3 == 0:
            cur_eps = eps_explore * max(0.15, 1.0 - step / n_steps)
            refresh_ids = rng.choice(len(train_envs), size=min(8, len(train_envs)), replace=False)
            for e_idx in refresh_ids:
                env = train_envs[e_idx]
                buf = buffers[id(env)]
                for _ in range(4):
                    tr_new = base.rollout_mlp(env, policy, rng, max_steps=28, eps_explore=cur_eps)
                    buf.append(make_entry(tr_new))
                if len(buf) > max_per_env:
                    buffers[id(env)] = buf[:10] + buf[-(max_per_env - 10) :]

        total_grads = {k: np.zeros_like(getattr(policy, k)) for k in ("W1", "b1", "W2", "b2")}

        # 1. Forward MP Anchor Gradient (L_FwdMP)
        if anchor_weight > 0.0 and n_anc > 0:
            idx = rng.choice(n_anc, size=min(bc_batch_size, n_anc), replace=False)
            probs, cache = policy.forward(X_anc[idx], M_anc[idx])
            dlogits = probs.copy()
            dlogits[np.arange(len(idx)), y_anc[idx]] -= 1.0
            dlogits *= (anchor_weight / len(idx))
            g_anc = policy.backward_from_dlogits(dlogits, cache)
            for k in total_grads:
                total_grads[k] += g_anc[k]

        # 2. Log-Variance Gradient (beta * L_LV, scale-normalized by mean path length)
        if beta > 0.0:
            chosen_envs = rng.choice(len(train_envs), size=envs_per_step, replace=False)
            lv_grads = {k: np.zeros_like(getattr(policy, k)) for k in ("W1", "b1", "W2", "b2")}
            valid_groups = 0
            for e_idx in chosen_envs:
                env = train_envs[e_idx]
                buf = buffers[id(env)]
                if len(buf) < 2:
                    continue
                b_idx = rng.choice(len(buf), size=min(trajs_per_env, len(buf)), replace=False)
                batch_entries = [buf[i] for i in b_idx]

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
                chosen_lp = np.log(np.maximum(probs[np.arange(cursor), a_arr], 1e-12))

                B = len(batch_entries)
                scores = np.zeros(B, dtype=float)
                for i, ((sc, ec), (_, ref_lp, v_t)) in enumerate(zip(traj_slices, batch_entries)):
                    scores[i] = (float(np.sum(chosen_lp[sc:ec])) - ref_lp) + v_t

                diff = scores - np.mean(scores)
                mean_len = max(cursor / B, 1.0)
                dlogits = np.zeros_like(probs)
                for i, (sc, ec) in enumerate(traj_slices):
                    if ec > sc:
                        # Scale by 1 / (B * mean_len) so beta is directly comparable to per-step NLL
                        w = (2.0 / (B * mean_len)) * diff[i]
                        dlogits[sc:ec] = -w * probs[sc:ec]
                        dlogits[np.arange(sc, ec), a_arr[sc:ec]] += w

                g_lv = policy.backward_from_dlogits(dlogits, cache)
                for k in lv_grads:
                    lv_grads[k] += g_lv[k]
                valid_groups += 1

            if valid_groups > 0:
                for k in total_grads:
                    total_grads[k] += beta * (lv_grads[k] / valid_groups)

        opt.step(policy, total_grads)

    return policy


def main():
    seeds = [1, 2, 3]
    configs = [
        ("revmp_only", 1.0, 0.0, "RevMP Only\n(β=0)"),
        ("beta_0.02", 1.0, 0.02, "Anchored LV\n(β=0.02)"),
        ("beta_0.05", 1.0, 0.05, "Anchored LV\n(β=0.05)"),
        ("beta_0.15", 1.0, 0.15, "Anchored LV\n(β=0.15)"),
        ("beta_0.40", 1.0, 0.40, "Anchored LV\n(β=0.40)"),
        ("unanchored_lv", 0.0, 1.0, "Unanchored\nLV Only"),
    ]

    agg = {name: {"train_sr": [], "test_sr": [], "test_steps": [], "test_ratio": []} for name, _, _, _ in configs}

    for seed in seeds:
        train_envs, test_envs = base.generate_maze_dataset(n_train=40, n_test=20, seed=100 + seed)
        rng = np.random.default_rng(200 + seed)
        all_train_trajs = [base.run_dfs_teacher(env, rng, max_steps=28) for env in train_envs for _ in range(10)]
        solved_train = [t for t in all_train_trajs if t["solved"]]

        clean_trajs = extract_revmp_clean_trajs(train_envs, solved_train, seed=seed)
        pol_revmp = base.train_mlp_bc(clean_trajs, n_steps=400, batch_size=128, lr=0.008, seed=seed)

        ev_rng = np.random.default_rng(900 + seed)
        for name, anc_w, beta, _ in configs:
            if name == "revmp_only":
                pol = pol_revmp
            else:
                pol = train_mlp_anchored_lv(
                    train_envs, clean_trajs, all_train_trajs,
                    init_policy=pol_revmp, beta=beta, anchor_weight=anc_w,
                    n_steps=320, lr=0.004, seed=seed,
                )
            tr_ev = base.evaluate_on_envs(train_envs, pol, ev_rng, rollouts_per_env=10, max_steps=30)
            te_ev = base.evaluate_on_envs(test_envs, pol, ev_rng, rollouts_per_env=20, max_steps=30)
            agg[name]["train_sr"].append(tr_ev["solve_rate"])
            agg[name]["test_sr"].append(te_ev["solve_rate"])
            agg[name]["test_steps"].append(te_ev["mean_steps"])
            agg[name]["test_ratio"].append(te_ev["opt_ratio"])

    summary = {
        name: {
            "train_sr_mean": float(np.mean(agg[name]["train_sr"])),
            "test_sr_mean": float(np.mean(agg[name]["test_sr"])),
            "test_sr_std": float(np.std(agg[name]["test_sr"])),
            "test_steps_mean": float(np.mean(agg[name]["test_steps"])),
            "test_opt_ratio": float(np.mean(agg[name]["test_ratio"])),
        }
        for name, _, _, _ in configs
    }
    print(json.dumps(summary, indent=2))

    # --- Plot 1x2 Ablation Figure ---
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.linewidth": 0.8})
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    plt.subplots_adjust(wspace=0.26)

    names = [c[0] for c in configs]
    labels = [c[3] for c in configs]
    colors = ["#2563eb", "#0ea5e9", "#059669", "#7c3aed", "#9333ea", "#ef4444"]
    x = np.arange(len(names))

    # Panel A: Unseen Test Solve Rate vs beta
    ax = axes[0]
    te_sr = [summary[n]["test_sr_mean"] for n in names]
    te_std = [summary[n]["test_sr_std"] for n in names]
    tr_sr = [summary[n]["train_sr_mean"] for n in names]
    bars = ax.bar(x, te_sr, yerr=te_std, capsize=3.5, color=colors, width=0.55, label="Unseen Test (20 mazes)")
    ax.plot(x, tr_sr, color="#334155", marker="o", lw=1.8, ls="--", label="Train (40 mazes)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(50, 102)
    ax.set_ylabel("Solve Rate (%, 3-Seed Mean)")
    ax.set_title("A. Effect of Anchor Weight β on Generalization", fontweight="bold", pad=8)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(bars, te_sr):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    # Panel B: Unseen Test Optimality Ratio & Mean Steps
    ax = axes[1]
    ratios = [summary[n]["test_opt_ratio"] for n in names]
    steps = [summary[n]["test_steps_mean"] for n in names]
    bars2 = ax.bar(x, ratios, color=colors, width=0.55)
    ax.axhline(1.0, color="#111827", ls=":", lw=1.4, label="Optimal ratio = 1.00x")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0.95, max(ratios) * 1.12)
    ax.set_ylabel("Path Length / Optimal Shortest Path")
    ax.set_title("B. Unseen Maze Optimality Ratio (Lower is Better)", fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, r, st in zip(bars2, ratios, steps):
        ax.text(b.get_x() + b.get_width() / 2, r + 0.012, f"{r:.2f}x\n({st:.1f} st)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    fig.suptitle(
        "Anchored Joint Optimization (L_FwdMP + β·L_LV) Stabilizes Neural Generalization",
        fontsize=12.8, fontweight="bold", y=1.02,
    )

    out_path = Path("artifacts/file_generation/ttl=63d/output/mlp_anchored_lv_ablation.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    print(f"Saved figure to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
