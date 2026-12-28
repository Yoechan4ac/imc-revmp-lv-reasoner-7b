"""Extended Maze Experiment: Comparing RevMP + Log-Variance against Strong Baselines.

Adds two strong baselines to the 7x7 dead-end maze benchmark:
  - Filtered BC (Top 20% shortest solved trajectories)
  - Loop-Erased BC (Forward BC after chronological loop erasure on solved trajectories)

Also runs a sample-efficiency sweep across teacher budgets (N = 40, 80, 160, 400
trajectories, averaged over 5 random seeds) to test where RevMP + Log-Variance
separates from Filtered BC and Loop-Erased BC.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).parent))
import run_maze_experiment as base


def loop_erase_trajectory(env, tr: dict) -> dict:
    """Chronological loop erasure (Wilson-style) on a single trajectory."""
    path = []
    for s in tr["states"]:
        if s in path:
            path = path[: path.index(s) + 1]
        else:
            path.append(s)
    actions = [
        next(a for a, nxt in env["adj"][u] if nxt == v)
        for u, v in zip(path[:-1], path[1:])
    ]
    return {
        "states": path,
        "actions": actions,
        "solved": tr["solved"],
        "steps": len(actions),
    }


def train_filtered_bc(env, solved_trajs, top_frac=0.20, n_epochs=120, lr=0.1, seed=0):
    """Behavioral cloning on the top `top_frac` shortest solved trajectories."""
    if not solved_trajs:
        return np.zeros((env["n_states"], 4), dtype=float), []
    sorted_tr = sorted(solved_trajs, key=lambda t: t["steps"])
    k = max(1, int(np.ceil(len(sorted_tr) * top_frac)))
    top_trajs = sorted_tr[:k]
    return base.train_forward_bc(env, top_trajs, n_epochs=n_epochs, lr=lr, seed=seed)


def train_loop_erased_bc(env, solved_trajs, n_epochs=120, lr=0.1, seed=0):
    """Behavioral cloning on loop-erased solved trajectories."""
    if not solved_trajs:
        return np.zeros((env["n_states"], 4), dtype=float), []
    le_trajs = [loop_erase_trajectory(env, tr) for tr in solved_trajs]
    return base.train_forward_bc(env, le_trajs, n_epochs=n_epochs, lr=lr, seed=seed)


def run_single_experiment(env, n_teacher_trajs: int, seed: int):
    rng = np.random.default_rng(seed)
    all_trajs = [base.run_non_markov_search(env, rng, max_steps=26) for _ in range(n_teacher_trajs)]
    solved_trajs = [t for t in all_trajs if t["solved"]]

    theta_bc, _ = base.train_forward_bc(env, solved_trajs, n_epochs=120, lr=0.1, seed=seed + 1)
    theta_fbc, _ = train_filtered_bc(env, solved_trajs, top_frac=0.20, n_epochs=120, lr=0.1, seed=seed + 2)
    theta_lebc, _ = train_loop_erased_bc(env, solved_trajs, n_epochs=120, lr=0.1, seed=seed + 3)
    theta_revmp, _ = base.train_reverse_mp_imf(env, solved_trajs, n_imf_iters=3, n_rollouts=400, seed=seed + 4)
    theta_lv, _, _ = base.train_log_variance(
        env, all_trajs, init_theta=None, use_replay_refresh=True, n_epochs=120, batch_size=64, lr=0.08, seed=seed + 5
    )
    theta_hybrid, _, _ = base.train_log_variance(
        env, all_trajs, init_theta=theta_revmp, use_replay_refresh=True, n_epochs=60, batch_size=64, lr=0.05, seed=seed + 6
    )

    eval_rng = np.random.default_rng(999 + seed)
    results = {}
    for name, th in [
        ("forward_bc", theta_bc),
        ("filtered_bc", theta_fbc),
        ("loop_erased_bc", theta_lebc),
        ("reverse_mp", theta_revmp),
        ("lv_replay", theta_lv),
        ("revmp_plus_lv", theta_hybrid),
    ]:
        ev = base.evaluate_policy(env, th, eval_rng, n_episodes=1000, max_steps=30)
        results[name] = {k: v for k, v in ev.items() if k != "visit_freq"}

    results["meta"] = {
        "n_teacher_trajs": n_teacher_trajs,
        "n_solved": len(solved_trajs),
        "teacher_solve_rate": 100.0 * len(solved_trajs) / n_teacher_trajs,
        "teacher_mean_steps": float(np.mean([t["steps"] for t in solved_trajs])) if solved_trajs else float("nan"),
        "teacher_dead_end_rate": 100.0 * float(np.mean(
            [any(s in env["dead_end_states"] for s in t["states"]) for t in all_trajs]
        )),
    }
    return results


def main():
    env = base.build_env()
    shortest_dist = int(env["dist_to_goal"][env["start_idx"]])

    # 1. Exact apples-to-apples comparison on N=400 (seed=42, same teacher logs as before)
    main_res = run_single_experiment(env, n_teacher_trajs=400, seed=42)
    print("=== Main Benchmark (N=400, seed=42) ===")
    print(json.dumps(main_res, indent=2))

    # 2. Sample-efficiency sweep across scarce-to-abundant teacher budgets (5 seeds each)
    budgets = [20, 40, 80, 160, 400]
    seeds = [10, 20, 30, 40, 50]
    methods = ["forward_bc", "filtered_bc", "loop_erased_bc", "reverse_mp", "lv_replay", "revmp_plus_lv"]
    sweep = {m: {"sr_mean": [], "sr_std": [], "steps_mean": [], "dead_mean": []} for m in methods}

    for b in budgets:
        per_seed = [run_single_experiment(env, n_teacher_trajs=b, seed=s) for s in seeds]
        for m in methods:
            srs = [r[m]["solve_rate"] for r in per_seed]
            sts = [r[m]["mean_steps"] for r in per_seed if not np.isnan(r[m]["mean_steps"])]
            deds = [r[m]["dead_end_rate"] for r in per_seed]
            sweep[m]["sr_mean"].append(float(np.mean(srs)))
            sweep[m]["sr_std"].append(float(np.std(srs)))
            sweep[m]["steps_mean"].append(float(np.mean(sts)) if sts else float("nan"))
            sweep[m]["dead_mean"].append(float(np.mean(deds)))

    print("=== Budget Sweep (5-seed mean Solve Rate %) ===")
    for m in methods:
        vals = ", ".join(f"N={b}: {sr:.1f}% ({st:.1f}st)" for b, sr, st in zip(budgets, sweep[m]["sr_mean"], sweep[m]["steps_mean"]))
        print(f"  {m:16s}: {vals}")

    # --- Plot Publication-Grade 2x2 Comparison Figure ---
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.linewidth": 0.8})
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    plt.subplots_adjust(hspace=0.34, wspace=0.25)

    display_names = {
        "forward_bc": "Forward\nBC",
        "filtered_bc": "Filtered BC\n(Top 20%)",
        "loop_erased_bc": "Loop-Erased\nBC",
        "reverse_mp": "RevMP\n(IMF)",
        "lv_replay": "Log-Var\n(Replay)",
        "revmp_plus_lv": "RevMP +\nLog-Var",
    }
    legend_names = {
        "forward_bc": "Forward BC",
        "filtered_bc": "Filtered BC (Top 20%)",
        "loop_erased_bc": "Loop-Erased BC",
        "reverse_mp": "RevMP (IMF)",
        "lv_replay": "Log-Variance (Replay)",
        "revmp_plus_lv": "RevMP + Log-Variance",
    }
    palette = {
        "forward_bc": "#ef4444",
        "filtered_bc": "#f59e0b",
        "loop_erased_bc": "#06b6d4",
        "reverse_mp": "#2563eb",
        "lv_replay": "#059669",
        "revmp_plus_lv": "#7c3aed",
    }

    x_labels = [display_names[m] for m in methods]
    bar_colors = [palette[m] for m in methods]

    # Panel A: Solve Rate (N=400)
    ax = axes[0, 0]
    sr_vals = [main_res[m]["solve_rate"] for m in methods]
    bars = ax.bar(x_labels, sr_vals, color=bar_colors, width=0.58)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Solve Rate (%)")
    ax.set_title("A. Solve Rate at N=400 Teacher Logs", fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=8.5)
    for b, v in zip(bars, sr_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    # Panel B: Mean Steps & Dead-End Entry (N=400)
    ax = axes[0, 1]
    st_vals = [main_res[m]["mean_steps"] for m in methods]
    bars2 = ax.bar(x_labels, st_vals, color=bar_colors, width=0.58)
    ax.axhline(shortest_dist, color="#111827", linestyle=":", lw=1.4, label=f"Optimal shortest ({shortest_dist} steps)")
    ax.set_ylim(0, max(st_vals) * 1.24)
    ax.set_ylabel("Mean Steps (Solved)")
    ax.set_title("B. Path Length Compression at N=400", fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=8.5)
    for b, v, m in zip(bars2, st_vals, methods):
        de = main_res[m]["dead_end_rate"]
        ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}\n({de:.1f}% DE)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # Panel C: Sample Efficiency (Solve Rate vs Teacher Budget N, 5-seed mean)
    ax = axes[1, 0]
    markers = {"forward_bc": "o", "filtered_bc": "s", "loop_erased_bc": "^", "reverse_mp": "D", "lv_replay": "v", "revmp_plus_lv": "*"}
    for m in methods:
        lw = 2.5 if m in ("revmp_plus_lv", "lv_replay") else 1.8
        ms = 8 if m == "revmp_plus_lv" else 5.5
        ax.plot(budgets, sweep[m]["sr_mean"], marker=markers[m], markersize=ms, lw=lw, color=palette[m], label=legend_names[m])
    ax.set_xscale("log")
    ax.set_xticks(budgets)
    ax.set_xticklabels([str(b) for b in budgets])
    ax.set_ylim(0, 108)
    ax.set_xlabel("Total Teacher Search Logs N (Log Scale; ~33% Solved)")
    ax.set_ylabel("Solve Rate (%, 5-Seed Mean)")
    ax.set_title("C. Sample Efficiency under Scarce Successes", fontweight="bold", pad=8)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, ncol=2)

    # Panel D: Mean Steps vs Teacher Budget N (5-seed mean)
    ax = axes[1, 1]
    for m in methods:
        lw = 2.5 if m in ("revmp_plus_lv", "lv_replay") else 1.8
        ms = 8 if m == "revmp_plus_lv" else 5.5
        ax.plot(budgets, sweep[m]["steps_mean"], marker=markers[m], markersize=ms, lw=lw, color=palette[m], label=legend_names[m])
    ax.axhline(shortest_dist, color="#111827", linestyle=":", lw=1.4, label="Optimal (12)")
    ax.set_xscale("log")
    ax.set_xticks(budgets)
    ax.set_xticklabels([str(b) for b in budgets])
    ax.set_ylim(11.0, 21.0)
    ax.set_xlabel("Total Teacher Search Logs N (Log Scale)")
    ax.set_ylabel("Mean Steps to Goal (5-Seed Mean)")
    ax.set_title("D. Path Compression vs Teacher Budget", fontweight="bold", pad=8)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, ncol=2)

    fig.suptitle(
        "Baseline Stress-Test: Filtered BC & Loop-Erased BC vs RevMP + Log-Variance",
        fontsize=13.5, fontweight="bold", y=0.98,
    )

    out_path = Path("artifacts/file_generation/ttl=63d/output/maze_baselines_comparison.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    print(f"Saved figure to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
