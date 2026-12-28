"""Build Reverse-Time Markovian Projection & Log-Variance Datasets from trace.json.

Consumes one or more trajectory JSON files produced by
`blackboard_markov_reasoner.py --save-trajectory ...` and emits three JSONL
datasets ready for training a compressed Markovian reasoning policy:

  1. `rev_mp.jsonl`:
     Reverse-Time Markovian Projection samples (x_0, x_{t+1}, t) -> (x_t, a_t)
     from solved trajectories, used to learn the reverse transition model.
  2. `fwd_mp.jsonl`:
     Forward-Time Markovian Projection SFT samples (x_0, x_t, t) -> a_t
     from reverse-pruned (dead-end-stripped) solved trajectories.
  3. `lv_trajectories.jsonl`:
     Trajectory-level off-policy records (including BOTH solved and failed runs)
     grouped by problem x_0 with terminal potential V_T(x_T), ready for
     mini-batch Log-Variance Objective optimization.

Mathematical note (discrete-time Girsanov simplification):
  When each step emits a normalized transition distribution p_theta(a_k | x_k),
  the CTMC escape-rate difference cancels, so the exact path log-Radon-Nikodym
  derivative reduces to:
      log (dP^u / dQ)(X_{0:K}) = sum_{k=0}^{K-1} [log p_theta(a_k | x_k) - log p_0(a_k | x_k)]
  and the empirical Log-Variance Objective over B trajectories for the same x_0 is:
      L_LV = Var_{i=1..B} [ log(dP^u / dQ)(X^{(i)}) + V_T(X_K^{(i)}) ].
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import json
import os
from pathlib import Path
from typing import Any, Iterable, Optional


FWD_SYSTEM_INSTRUCTION = """\
You are a Markovian reasoning policy operating on a fixed-size 4-slot Blackboard.
You do NOT have access to prior conversation history; rely strictly on the Problem
and the current Blackboard state x_t.
Output raw JSON with keys "op" and "payload" only."""

REV_SYSTEM_INSTRUCTION = """\
You are a Reverse-Time Markovian Projection policy operating on a 4-slot Blackboard.
Given the Problem x_0, progress time t, and the NEXT Blackboard state x_{t+1},
predict the preceding Blackboard state x_t and the forward edit action a_t that
produced x_{t+1}. Output raw JSON with keys "state_before" and "action" only."""


def load_traces(inputs: list[str]) -> list[dict[str, Any]]:
    """Load trace dicts from JSON files, JSONL files, directories, or globs."""
    paths: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.json")))
            paths.extend(sorted(p.glob("*.jsonl")))
        elif any(ch in item for ch in ("*", "?", "[")):
            paths.extend(Path(m) for m in sorted(glob.glob(item)))
        elif p.exists():
            paths.append(p)
        else:
            raise FileNotFoundError(f"Input path not found: {item}")

    traces: list[dict[str, Any]] = []
    for path in paths:
        if path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        traces.append(json.loads(line))
        else:
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, list):
                traces.extend(data)
            elif isinstance(data, dict):
                traces.append(data)
            else:
                raise ValueError(f"Unsupported JSON root in {path}")
    return traces


def prune_dead_end_cycles(trajectory: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reverse-pass cleanup removing abandoned draft->PRUNE backtrack cycles.

    Walks backward from the terminal state: if a PRUNE step cleared the draft,
    the PRUNE step itself and any immediately preceding REVISE_DRAFT steps that
    only mutated the abandoned draft are excised, and the remaining steps are
    re-indexed with normalized progress time t_norm in [0, 1].
    """
    if not trajectory:
        return []

    keep = [True] * len(trajectory)
    i = len(trajectory) - 1
    while i >= 0:
        op = trajectory[i].get("action", {}).get("op")
        payload = trajectory[i].get("action", {}).get("payload", {})
        if op == "PRUNE" and payload.get("clear_draft", True):
            keep[i] = False
            j = i - 1
            while j >= 0 and trajectory[j].get("action", {}).get("op") == "REVISE_DRAFT":
                # Stop if that REVISE_DRAFT also resolved a subgoal.
                if trajectory[j]["action"].get("payload", {}).get("resolve_subgoal_index") is not None:
                    break
                keep[j] = False
                j -= 1
            i = j
        else:
            i -= 1

    pruned = [dict(rec) for rec, flag in zip(trajectory, keep) if flag]
    total = max(len(pruned), 1)

    # Stitch contiguous state_before -> state_after and re-normalize t_norm.
    for idx, rec in enumerate(pruned):
        rec["step"] = idx
        rec["t_norm"] = idx / total
        if idx > 0:
            rec["state_before"] = pruned[idx - 1]["state_after"]
        # Strip dead_ends from the clean compressed trajectory so the forward
        # policy learns the direct path without relying on prior failures.
        rec["state_before"] = {**rec["state_before"], "dead_ends": []}
        rec["state_after"] = {**rec["state_after"], "dead_ends": []}

    return pruned


def _format_fwd_prompt(problem: str, state: dict[str, Any], step: int, total: int) -> str:
    t_norm = step / max(total, 1)
    return (
        f"[Progress] step={step}/{total} (t={t_norm:.2f})\n\n"
        f"[Problem x_0]\n{problem.strip()}\n\n"
        f"[Current Blackboard x_t]\n{json.dumps(state, ensure_ascii=False, indent=2)}\n\n"
        "Emit the next single JSON action:"
    )


def _format_rev_prompt(problem: str, next_state: dict[str, Any], step: int, total: int) -> str:
    t_next = (step + 1) / max(total, 1)
    return (
        f"[Reverse Progress] next_step={step + 1}/{total} (t={t_next:.2f})\n\n"
        f"[Problem x_0]\n{problem.strip()}\n\n"
        f"[Next Blackboard x_{{t+1}}]\n{json.dumps(next_state, ensure_ascii=False, indent=2)}\n\n"
        "Predict the preceding Blackboard x_t and forward action a_t as JSON:"
    )


def build_rev_mp_samples(
    traces: Iterable[dict[str, Any]],
    use_pruned: bool = True,
) -> list[dict[str, Any]]:
    """Build Reverse-Time Markovian Projection training examples from solved traces."""
    samples: list[dict[str, Any]] = []
    for trace_idx, trace in enumerate(traces):
        if not trace.get("solved", False):
            continue
        problem = str(trace.get("problem", ""))
        traj = trace.get("trajectory", [])
        steps = prune_dead_end_cycles(traj) if use_pruned else traj
        total = len(steps)
        # Emit in reverse chronological order (T -> 0) for clarity.
        for rec in reversed(steps):
            step = int(rec["step"])
            user_prompt = _format_rev_prompt(problem, rec["state_after"], step, total)
            target_obj = {
                "state_before": rec["state_before"],
                "action": rec["action"],
            }
            samples.append(
                {
                    "trace_id": trace_idx,
                    "step": step,
                    "t_next": (step + 1) / max(total, 1),
                    "problem": problem,
                    "state_after": rec["state_after"],
                    "state_before": rec["state_before"],
                    "action": rec["action"],
                    "messages": [
                        {"role": "system", "content": REV_SYSTEM_INSTRUCTION},
                        {"role": "user", "content": user_prompt},
                        {
                            "role": "assistant",
                            "content": json.dumps(target_obj, ensure_ascii=False),
                        },
                    ],
                }
            )
    return samples


def build_fwd_mp_samples(
    traces: Iterable[dict[str, Any]],
    use_pruned: bool = True,
) -> list[dict[str, Any]]:
    """Build Forward-Time Markovian Projection SFT examples from solved traces."""
    samples: list[dict[str, Any]] = []
    for trace_idx, trace in enumerate(traces):
        if not trace.get("solved", False):
            continue
        problem = str(trace.get("problem", ""))
        traj = trace.get("trajectory", [])
        steps = prune_dead_end_cycles(traj) if use_pruned else traj
        total = len(steps)
        for rec in steps:
            step = int(rec["step"])
            user_prompt = _format_fwd_prompt(problem, rec["state_before"], step, total)
            samples.append(
                {
                    "trace_id": trace_idx,
                    "step": step,
                    "t_norm": step / max(total, 1),
                    "problem": problem,
                    "state_before": rec["state_before"],
                    "action": rec["action"],
                    "state_after": rec["state_after"],
                    "messages": [
                        {"role": "system", "content": FWD_SYSTEM_INSTRUCTION},
                        {"role": "user", "content": user_prompt},
                        {
                            "role": "assistant",
                            "content": json.dumps(rec["action"], ensure_ascii=False),
                        },
                    ],
                }
            )
    return samples


def compute_terminal_potential(
    trace: dict[str, Any],
    fail_penalty: float = 10.0,
    subgoal_penalty: float = 1.0,
    step_cost: float = 0.05,
) -> float:
    """Compute terminal potential V_T(X_T) for the Log-Variance Objective.

    Solved trajectories receive a small step-efficiency cost (encouraging shorter
    compressed paths); unsolved trajectories receive `fail_penalty` plus a
    shaping penalty proportional to remaining unresolved subgoals.
    """
    steps_used = int(trace.get("steps_used", len(trace.get("trajectory", []))))
    if trace.get("solved", False):
        return round(step_cost * steps_used, 6)
    final_state = trace.get("final_state", {})
    remaining_subgoals = len(final_state.get("subgoals", []))
    return round(fail_penalty + subgoal_penalty * remaining_subgoals + step_cost * steps_used, 6)


def build_lv_trajectory_records(
    traces: Iterable[dict[str, Any]],
    fail_penalty: float = 10.0,
    subgoal_penalty: float = 1.0,
    step_cost: float = 0.05,
) -> list[dict[str, Any]]:
    """Build off-policy trajectory records (solved + failed) for LV training.

    Records are grouped by `problem` so mini-batches can compute the variance
    Var_{P^v}[log(dP^u/dQ) + V_T(X_T)] across multiple rollouts of the same x_0.
    """
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for trace_idx, trace in enumerate(traces):
        problem = str(trace.get("problem", ""))
        traj = trace.get("trajectory", [])
        total = max(len(traj), 1)
        v_terminal = compute_terminal_potential(
            trace,
            fail_penalty=fail_penalty,
            subgoal_penalty=subgoal_penalty,
            step_cost=step_cost,
        )
        transitions = []
        ref_log_prob_sum: Optional[float] = 0.0
        for rec in traj:
            step = int(rec["step"])
            lp = rec.get("log_prob")
            if lp is None:
                ref_log_prob_sum = None
            elif ref_log_prob_sum is not None:
                ref_log_prob_sum += float(lp)
            transitions.append(
                {
                    "step": step,
                    "t_norm": rec.get("t_norm", step / total),
                    "prompt": _format_fwd_prompt(problem, rec["state_before"], step, total),
                    "target_action_json": json.dumps(rec["action"], ensure_ascii=False),
                    "ref_log_prob": lp,
                }
            )
        grouped[problem].append(
            {
                "trace_id": trace_idx,
                "solved": bool(trace.get("solved", False)),
                "steps_used": len(traj),
                "terminal_potential_V_T": v_terminal,
                "ref_log_prob_sum": ref_log_prob_sum,
                "transitions": transitions,
            }
        )

    return [
        {
            "problem": problem,
            "num_trajectories": len(items),
            "num_solved": sum(1 for it in items if it["solved"]),
            "trajectories": items,
        }
        for problem, items in grouped.items()
    ]


def compute_discrete_lv_loss(
    policy_log_prob_sums: list[float],
    ref_log_prob_sums: list[float],
    terminal_potentials: list[float],
) -> float:
    """Reference empirical Log-Variance Objective over a batch of B trajectories.

    L_LV = Var_{i=1..B}( (log P^u(X^{(i)}) - log Q(X^{(i)})) + V_T(X_T^{(i)}) )
    Uses unbiased sample variance (ddof=1) when B >= 2.
    """
    n = len(policy_log_prob_sums)
    if n < 2:
        return 0.0
    if not (len(ref_log_prob_sums) == n and len(terminal_potentials) == n):
        raise ValueError("All trajectory batch lists must have equal length.")
    scores = [
        (lp_u - lp_0) + v_t
        for lp_u, lp_0, v_t in zip(
            policy_log_prob_sums, ref_log_prob_sums, terminal_potentials
        )
    ]
    mean = sum(scores) / n
    return sum((s - mean) ** 2 for s in scores) / (n - 1)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build RevMP, FwdMP, and Log-Variance datasets from trace.json files."
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="Input trace.json file(s), JSONL file(s), directory, or glob.",
    )
    parser.add_argument(
        "--output-dir",
        default="markov_datasets",
        help="Directory to write rev_mp.jsonl, fwd_mp.jsonl, and lv_trajectories.jsonl.",
    )
    parser.add_argument(
        "--no-prune",
        action="store_true",
        help="Disable reverse dead-end cycle pruning on solved trajectories.",
    )
    parser.add_argument("--fail-penalty", type=float, default=10.0)
    parser.add_argument("--subgoal-penalty", type=float, default=1.0)
    parser.add_argument("--step-cost", type=float, default=0.05)
    args = parser.parse_args()

    traces = load_traces(args.input)
    use_pruned = not args.no_prune

    rev_samples = build_rev_mp_samples(traces, use_pruned=use_pruned)
    fwd_samples = build_fwd_mp_samples(traces, use_pruned=use_pruned)
    lv_groups = build_lv_trajectory_records(
        traces,
        fail_penalty=args.fail_penalty,
        subgoal_penalty=args.subgoal_penalty,
        step_cost=args.step_cost,
    )

    out_dir = Path(args.output_dir)
    _write_jsonl(out_dir / "rev_mp.jsonl", rev_samples)
    _write_jsonl(out_dir / "fwd_mp.jsonl", fwd_samples)
    _write_jsonl(out_dir / "lv_trajectories.jsonl", lv_groups)

    solved_count = sum(1 for t in traces if t.get("solved", False))
    print(f"Loaded {len(traces)} trace(s) ({solved_count} solved, {len(traces) - solved_count} failed).")
    print(f"  rev_mp.jsonl          : {len(rev_samples)} reverse-transition sample(s)")
    print(f"  fwd_mp.jsonl          : {len(fwd_samples)} forward-transition sample(s)")
    print(f"  lv_trajectories.jsonl : {len(lv_groups)} problem group(s) for LV training")


if __name__ == "__main__":
    main()