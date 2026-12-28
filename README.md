license: apache-2.0
language:

* en

* ja
  base_model: "\[Base Model ID, e.g., Qwen/Qwen2.5-7B-Instruct\]"
  library_name: transformers
  tags:

* reasoning

* markovian-projection

* log-variance

* blackboard-agent

* test-time-compute

# IMC RevMP + Log-Variance Reasoner (`Yoe1145/imc-revmp-lv-reasoner-7b`)

An $O(1)$-memory Markovian reasoning framework and model repository based on **Search-to-Markov Amortization**: compressing non-Markovian search trajectories (MCTS, backtracking DFS, and long-horizon Chain-of-Thought) into a constant-context Markovian policy via **Reverse-Time Markovian Projection (RevMP)** and **Anchored Replay-Buffer Log-Variance (LV) Objectives**.

## Overview

Test-time search methods such as MCTS and long-horizon CoT maintain $O(T)$ non-Markovian histories, causing memory and KV-cache overhead to grow with search depth. **Iterative Markovian Compression (IMC)** amortizes non-Markovian search into a Markovian policy $\pi_\theta(a_t \mid x_t, x_0, t)$ using:

1. **Problem-Conditioned Markovian Projection**: Conditions transitions on the fixed problem $x_0$ while discarding intermediate search history to preserve the joint problem--solution coupling.

2. **Reverse-Time Markovian Projection (RevMP)**: Strips dead-end backtracking from solved trajectories via reverse rollouts with loop erasure.

3. **Anchored Replay-Buffer Log-Variance Optimization**: Optimizes $\mathcal{L}_{\mathrm{FwdMP}}(\theta) + \beta\,\mathcal{L}_{\mathrm{LV}}^{\PP^v_{\mathrm{mix}}}(\theta)$ over solved and failed logs mixed with on-policy rollouts, preventing static off-policy $2$-cycle collapse while enabling shortcut discovery beyond suboptimal teachers.

4. **4-Slot Constant-Context Blackboard**: Replaces append-only CoT transcripts with a bounded JSON state (`facts`, `subgoals`, `draft`, `dead_ends`) and 5 atomic edit operations (`DERIVE`, `DECOMPOSE`, `REVISE_DRAFT`/`PATCH_DRAFT`, `PRUNE`, `COMMIT`).

## Included Files

* `blackboard_markov_reasoner.py` — Constant-context 4-slot Blackboard inference loop with Gemini and OpenAI-compatible backends.

* `build_markov_datasets.py` — Converts saved `trace.json` rollouts into `rev_mp.jsonl`, `fwd_mp.jsonl`, and `lv_trajectories.jsonl`.

* `coding_blackboard_agent.py` — Practical debugging agent with diff-patch edits (`PATCH_DRAFT`) and isolated `unittest`/`pytest` subprocess verification with timeout-to-`PRUNE` handling.

* `search_to_markov_workshop_paper_en.tex` / `search_to_markov_workshop_paper_ja.tex` — Workshop paper drafts (English & Japanese) with Propositions 1--3 and experimental benchmarks.

* `[Model weights / LoRA adapter files — upload once 7B training is complete]`

## Verified Pilot & Benchmark Results

### 1. Hard-Regime Maze Stress Test (5-Seed Mean)

| Method | Regime 1: Mean Steps (Detour=24, Opt=14) | Regime 1: Shortcut Rate | Regime 2 (0% Teacher): Solve Rate | 
| ----- | ----- | ----- | ----- | 
| Forward BC | 24.2 | 0.0% | 0.0% | 
| Filtered BC (Top 20%) | 24.2 | 0.0% | 0.0% | 
| Loop-Erased BC | 24.2 | 0.0% | 0.0% | 
| Reverse-Time MP (IMF) alone | 24.0 | 0.0% | 0.0% | 
| **RevMP + Replay LV (Ours)** | **15.8** | **77.8%** | **97.3%** | 

### 2. Zero-Shot Generalization to 20 Unseen Procedural Mazes (2-Layer MLP, 3-Seed Mean)

| Method (Identical $O(1)$ MLP) | Train Solve | Unseen Test Solve | Unseen Steps | Opt. Ratio | 
| ----- | ----- | ----- | ----- | ----- | 
| Teacher DFS ($O(T)$ memory) | 63.8% | 69.8% | — | — | 
| Forward BC | 74.7% | 70.6% ± 4.3% | 18.2 | 1.49x | 
| Filtered BC (Top 20%) | 71.8% | 73.7% ± 1.0% | **13.5** | **1.09x** | 
| Loop-Erased BC | 78.2% | 74.4% ± 0.8% | 16.1 | 1.31x | 
| RevMP Only ($\beta = 0$) | 83.3% | 73.5% ± 4.4% | 15.9 | 1.28x | 
| Unanchored LV Only | 79.3% | 73.3% ± 5.4% | 16.5 | 1.36x | 
| **Anchored RevMP + LV (**$\beta = 0.15$**)** | **87.6%** | **79.8% ± 3.0%** | 15.9 | 1.28x | 

## Quickstart

```
# Run constant-context Blackboard reasoning demo
python3 blackboard_markov_reasoner.py --backend demo --save-trajectory trace.json

# Build RevMP, FwdMP, and Log-Variance JSONL datasets
python3 build_markov_datasets.py --input trace.json --output-dir markov_datasets

# Run constant-context coding/debugging agent with real unittest verification
python3 coding_blackboard_agent.py --backend demo

```

## License & Academic Integrity Notice

* **Source Code (`*.py`)**: Licensed under **Apache 2.0** (copyright and attribution notices must be retained). If fine-tuned 7B model weights are uploaded later, `license` and `base_model` in the YAML header must match the base model's license terms.

* **Paper Drafts, Proofs, and Figures (`*.tex`, `*.png`, `README.md`)**: **All Rights Reserved** by the author (`Yoe1145`).

* **No Plagiarism / Mandatory Attribution**: Reproducing, paraphrasing, or presenting the theoretical propositions (Propositions 1--3), proofs, experimental results, or text from this repository in academic papers, preprints, theses, or technical reports **without explicit citation and attribution to this repository is strictly prohibited**.

### 論文・研究利用に関する注意事項（盗用禁止）

本リポジトリに含まれるソースコード（`*.py`）は **Apache 2.0** ライセンスで提供されますが、論文ドラフト・数理証明（Propositions 1–3）・実験図表（`*.tex`, `*.png`, `README.md`）の著作権は著者（`Yoe1145`）に帰属します（All Rights Reserved）。

学術論文・プレプリント・学位論文・技術記事等において、**適切な引用・出典明記なしに本リポジトリの理論・証明・実験結果・文章を転用または盗用する行為を固く禁止します**。研究や論文で言及・利用する場合は、必ず下記の BibTeX 等を用いて出典を明記してください。

## Citation

```
@misc{yoe1145_imc_revmp_lv_2026,
  title  = {Search-to-Markov Amortization: Compressing Non-Markovian Search via Reverse-Time Markovian Projection and Log-Variance Objectives},
  author = {Yoe1145},
  year   = {2026},
  url    = {https://huggingface.co/Yoe1145/imc-revmp-lv-reasoner-7b}
}

```