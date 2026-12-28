---
license: apache-2.0
language:
  - en
  - ja
tags:
  - reasoning
  - markovian-projection
  - log-variance
  - blackboard-agent
  - test-time-compute
  - reinforcement-learning
---

# IMC RevMP + Log-Variance Reasoner (`Yoe1145/imc-revmp-lv-reasoner-7b`)

An **&lt;i&gt;O&lt;/i&gt;(1)-memory** Markovian reasoning framework and model card for **Search-to-Markov Amortization**: compressing non-Markovian search trajectories (MCTS, backtracking DFS, and long-horizon Chain-of-Thought) into a constant-context Markovian policy via **Reverse-Time Markovian Projection (RevMP)** and **Anchored Replay-Buffer Log-Variance (LV) Objectives**.

> **日本語概要**: 本リポジトリは、MCTS・バックトラック探索・長文 Chain-of-Thought（CoT）のような &lt;i&gt;O&lt;/i&gt;(&lt;i&gt;T&lt;/i&gt;) の非マルコフ探索履歴を、定数コンテキスト長（&lt;i&gt;O&lt;/i&gt;(1) メモリ）のマルコフ方策へ圧縮する **Iterative Markovian Compression (IMC)** のコード・理論証明・実験結果・ワークショップ論文ドラフトをまとめたものです。

---

## Model Card Summary

| Field | Details |
| :--- | :--- |
| **Developer** | `Yoe1145` |
| **Repository Type** | Reasoning framework, dataset builder, coding Blackboard agent, and workshop paper drafts *(7B model weights / LoRA adapters to be uploaded separately)* |
| **Core Method** | Reverse-Time Markovian Projection (RevMP) + Anchored Replay-Buffer Log-Variance Objective (&lt;i&gt;L&lt;/i&gt;&lt;sub&gt;FwdMP&lt;/sub&gt; + &lt;i&gt;β&lt;/i&gt; · &lt;i&gt;L&lt;/i&gt;&lt;sub&gt;LV&lt;/sub&gt;) |
| **Languages** | English (`en`), Japanese (`ja`) |
| **License** | Code (`*.py`): **Apache 2.0** / Paper drafts, proofs, figures (`*.tex`, `*.png`, `README.md`): **All Rights Reserved** (No plagiarism; mandatory citation) |

---

## Why This Exists (Problem & Key Idea)

Test-time search algorithms (MCTS, backtracking solvers, long-horizon CoT) improve reasoning accuracy by keeping &lt;i&gt;O&lt;/i&gt;(&lt;i&gt;T&lt;/i&gt;) non-Markovian histories, causing KV-cache and compute overhead to grow with search depth. **Iterative Markovian Compression (IMC)** amortizes search into a Markovian policy &lt;i&gt;π&lt;/i&gt;&lt;sub&gt;&lt;i&gt;θ&lt;/i&gt;&lt;/sub&gt;(&lt;i&gt;a&lt;/i&gt;&lt;sub&gt;&lt;i&gt;t&lt;/i&gt;&lt;/sub&gt; | &lt;i&gt;x&lt;/i&gt;&lt;sub&gt;&lt;i&gt;t&lt;/i&gt;&lt;/sub&gt;, &lt;i&gt;x&lt;/i&gt;&lt;sub&gt;0&lt;/sub&gt;, &lt;i&gt;t&lt;/i&gt;) that decides the next step using only the fixed problem &lt;i&gt;x&lt;/i&gt;&lt;sub&gt;0&lt;/sub&gt; and the current state &lt;i&gt;x&lt;/i&gt;&lt;sub&gt;&lt;i&gt;t&lt;/i&gt;&lt;/sub&gt;:

1. **Problem-Conditioned Markovian Projection (Proposition 1)**: Conditioning on &lt;i&gt;x&lt;/i&gt;&lt;sub&gt;0&lt;/sub&gt; preserves the joint problem–solution coupling ℙ&lt;sup&gt;M&lt;/sup&gt;(&lt;i&gt;X&lt;/i&gt;&lt;sub&gt;0&lt;/sub&gt;, &lt;i&gt;X&lt;/i&gt;&lt;sub&gt;&lt;i&gt;T&lt;/i&gt;&lt;/sub&gt;) = ℙ&lt;sup&gt;search&lt;/sup&gt;(&lt;i&gt;X&lt;/i&gt;&lt;sub&gt;0&lt;/sub&gt;, &lt;i&gt;X&lt;/i&gt;&lt;sub&gt;&lt;i&gt;T&lt;/i&gt;&lt;/sub&gt;), whereas unconditional projection mixes paths across problems.
2. **Reverse-Time Markovian Projection (RevMP)**: Rolls out backward from verified goals with loop erasure to strip dead-end backtracking from solved teacher traces.
3. **Anchored Replay-Buffer Log-Variance Optimization (Propositions 2 & 3)**: Optimizes

   > &lt;i&gt;L&lt;/i&gt;&lt;sub&gt;joint&lt;/sub&gt;(&lt;i&gt;θ&lt;/i&gt;) = &lt;i&gt;L&lt;/i&gt;&lt;sub&gt;FwdMP&lt;/sub&gt;(&lt;i&gt;θ&lt;/i&gt;) + &lt;i&gt;β&lt;/i&gt; · &lt;i&gt;L&lt;/i&gt;&lt;sub&gt;LV&lt;/sub&gt;(&lt;i&gt;θ&lt;/i&gt;; ℙ&lt;sup&gt;&lt;i&gt;v&lt;/i&gt;&lt;/sup&gt;&lt;sub&gt;mix&lt;/sub&gt;)

   over a replay buffer mixing solved/failed teacher logs with on-policy rollouts. This prevents the **2-cycle support-mismatch collapse** of static off-policy LV on self-avoiding search logs while enabling shortcut discovery beyond suboptimal teachers and learning from 0%-success logs.
4. **4-Slot Constant-Context Blackboard**: For natural-language CoT and iterative software debugging, replaces append-only transcripts with a fixed-capacity JSON state (`facts`, `subgoals`, `draft`, `dead_ends`) and 5 atomic edit operations (`DERIVE`, `DECOMPOSE`, `REVISE_DRAFT`/`PATCH_DRAFT`, `PRUNE`, `COMMIT`).

---

## Intended Uses & Out-of-Scope Uses

### Intended Uses
- **Research & Benchmarking**: Reproducing Propositions 1–3 and evaluating Markovian search compression on discrete planning tasks, procedural mazes, and theorem-proving search graphs.
- **Constant-Context LLM Agents**: Running Gemini or OpenAI-compatible models (OpenAI, vLLM, Ollama) as &lt;i&gt;O&lt;/i&gt;(1)-context debugging or math reasoners using `blackboard_markov_reasoner.py` and `coding_blackboard_agent.py`.
- **Dataset Construction**: Converting rollout traces (`trace.json`) into `rev_mp.jsonl`, `fwd_mp.jsonl`, and `lv_trajectories.jsonl` for SFT / LoRA / off-policy LV training.

### Out-of-Scope Uses & Limitations
- **Not a drop-in pretrained 7B checkpoint yet**: This release currently provides the full inference, dataset, coding-agent, and experimental codebase plus workshop paper drafts; 7B LoRA weights are planned for a subsequent upload.
- **OOD Combinatorial Hardness**: Purely local &lt;i&gt;O&lt;/i&gt;(1) Markov policies face a partial-observability ceiling on deep out-of-distribution search problems; in production, pair the Markov policy with a bounded `dead_ends` memory slot or shallow test-time search.
- **Unattributed Academic Reuse**: Reusing the proofs, formulations, or benchmark results without citation is strictly prohibited (see License section below).

---

## Key Experimental Results

### 1. 7×7 Dead-End Maze Compression & Support-Collapse Verification



- Static off-policy LV (without replay refresh) collapses to **1.3%** solve rate due to 2-cycle support mismatch (Proposition 2), whereas **RevMP + Replay LV** achieves **100.0%** solve rate, **12.3** mean steps (optimal = 12), and **0.0%** dead-end entry (vs. **89.9%** / **15.9** steps / **44.0%** dead-end entry for Forward BC).

### 2. Hard Regimes: Suboptimal Detour & Zero-Success Teacher (5-Seed Mean)



| Method | Regime 1: Mean Steps (Detour=24, Opt=14) | Regime 1: Shortcut Rate | Regime 2 (0% Teacher): Solve Rate |
| :--- | :---: | :---: | :---: |
| Forward BC | 24.2 | 0.0% | 0.0% |
| Filtered BC (Top 20%) | 24.2 | 0.0% | 0.0% |
| Loop-Erased BC | 24.2 | 0.0% | 0.0% |
| Reverse-Time MP (IMF) alone | 24.0 | 0.0% | 0.0% |
| Replay-Buffer LV | **15.8** | 77.7% | **97.6%** |
| **RevMP + Replay LV (Ours)** | **15.8** | **77.8%** | **97.3%** |

### 3. Zero-Shot Neural Generalization to 20 Unseen Procedural Mazes (2-Layer MLP, 3-Seed Mean)



| Method (Identical &lt;i&gt;O&lt;/i&gt;(1) 2-Layer MLP) | Train Solve | Unseen Test Solve | Unseen Steps | Opt. Ratio |
| :--- | :---: | :---: | :---: | :---: |
| Teacher DFS (&lt;i&gt;O&lt;/i&gt;(&lt;i&gt;T&lt;/i&gt;) memory) | 63.8% | 69.8% | — | — |
| Forward BC | 74.7% | 70.6% ± 4.3% | 18.2 | 1.49x |
| Filtered BC (Top 20%) | 71.8% | 73.7% ± 1.0% | **13.5** | **1.09x** |
| Loop-Erased BC | 78.2% | 74.4% ± 0.8% | 16.1 | 1.31x |
| RevMP Only (&lt;i&gt;β&lt;/i&gt; = 0) | 83.3% | 73.5% ± 4.4% | 15.9 | 1.28x |
| Unanchored LV Only | 79.3% | 73.3% ± 5.4% | 16.5 | 1.36x |
| **Anchored RevMP + LV (&lt;i&gt;β&lt;/i&gt; = 0.15)** | **87.6%** | **79.8% ± 3.0%** | 15.9 | 1.28x |

### 4. Practical Coding Agent Verification
Running `coding_blackboard_agent.py --backend demo` on a buggy `binary_search` function with an isolated `unittest` subprocess verifier (3.0s timeout) catches an infinite-loop patch at step 2, auto-prunes it into `dead_ends`, applies the clean `lo = mid + 1` patch, and passes all unit tests at step 5 while keeping prompt length strictly bounded between **1,378 and 1,575 characters** (&lt;i&gt;O&lt;/i&gt;(1)).

---

## Repository Structure

- `blackboard_markov_reasoner.py` — Constant-context 4-slot Blackboard inference loop (Demo, Gemini API, and OpenAI-compatible backends).
- `build_markov_datasets.py` — Builds `rev_mp.jsonl`, `fwd_mp.jsonl`, and `lv_trajectories.jsonl` from saved `trace.json` rollouts.
- `coding_blackboard_agent.py` — Constant-context debugging agent with `PATCH_DRAFT` diff application and real `unittest`/`pytest` subprocess verification.
- `search_to_markov_workshop_paper_en.tex` / `search_to_markov_workshop_paper_ja.tex` — Self-contained English & Japanese LaTeX workshop paper drafts (Propositions 1–3 + all 4 experiments).
- `experiments/` — Reproducible NumPy experiment scripts for all 4 benchmarks.
- `figures/` — Generated benchmark plots embedded in this Model Card.

## Quickstart

```bash
# 1. Constant-context Blackboard reasoning demo + trajectory export
python3 blackboard_markov_reasoner.py --backend demo --save-trajectory trace.json

# 2. Build RevMP, FwdMP, and Log-Variance training datasets
python3 build_markov_datasets.py --input trace.json --output-dir markov_datasets

# 3. Practical constant-context coding agent with real unittest verification
python3 coding_blackboard_agent.py --backend demo

# 4. Run with Gemini API or OpenAI-compatible servers (vLLM / Ollama / OpenAI)
GEMINI_API_KEY=... python3 coding_blackboard_agent.py --backend gemini --file buggy.py --test-cmd "pytest -q"
```

---

## License & Academic Integrity Notice

- **Source Code (`*.py`)**: Licensed under **Apache 2.0** (copyright and attribution notices must be retained). If fine-tuned 7B model weights are uploaded later, `license` and `base_model` in the YAML header will be updated to match the base model's license terms.
- **Paper Drafts, Proofs, and Figures (`*.tex`, `*.png`, `README.md`)**: **All Rights Reserved** by the author (`Yoe1145`).
- **No Plagiarism / Mandatory Attribution**: Reproducing, paraphrasing, or presenting the theoretical propositions (Propositions 1–3), proofs, experimental results, or text from this repository in academic papers, preprints, theses, or technical reports **without explicit citation and attribution to this repository is strictly prohibited**.

### 論文・研究利用に関する注意事項（盗用禁止）

本リポジトリに含まれるソースコード（`*.py`）は **Apache 2.0** ライセンスで提供されますが、論文ドラフト・数理証明（Propositions 1–3）・実験図表（`*.tex`, `*.png`, `README.md`）の著作権は著者（`Yoe1145`）に帰属します（All Rights Reserved）。

学術論文・プレプリント・学位論文・技術記事等において、**適切な引用・出典明記なしに本リポジトリの理論・証明・実験結果・文章を転用または盗用する行為を固く禁止します**。研究や論文で言及・利用する場合は、必ず下記の BibTeX 等を用いて出典を明記してください。

## Citation

```bibtex
@misc{yoe1145_imc_revmp_lv_2026,
  title  = {Search-to-Markov Amortization: Compressing Non-Markovian Search via Reverse-Time Markovian Projection and Log-Variance Objectives},
  author = {Yoe1145},
  year   = {2026},
  url    = {https://huggingface.co/Yoe1145/imc-revmp-lv-reasoner-7b}
}
```
