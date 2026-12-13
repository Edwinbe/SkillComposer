<h1 align="center">
  <img src="assets/skillcomposer/SkillComposer_logo.png" alt="SkillComposer" width="480"><br>
  <sup>Beyond Individual Matching: Towards Compositional Multi-Skill Retrieval</sup>
</h1>

<p align="center">
  <a href="https://github.com/Edwinbe/SkillComposer/releases/tag/v0.1.0" title="View the v0.1.0 release on GitHub"><img src="assets/skillcomposer/badges/badge-release.svg" alt="Release v0.1.0"></a>
  <a href="https://www.python.org/" title="Visit the Python website"><img src="assets/skillcomposer/badges/badge-python.svg" alt="Python 3.10+"></a>
  <a href="#msr-bench-download" title="View the MSR-Bench download"><img src="assets/skillcomposer/badges/badge-benchmark.svg" alt="MSR-Bench 3,000 queries"></a>
  <a href="#skillcomposer-rank-download" title="View the merged model and LoRA adapter downloads"><img src="assets/skillcomposer/badges/badge-model.svg" alt="SkillComposer-Rank-0.6B"></a>
</p>

<p align="center">
  <a href="#project-introduction">📖&nbsp;Intro</a> &nbsp;
  <a href="#key-features">✨&nbsp;Features</a> &nbsp;
  <a href="#directory-structure">📂&nbsp;Structure</a> &nbsp;
  <a href="#installation">🛠️&nbsp;Setup</a> &nbsp;
  <a href="#data-preparation">📄&nbsp;Data</a><br>
  <a href="#downloads">📥&nbsp;Downloads</a> &nbsp;
  <a href="#run-the-full-skillcomposer-pipeline">🚀&nbsp;Pipeline</a> &nbsp;
  <a href="#quick-start">⚡&nbsp;Quick&nbsp;Start</a> &nbsp;
  <a href="#train-skillcomposer-rank-with-path-credit-grpo">🧠&nbsp;Training</a>
</p>

<p align="center">
  <a href="assets/skillcomposer/figures/skill-retrieval.png">
    <img src="assets/skillcomposer/figures/skill-retrieval.png" alt="Figure 1. Single-skill retrieval for PDF conversion and multi-skill retrieval for Python programming and data visualization." width="700">
  </a>
</p>

<a name="project-introduction"></a>

## 📖 Project Introduction

*“Analyze monthly sales in Python and plot a bar chart.”* A skill that calculates monthly totals handles only part of this request. **SkillComposer** searches for both analysis and visualization skills, then checks whether the selected set covers the whole task.

This repository provides **SkillComposer** end-to-end multi-skill retrieval from raw queries, the **MSR-Bench** ranking evaluator, the **SkillComposer-Rank-0.6B** inference scorer, the **first-stage skill-set selector**, and the **Path Credit GRPO** trainer.

> 📊 **SetCom** · **50.40%** on MSR-Bench (overall) and **71.36%** on SkillRet.

---

<a name="key-features"></a>

## ✨ Key Features

- 🔍 **[Find complementary skills](#run-the-full-skillcomposer-pipeline)** by searching with the original query and its subqueries.
- 🧭 **Score skills in context** with SkillComposer-Rank, which uses the queries leading to each subtask.
- 🧩 **Select a skill set** using relevance, coverage, and diversity.
- 🔄 **Check for gaps** against skill documentation and search again for unmet requirements.
- 🧪 **Evaluate rankings** with SetCom, R@5, and R@10.
- 🧠 **[Train SkillComposer-Rank](#train-skillcomposer-rank-with-path-credit-grpo)** on contrastive path pairs with Path Credit GRPO.

---

<a name="directory-structure"></a>

## 📂 Directory Structure

```text
SkillComposer/
├── skillcomposer/                 # Retrieval, reranking, selection and reflection
│   ├── __init__.py
│   ├── audit.py                   # Verification and iterative refinement
│   ├── audit_rules.py             # Evidence and selection checks
│   ├── evidence.py                # Cached evidence from skill documents
│   ├── paths.py                   # Query paths and their ancestors
│   ├── prompts.py                 # Decomposition, verification and search prompts
│   ├── reranker.py                # SkillComposer-Rank model loading and inference
│   ├── retrieve.py                # End-to-end retrieval
│   ├── score.py                   # Single-path and multi-view scores
│   └── selector.py                # Skill-set selection
├── evaluation/                    # MSR-Bench ranking evaluation
│   ├── __init__.py
│   └── evaluate.py                # SetCom, R@5 and R@10
├── training/                      # Path Credit GRPO training
│   ├── __init__.py
│   ├── common.py                  # File handling, seeding and configuration
│   ├── dataset.py                 # Path-pair validation and splits
│   ├── defaults.yaml              # Default training settings
│   ├── path_credit_grpo.py        # Rollouts and the training objective
│   └── train.py                   # Distributed training entry point
├── pyproject.toml                 # Dependencies and command-line entry points
├── README.md
├── LICENSE
└── .gitignore
```

📁 This [source tree](https://github.com/Edwinbe/SkillComposer) excludes [benchmark files](#data-preparation), model checkpoints, and run outputs.

---

<a name="installation"></a>

## 🛠️ Installation & Environment

🐍 Use **Python 3.10+**. Run the installation commands from the repository root.

```bash
git clone https://github.com/Edwinbe/SkillComposer.git
cd SkillComposer
```

Choose an installation for your task. The [package configuration](https://github.com/Edwinbe/SkillComposer/blob/main/pyproject.toml) lists the dependencies for each option.

🚀 **Full pipeline** · Use a separate [vLLM server](#quick-start) and a SkillComposer-Rank checkpoint.

```bash
python -m pip install ".[pipeline]"
```

🧠 **Training** · Use two CUDA GPUs with NCCL and a local backbone.

```bash
python -m pip install ".[training]"
```

---

<a name="downloads"></a>

## 📥 Downloads

Benchmark files and the trained LoRA checkpoint are attached to the [`v0.1.0` Release](https://github.com/Edwinbe/SkillComposer/releases/tag/v0.1.0).

| Resource | Download & license |
| :--- | :---: |
| <a name="msr-bench-download"></a>📚 **Benchmark** (`MSR-Bench`)<br>3,000 queries + 34,972 skills | [`MSR-Bench_3000_hf.zip`](https://github.com/Edwinbe/SkillComposer/releases/download/v0.1.0/MSR-Bench_3000_hf.zip)<br><sub>CC BY 4.0</sub> |
| <a name="skillcomposer-rank-download"></a>📦 **Full Merged Checkpoint** (`SkillComposer-Rank-0.6B-Full`)<br>standalone merged 0.6B model on [`tencent/R3-rerank-0.6b`](https://huggingface.co/tencent/R3-rerank-0.6b) | [`SkillComposer-Rank-0.6B-Full.zip`](https://github.com/Edwinbe/SkillComposer/releases/download/v0.1.0/Path-Rank-0.6B-Full.zip)<br><sub>Apache-2.0</sub> |
| 🔌 **LoRA Adapter** (`SkillComposer-Rank-0.6B`)<br>PEFT LoRA adapter on [`tencent/R3-rerank-0.6b`](https://huggingface.co/tencent/R3-rerank-0.6b) | [`SkillComposer-Rank-0.6B.zip`](https://github.com/Edwinbe/SkillComposer/releases/download/v0.1.0/Path-Rank-0.6B.zip)<br><sub>Apache-2.0</sub> |

---

<a name="data-preparation"></a>

## 📄 Data Preparation & Format

📂 Extract the [benchmark archive](#downloads). Set `--benchmark` for retrieval and `--root` for evaluation to the directory containing both `query/` and `skill/`.

```text
MSR-Bench_3000_hf/
├── query/
│   ├── simple.jsonl
│   ├── medium.jsonl
│   └── hard.jsonl
└── skill/
    └── skill.jsonl
```

Choose one of the two SkillComposer-Rank downloads and extract it before use.

- 🔌 **LoRA adapter** · Point `--adapter` to the directory containing `adapter_config.json`.
- 📦 **Merged model** · Pass the model directory to `msr-retrieve --base` or `msr-score --backbone`.

---

<a name="run-the-full-skillcomposer-pipeline"></a>

## 🚀 Run the Full SkillComposer Pipeline

`msr-retrieve` runs the three-phase SkillComposer pipeline from raw queries and a skill library.

<p align="center">
  <a href="assets/skillcomposer/figures/framework.png">
    <img src="assets/skillcomposer/figures/framework.png" alt="Figure 2 (top). Decomposed Retrieval, Path-Aware Reranking, and Reflection and Iteration." width="100%">
  </a>
</p>

1. 🔍 **Decomposed Retrieval**<br>Uses `Qwen/Qwen3.5-9B` to decompose each query into capability requirements and `tencent/R3-embedding-0.6b` to recall 15 candidates for the root query and 3 per subquery.
2. 🧭 **Path-Aware Reranking**<br>Uses `SkillComposer-Rank-0.6B` to score root and full query paths, selecting the optimal skill subset via relevance, coverage, and diversity.
3. 🔄 **Reflection and Iteration**<br>Verifies the selected skill bundle against skill documentation, generates targeted follow-up search queries for unresolved requirements (recalling 5 candidates per new query), and iteratively refines the selection for up to 5 rounds.

<a name="quick-start"></a>

### ⚡ Quick Start

**1. 🖥️ Start an vLLM server**.

```bash
vllm serve Qwen/Qwen3.5-9B \
  --served-model-name Qwen/Qwen3.5-9B \
  --host 127.0.0.1 --port 8000 --max-model-len 32768
```

**2. 📦 Install pipeline dependencies** and run `msr-retrieve` (using either `--adapter /path/to/SkillComposer-Rank-0.6B` or `--base /path/to/SkillComposer-Rank-0.6B-Full`).

```bash
python -m pip install ".[pipeline]"
msr-retrieve \
  --benchmark /path/to/MSR-Bench_3000_hf \
  --adapter /path/to/SkillComposer-Rank-0.6B \
  --run-dir runs/msr-skillcomposer
msr-evaluate runs/msr-skillcomposer/predictions.jsonl \
  --root /path/to/MSR-Bench_3000_hf
```
---

<a name="train-skillcomposer-rank-with-path-credit-grpo"></a>

## 🧠 Train SkillComposer-Rank with Path Credit GRPO

<p align="center">
  <a href="assets/skillcomposer/figures/path-credit-grpo.png">
    <img src="assets/skillcomposer/figures/path-credit-grpo.png" alt="Figure 2 (bottom). Path Credit GRPO training instance, path credit assignment, and policy optimization." width="100%">
  </a>
</p>

🖥️ Training runs on **two CUDA GPUs with NCCL** using [`tencent/R3-rerank-0.6b`](https://huggingface.co/tencent/R3-rerank-0.6b) downloaded locally (including `1_LogitScore/config.json`).

```bash
python -m pip install ".[training]"
torchrun --standalone --nproc-per-node=2 -m training.train \
  --train train.jsonl \
  --library /path/to/MSR-Bench_3000_hf/skill/skill.jsonl \
  --backbone /path/to/R3-rerank-0.6b \
  --output runs/skillcomposer-rank
```

<a name="training-data"></a>

### 📚 Training Data

- 🗂️ `--library` accepts either `MSR-Bench/skill/skill.jsonl` (`id`, `name`, `text`) or a JSONL file with `skill_id`, `name`, and `document`.
- 🔗 Each record in `--train` defines a contrastive path pair.

| Field | Contents |
| --- | --- |
| `pair_id` | 🆔 Unique pair identifier |
| `path_a`<br>`path_b` | 🛤️ Equal-length query history lists sharing the root query and differing in one or more intermediate nodes |
| `current_query` | 💬 Shared current leaf query string |
| `candidate_skill_ids` | 📋 Shared ordered candidate list (default length 8) |
| `positive_skill_ids_a`<br>`positive_skill_ids_b` | ✅ Positive skill IDs for each path state (each state must include at least one positive and one negative candidate) |
| `key_node_index`<br>`task_family_id`<br>*(optional)* | 🏷️ Optional metadata fields (`task_family_id` is used by `split_pairs` to group related pairs) |

<details>
<summary>🧾 <strong>Example training record</strong> · Two paths with a shared leaf</summary>

This synthetic pair uses placeholder skill IDs. The same final question calls for aggregation on path A and plotting on path B. The record below spans multiple lines for readability. Save each pair on one line in `train.jsonl`.

```json
{
  "pair_id": "demo-pair-1",
  "path_a": ["Prepare a monthly sales report.", "Calculate monthly totals in Python."],
  "path_b": ["Prepare a monthly sales report.", "Plot the totals as a bar chart."],
  "current_query": "Which skill can complete this step?",
  "candidate_skill_ids": ["s01", "s02", "s03", "s04", "s05", "s06", "s07", "s08"],
  "positive_skill_ids_a": ["s01"],
  "positive_skill_ids_b": ["s02"]
}
```

</details>

<a name="configuration"></a>

### ⚙️ Configuration

- 🎛️ Default hyperparameters match the paper configuration (`training/defaults.yaml`). Pass `--config` to override hyperparameters or `--smoke` for a quick verification run.
- 💾 LoRA adapters are saved under the specified `--output` directory.
