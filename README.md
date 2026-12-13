<h1 align="center">
  <img src="assets/skillcomposer/SkillComposer_logo.png" alt="SkillComposer" width="480"><br>
  <sup>Beyond Individual Matching: Towards Compositional Multi-Skill Retrieval</sup>
</h1>

<p align="center">
  <a href="https://github.com/Edwinbe/SkillComposer/releases/tag/v0.1.0"><img src="assets/skillcomposer/badges/badge-release.svg" alt="Release v0.1.0"></a>
  <a href="#evaluate-a-ranking"><img src="assets/skillcomposer/badges/badge-python.svg" alt="Python 3.10+"></a>
  <a href="#downloads"><img src="assets/skillcomposer/badges/badge-benchmark.svg" alt="MSR-Bench 3,000 queries"></a>
  <a href="#score-candidates-with-skillcomposer-rank-06b"><img src="assets/skillcomposer/badges/badge-model.svg" alt="SkillComposer-Rank-0.6B"></a>
</p>

<p align="center">
  <a href="#project-introduction">📖&nbsp;Intro</a> &nbsp;
  <a href="#key-features">✨&nbsp;Features</a> &nbsp;
  <a href="#directory-structure">📂&nbsp;Structure</a> &nbsp;
  <a href="#installation">🛠️&nbsp;Setup</a> &nbsp;
  <a href="#data-preparation">📄&nbsp;Data</a> &nbsp;
  <a href="#main-modules">🧰&nbsp;Modules</a> &nbsp;
  <a href="#contact">🤝&nbsp;Community</a> &nbsp;
  <a href="#star-history">⭐&nbsp;Stars</a><br>
  <a href="#downloads">📥&nbsp;Downloads</a> &nbsp;
  <a href="#run-the-full-skillcomposer-pipeline">🚀&nbsp;Pipeline</a> &nbsp;
  <a href="#quick-start">⚡&nbsp;Quick&nbsp;Start</a> &nbsp;
  <a href="#evaluate-a-ranking">🧪&nbsp;Evaluation</a> &nbsp;
  <a href="#skillcomposer-results">📊&nbsp;Results</a> &nbsp;
  <a href="#score-candidates-with-skillcomposer-rank-06b">🎯&nbsp;Scoring</a> &nbsp;
  <a href="#select-a-skill-set-from-candidate-scores">🧩&nbsp;Selection</a> &nbsp;
  <a href="#train-path-rank-with-path-credit-grpo">🧠&nbsp;Training</a>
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

> 📊 **[SetCom](#skillcomposer-results)** · **50.40%** on MSR-Bench (overall) and **71.36%** on SkillRet (Table 1).

---

<a name="key-features"></a>

## ✨ Key Features

- 🔍 **[Find complementary skills](#run-the-full-skillcomposer-pipeline)** by searching with the original query and its subqueries.
- 🧭 **[Score skills in context](#score-candidates-with-skillcomposer-rank-06b)** with Path-Rank, which uses the queries leading to each subtask.
- 🧩 **[Select a skill set](#select-a-skill-set-from-candidate-scores)** using relevance, coverage, and diversity.
- 🔄 **[Check for gaps](#quick-start)** against skill documentation and search again for unmet requirements.
- 🧪 **[Evaluate rankings](#evaluate-a-ranking)** with SetCom, R@5, and R@10.
- 🧠 **[Train Path-Rank](#train-path-rank-with-path-credit-grpo)** on contrastive path pairs with Path Credit GRPO.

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
│   ├── reranker.py                # Path-Rank model loading and inference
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

| Task and prerequisites | Installation command |
| :--- | :--- |
| 🧪 **Evaluation or selection**<br>Rankings for evaluation, scores and a Gram matrix for selection | `python -m pip install .` |
| 🚀 **Full pipeline**<br>A separate [vLLM server](#quick-start) and a Path-Rank checkpoint | `python -m pip install ".[pipeline]"` |
| 🎯 **Scoring**<br>A merged checkpoint or a LoRA adapter with `peft` | `python -m pip install ".[inference]"` |
| 🧠 **Training**<br>Two CUDA GPUs with NCCL and a local backbone | `python -m pip install ".[training]"` |

---

<a name="downloads"></a>

## 📥 Downloads

Benchmark files and the trained LoRA checkpoint are attached to the [`v0.1.0` Release](https://github.com/Edwinbe/SkillComposer/releases/tag/v0.1.0).

| Resource | Download & license |
| :--- | :---: |
| 📚 **Benchmark** (`MSR-Bench`)<br>3,000 queries + 34,972 skills | [`MSR-Bench_3000_hf.zip`](https://github.com/Edwinbe/SkillComposer/releases/download/v0.1.0/MSR-Bench_3000_hf.zip)<br><sub>CC BY 4.0</sub> |
| 📦 **Full Merged Checkpoint** (`SkillComposer-Rank-0.6B-Full`)<br>standalone merged 0.6B model on [`tencent/R3-rerank-0.6b`](https://huggingface.co/tencent/R3-rerank-0.6b) | [`SkillComposer-Rank-0.6B-Full.zip`](https://github.com/Edwinbe/SkillComposer/releases/download/v0.1.0/Path-Rank-0.6B-Full.zip)<br><sub>Apache-2.0</sub> |
| 🔌 **LoRA Adapter** (`SkillComposer-Rank-0.6B`)<br>PEFT LoRA adapter on [`tencent/R3-rerank-0.6b`](https://huggingface.co/tencent/R3-rerank-0.6b) | [`SkillComposer-Rank-0.6B.zip`](https://github.com/Edwinbe/SkillComposer/releases/download/v0.1.0/Path-Rank-0.6B.zip)<br><sub>Apache-2.0</sub> |

<details>
<summary>📊 <strong>MSR-Bench</strong> · Skill and query distributions by domain (Figure 4)</summary>

<p align="center">
  <a href="assets/skillcomposer/figures/msr-bench.png">
    <img src="assets/skillcomposer/figures/msr-bench.png" alt="Figure 4. Skill counts and query counts across the eight MSR-Bench domains." width="100%">
  </a>
</p>

</details>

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

Choose one of the two Path-Rank downloads and extract it before use.

- 🔌 **LoRA adapter** · Point `--adapter` to the directory containing `adapter_config.json`.
- 📦 **Merged model** · Pass the model directory to `msr-retrieve --base` or `msr-score --backbone`.

<details>
<summary>📝 <strong>Custom JSONL example</strong> · One query and ten skills</summary>

These synthetic records illustrate the input format. Save each block as UTF-8 JSONL with one object per line. Use unique string IDs and at least ten distinct skills.

**💬 `queries.jsonl`**

```jsonl
{"query_id":"demo-1","query":"Analyze monthly sales in Python and plot a bar chart."}
```

**📚 `skills.jsonl`**

```jsonl
{"id":"s01","name":"Monthly totals","text":"Group sales by month and sum revenue in Python."}
{"id":"s02","name":"Bar chart","text":"Plot monthly totals as a bar chart."}
{"id":"s03","name":"PDF export","text":"Export a document to PDF."}
{"id":"s04","name":"Translation","text":"Translate a product description."}
{"id":"s05","name":"Scheduling","text":"Schedule a calendar event."}
{"id":"s06","name":"Transcription","text":"Transcribe a recorded meeting."}
{"id":"s07","name":"Image resize","text":"Resize product images."}
{"id":"s08","name":"Deduplication","text":"Remove duplicate contact records."}
{"id":"s09","name":"Spelling","text":"Check spelling in a report."}
{"id":"s10","name":"Compression","text":"Compress files into a ZIP archive."}
```

**▶️ Run with custom inputs** after completing the [server and package setup](#quick-start). Replace the adapter path with your local directory.

```bash
msr-retrieve \
  --queries queries.jsonl \
  --library skills.jsonl \
  --adapter /path/to/SkillComposer-Rank-0.6B \
  --run-dir runs/demo
```

**📤 `runs/demo/predictions.jsonl`** will contain one ranking per query. The following example illustrates the output format. The actual order depends on the model.

```jsonl
{"query_id":"demo-1","ranking":["s01","s02","s05","s08","s04","s03","s07","s10","s06","s09"]}
```

</details>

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

**1. 🖥️ Start an OpenAI-compatible vLLM server** for `Qwen/Qwen3.5-9B`.

```bash
vllm serve Qwen/Qwen3.5-9B \
  --served-model-name Qwen/Qwen3.5-9B \
  --host 127.0.0.1 --port 8000 --max-model-len 32768
```

🔎 In a second terminal, check that the server lists `Qwen/Qwen3.5-9B` before starting retrieval.

```bash
curl http://127.0.0.1:8000/v1/models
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

> 🧪 **Trying a few queries?** Add `--limit 5` to `msr-retrieve` and use a fresh directory such as `--run-dir runs/smoke`. Inspect `runs/smoke/predictions.jsonl` directly. Run `msr-evaluate` on the full benchmark only after generating a ranking for every reference query.

<details>
<summary>⚙️ <strong>Runtime Options</strong> · Rounds, custom inputs, offline execution, and checkpoints</summary>

- ⏭️ Pass `--rounds 0` to run decomposition, retrieval, and path-aware reranking without iterative reflection.
- 📝 Pass `--limit N` to run on the first `N` queries, or `--queries queries.jsonl --library skills.jsonl` to run on custom JSONL inputs (`query_id`/`query` and `id`/`text`).
- 💾 On the first run, skill embeddings are encoded and cached in `--run-dir`.
- 🔌 Set `--embedding-model`, `--base`, and `--qwen-tokenizer` to local directories with `--local-files-only` for offline execution, and `--device cuda:0` to select the retrieval GPU.
- 🗂️ Optional `--frozen-embeddings` (`.npy` aligned with library row order) and `--score-library` (`skill_id`/`document` JSONL) are supported for precomputed inputs.
- 🔖 Runs are automatically checkpointed per query under `--run-dir`. Re-running the same command resumes from existing checkpoints.
- 🌐 Use `--qwen-url` to change the server base URL (default `http://127.0.0.1:8000/v1`).
- 📁 Choose a new `--run-dir` when changing inputs or settings.

</details>

---

<a name="evaluate-a-ranking"></a>

## 🧪 Evaluate a Ranking

🐍 Install the package with **Python 3.10 or later**.

```bash
python -m pip install .
msr-evaluate predictions.jsonl --root /path/to/MSR-Bench_3000_hf
```

<a name="input-format"></a>

### 📂 Input Format

- 📁 The benchmark directory contains `query/simple.jsonl`, `query/medium.jsonl`, `query/hard.jsonl`, and `skill/skill.jsonl`.
- 📝 Each prediction line contains a `query_id` and a `ranking` array of **at least ten distinct skill IDs** from the benchmark corpus, with one prediction per query.

🔗 See the [custom JSONL example](#data-preparation) for the prediction format. For MSR-Bench, use the IDs from its own query files and skill library.

<a name="metrics"></a>

### 📐 Metrics

- 🎯 **SetCom** checks whether the top `k` ranked skills match the primary reference set (`skill_ids`) or any accepted alternative in `alternative_skill_sets`, where `k` is the reference set size. Pass `--strict-gold` to evaluate SetCom strictly against the primary reference set.
- 🔍 **R@5** and **R@10** are evaluated against the primary reference set in both modes.
- 📈 Metrics are reported as percentages for `single`, `multi`, and `overall`.

<a name="skillcomposer-results"></a>

### 📊 SkillComposer Results

| Dataset | SetCom | R@5 | R@10 |
| --- | ---: | ---: | ---: |
| MSR-Bench · Single-skill | 97.92 | 99.35 | 99.35 |
| MSR-Bench · Multi-skill | 33.96 | 67.64 | 72.69 |
| **MSR-Bench · Overall** | **50.40** | **75.79** | **79.54** |
| SkillRet | 71.36 | 89.93 | 92.79 |

<details>
<summary>📋 <strong>Table 1</strong> · Full results on MSR-Bench and SkillRet</summary>

<p align="center">
  <a href="assets/skillcomposer/figures/results.png">
    <img src="assets/skillcomposer/figures/results.png" alt="Table 1. Results on MSR-Bench and SkillRet for retrieval frameworks and reranking backbones." width="100%">
  </a>
</p>

Single-skill and Multi-skill denote queries requiring one and at least two skills, respectively, while Overall covers the entire MSR-Bench. Dark shades highlight our method, while light shades indicate the best baseline.

</details>

---

<a name="score-candidates-with-skillcomposer-rank-06b"></a>

## 🎯 Score Candidates with SkillComposer-Rank-0.6B

📦 Install inference dependencies and run `msr-score` using either the standalone merged checkpoint (`--backbone /path/to/SkillComposer-Rank-0.6B-Full`) or the LoRA adapter (`--adapter /path/to/SkillComposer-Rank-0.6B`).

> 🔌 **LoRA scoring** · Run `python -m pip install peft` before using `--adapter` if you only install `.[inference]`. The `pipeline` and `training` extras already include `peft`.

```bash
python -m pip install ".[inference]"
msr-score candidates.jsonl \
  --adapter /path/to/SkillComposer-Rank-0.6B \
  --library /path/to/MSR-Bench_3000_hf/skill/skill.jsonl \
  > scored.jsonl
```

🧮 `msr-score` uses a 4,096-token budget (truncating overlength inputs on the skill document side) and computes `logit("yes") - logit("no")`.

<a name="single-path--parent-query-mode"></a>

### 🧭 Single-Path / Parent-Query Mode

- 📥 Supply `query_id`, `query` (or `current_query`), optional `history` (defaults to `[]`, retaining `[PATH_CONTEXT]`), and `candidate_ids`.
- 📤 Outputs `scores` and best-first `ranking`.

<a name="multi-view-selector-mode"></a>

### 🔀 Multi-View Selector Mode

- 📥 Supply `query_id`, `parent_query` (or `query`), `child_paths` (each a `{"history": [...], "query": "..."}` object or serialized `[PATH_CONTEXT]...` string), `candidate_ids`, and optional `skill_gram`.
- 📤 Outputs `parent_scores` and `child_scores` ready for `msr-select`.

🔗 **Passing scores to the selector** · Include `skill_gram` in each multi-view input record. `msr-score` passes this matrix through unchanged. Its rows and columns must follow `candidate_ids`. Single-path mode already returns a ranking.

---

<a name="select-a-skill-set-from-candidate-scores"></a>

## 🧩 Select a Skill Set from Candidate Scores

📥 **Existing scores** · Use this command if your candidate scores and Gram matrix are in `scores.jsonl`.

```bash
msr-select scores.jsonl > predictions.jsonl
```

🔗 **From Path-Rank** · If you saved the [multi-view output](#multi-view-selector-mode) with its Gram matrix as `scored.jsonl`, use this command instead.

```bash
msr-select scored.jsonl > predictions.jsonl
```

Each input JSONL record contains the following fields.

| Field | Contents |
| --- | --- |
| `query_id` | 🏷️ Benchmark query ID |
| `candidate_ids` | 📋 Unique skill IDs in candidate order |
| `parent_scores` | 🌳 Raw parent-query logit for each candidate |
| `child_scores` | 🌿 One row of raw logits per subquery |
| `skill_gram` | 📐 Pairwise inner products of skill embeddings in candidate order |

- 🔢 The selector scales input logits, selects the ordered three-skill prefix maximizing the mean objective over prefixes of lengths 1 to 3, and appends remaining candidates in stable parent-score order.
- ⚖️ Default weights for relevance, coverage, and diversity are `0.50 0.50 0.25` (customizable via `--weights REL COV DIV`).

> 💡 Supply **at least ten candidates per query** when generating rankings for `msr-evaluate`.

---

<a name="train-path-rank-with-path-credit-grpo"></a>

## 🧠 Train Path-Rank with Path Credit GRPO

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
  --output runs/path-rank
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

This synthetic pair uses the [example skill IDs](#data-preparation). The same final question calls for aggregation on path A and plotting on path B. The record below spans multiple lines for readability. Save each pair on one line in `train.jsonl`.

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

---

<a name="main-modules"></a>

## 🧰 Main Modules

| Entry point | Purpose and source |
| :--- | :--- |
| 🔍 `msr-retrieve` | Retrieve and rank skills for each query. [`retrieve.py`](https://github.com/Edwinbe/SkillComposer/blob/main/skillcomposer/retrieve.py) |
| 🧪 `msr-evaluate` | Compare predicted rankings with MSR-Bench references. [`evaluate.py`](https://github.com/Edwinbe/SkillComposer/blob/main/evaluation/evaluate.py) |
| 🎯 `msr-score` | Score candidate skills against a query or a set of query paths. [`score.py`](https://github.com/Edwinbe/SkillComposer/blob/main/skillcomposer/score.py) |
| 🧩 `msr-select` | Rank candidates using their scores and skill Gram matrix. [`selector.py`](https://github.com/Edwinbe/SkillComposer/blob/main/skillcomposer/selector.py) |
| 🧠 `training.train` | Train Path-Rank with Path Credit GRPO using `torchrun`. [`train.py`](https://github.com/Edwinbe/SkillComposer/blob/main/training/train.py) |

---

<a name="contact"></a>

## 🤝 Contact & Contribution

- 💬 [GitHub Issues](https://github.com/Edwinbe/SkillComposer/issues) · Browse questions and reports about SkillComposer.
- 🔀 [Pull Requests](https://github.com/Edwinbe/SkillComposer/pulls) · Review and discuss proposed changes.

---

<a name="star-history"></a>

## ⭐ Star History

<p align="center">
  <a href="https://www.star-history.com/#Edwinbe/SkillComposer&amp;Date">
    <img src="https://api.star-history.com/svg?repos=Edwinbe/SkillComposer&amp;type=Date" alt="SkillComposer star history on GitHub" width="680">
  </a>
</p>
