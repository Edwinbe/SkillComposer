<h1 align="center">Beyond Individual Matching: Towards Compositional Multi-Skill Retrieval</h1>
<div align="center">
</div>
This repository provides **SkillComposer** end-to-end multi-skill retrieval from raw queries, the **MSR-Bench** ranking evaluator, the **Path-Rank-0.6B** inference scorer, the first-stage skill-set selector, and the Path Credit GRPO trainer.

## Downloads

Benchmark files and the trained LoRA checkpoint are attached to the [`v0.1.0` Release](https://github.com/Edwinbe/SkillComposer/releases/tag/v0.1.0):

- **Benchmark (`MSR-Bench`)**: [`MSR-Bench_3000_hf.zip`](https://github.com/Edwinbe/SkillComposer/releases/download/v0.1.0/MSR-Bench_3000_hf.zip) (3,000 queries + 34,972 skills, CC BY 4.0)
- **Full Merged Checkpoint (`Path-Rank-0.6B-Full`)**: [`Path-Rank-0.6B-Full.zip`](https://github.com/Edwinbe/SkillComposer/releases/download/v0.1.0/Path-Rank-0.6B-Full.zip) (standalone merged 0.6B model on [`tencent/R3-rerank-0.6b`](https://huggingface.co/tencent/R3-rerank-0.6b), Apache-2.0)
- **LoRA Adapter (`Path-Rank-0.6B`)**: [`Path-Rank-0.6B.zip`](https://github.com/Edwinbe/SkillComposer/releases/download/v0.1.0/Path-Rank-0.6B.zip) (PEFT LoRA adapter on [`tencent/R3-rerank-0.6b`](https://huggingface.co/tencent/R3-rerank-0.6b), Apache-2.0)

## Run the full SkillComposer pipeline

`msr-retrieve` runs the three-phase SkillComposer pipeline from raw queries and a skill library:

1. **Decomposed Retrieval**: Uses `Qwen/Qwen3.5-9B` to decompose each query into capability requirements and `tencent/R3-embedding-0.6b` to recall 15 candidates for the root query and 3 per subquery.
2. **Path-Aware Reranking**: Uses `Path-Rank-0.6B` to score root and full query paths, selecting the optimal skill subset via relevance, coverage, and diversity.
3. **Reflection and Iteration**: Verifies the selected skill bundle against skill documentation, generates targeted follow-up search queries for unresolved requirements (recalling 5 candidates per new query), and iteratively refines the selection for up to 5 rounds.

Start an OpenAI-compatible vLLM server for `Qwen/Qwen3.5-9B`:

```bash
vllm serve Qwen/Qwen3.5-9B \
  --served-model-name Qwen/Qwen3.5-9B \
  --host 127.0.0.1 --port 8000 --max-model-len 32768
```

Install pipeline dependencies and run `msr-retrieve` (using either `--adapter /path/to/Path-Rank-0.6B` or `--base /path/to/Path-Rank-0.6B-Full`):

```bash
python -m pip install ".[pipeline]"
msr-retrieve \
  --benchmark /path/to/MSR-Bench_3000_hf \
  --adapter /path/to/Path-Rank-0.6B \
  --run-dir runs/msr-skillcomposer
msr-evaluate runs/msr-skillcomposer/predictions.jsonl \
  --root /path/to/MSR-Bench_3000_hf
```

- Pass `--rounds 0` to run decomposition, retrieval, and path-aware reranking without iterative reflection.
- Pass `--limit N` to run on the first `N` queries, or `--queries queries.jsonl --library skills.jsonl` to run on custom JSONL inputs (`query_id`/`query` and `id`/`text`).
- On the first run, skill embeddings are encoded and cached in `--run-dir`. Set `--embedding-model`, `--base`, and `--qwen-tokenizer` to local directories with `--local-files-only` for offline execution, and `--device cuda:0` to select the retrieval GPU. Optional `--frozen-embeddings` (`.npy` aligned with library row order) and `--score-library` (`skill_id`/`document` JSONL) are supported for precomputed inputs.
- Runs are automatically checkpointed per query under `--run-dir`; re-running the same command resumes from existing checkpoints.

## Evaluate a ranking

Install the package with Python 3.10 or later:

    python -m pip install .
    msr-evaluate predictions.jsonl --root /path/to/MSR-Bench_3000_hf

The benchmark directory contains `query/simple.jsonl`, `query/medium.jsonl`, `query/hard.jsonl`, and `skill/skill.jsonl`. Each prediction line contains a `query_id` and a `ranking` array of at least ten distinct skill IDs from the benchmark corpus, with one prediction per query.

SetCom checks whether the top `k` ranked skills match the primary reference set (`skill_ids`) or any accepted alternative in `alternative_skill_sets`, where `k` is the reference set size. Pass `--strict-gold` to evaluate SetCom strictly against the primary reference set. R@5 and R@10 are evaluated against the primary reference set in both modes. Metrics are reported as percentages for `single`, `multi`, and `overall`.

## Score candidates with Path-Rank-0.6B

Install inference dependencies and run `msr-score` using either the standalone merged checkpoint (`--backbone /path/to/Path-Rank-0.6B-Full`) or the LoRA adapter (`--adapter /path/to/Path-Rank-0.6B`):

    python -m pip install ".[inference]"
    msr-score candidates.jsonl \
      --adapter /path/to/Path-Rank-0.6B \
      --library /path/to/MSR-Bench_3000_hf/skill/skill.jsonl \
      > scored.jsonl

`msr-score` uses a 4,096-token budget (truncating overlength inputs on the skill document side) and computes `logit("yes") - logit("no")`:

- **Single-path / parent-query mode**: Supply `query_id`, `query` (or `current_query`), optional `history` (defaults to `[]`, retaining `[PATH_CONTEXT]`), and `candidate_ids`. Outputs `scores` and best-first `ranking`.
- **Multi-view selector mode**: Supply `query_id`, `parent_query` (or `query`), `child_paths` (each a `{"history": [...], "query": "..."}` object or serialized `[PATH_CONTEXT]...` string), `candidate_ids`, and optional `skill_gram`. Outputs `parent_scores` and `child_scores` ready for `msr-select`.

## Select a skill set from candidate scores

    msr-select scores.jsonl > predictions.jsonl

Each input JSONL record contains:

| Field | Contents |
|---|---|
| `query_id` | Benchmark query ID |
| `candidate_ids` | Unique skill IDs in candidate order |
| `parent_scores` | Raw parent-query logit for each candidate |
| `child_scores` | One row of raw logits per subquery |
| `skill_gram` | Pairwise inner products of skill embeddings in candidate order |

The selector scales input logits, selects the ordered three-skill prefix maximizing the mean objective over prefixes of lengths 1 to 3, and appends remaining candidates in stable parent-score order. Default weights for relevance, coverage, and diversity are `0.50 0.50 0.25` (customizable via `--weights REL COV DIV`). Supply at least ten candidates per query when generating rankings for `msr-evaluate`.

## Train Path-Rank with Path Credit GRPO

Training runs on two CUDA GPUs with NCCL using [`tencent/R3-rerank-0.6b`](https://huggingface.co/tencent/R3-rerank-0.6b) downloaded locally (including `1_LogitScore/config.json`):

    python -m pip install ".[training]"
    torchrun --standalone --nproc-per-node=2 -m training.train \
      --train train.jsonl \
      --library /path/to/MSR-Bench_3000_hf/skill/skill.jsonl \
      --backbone /path/to/R3-rerank-0.6b \
      --output runs/path-rank

`--library` accepts either `MSR-Bench/skill/skill.jsonl` (`id`, `name`, `text`) or a JSONL file with `skill_id`, `name`, and `document`. Each record in `--train` defines a contrastive path pair:

- `pair_id`: Unique pair identifier
- `path_a`, `path_b`: Equal-length query history lists sharing the root query and differing in one or more intermediate nodes
- `current_query`: Shared current leaf query string
- `candidate_skill_ids`: Shared ordered candidate list (default length 8)
- `positive_skill_ids_a`, `positive_skill_ids_b`: Positive skill IDs for each path state (each state must include at least one positive and one negative candidate)
- `key_node_index`, `task_family_id` *(optional)*: Optional metadata fields (`task_family_id` is used by `split_pairs` to group related pairs)

Default hyperparameters match the paper configuration (`training/defaults.yaml`). Pass `--config` to override hyperparameters or `--smoke` for a quick verification run. LoRA adapters are saved under the specified `--output` directory.
