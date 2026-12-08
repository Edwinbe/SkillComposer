"""Score candidate skills on MSR-Bench queries or query paths with Path-Rank."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.evaluate import rows
from .reranker import PathReranker, make_query


def load_skill_documents(path):
    docs = {}
    for record in rows(Path(path)):
        sid = record.get("skill_id") or record["id"]
        docs[sid] = record["document"] if "document" in record else record["text"]
    return docs


def _serialize_view(view):
    if isinstance(view, str):
        if view.startswith("[PATH_CONTEXT]\n"):
            return view
        return make_query((), view)
    if isinstance(view, dict):
        history = view.get("history", ())
        current = view["current_query"] if "current_query" in view else view["query"]
        return make_query(history, current)
    raise ValueError(f"Unsupported subquery view format: {type(view)!r}")


def score_record(reranker, record, docs, microbatch=16):
    candidate_ids = record["candidate_ids"]
    if not candidate_ids or len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("Expected non-empty unique candidate_ids")
    missing = [sid for sid in candidate_ids if sid not in docs]
    if missing:
        raise ValueError(f"Unknown skill IDs in candidate_ids: {missing[:3]}")

    # Multi-view selector mode: produces parent_scores and child_scores for msr-select
    if "child_paths" in record or "child_queries" in record:
        parent_text = record["parent_query"] if "parent_query" in record else record["query"]
        parent_prompt = make_query((), parent_text)
        children_raw = record.get("child_paths") if "child_paths" in record else record["child_queries"]
        if not children_raw:
            raise ValueError("Expected at least one entry in child_paths / child_queries")
        child_prompts = [_serialize_view(v) for v in children_raw]

        pairs = [(parent_prompt, docs[sid]) for sid in candidate_ids]
        for cp in child_prompts:
            pairs.extend((cp, docs[sid]) for sid in candidate_ids)

        all_scores = reranker.score_serialized_queries(pairs, microbatch=microbatch)
        n = len(candidate_ids)
        parent_scores = all_scores[:n]
        child_scores = [all_scores[(i + 1) * n : (i + 2) * n] for i in range(len(child_prompts))]

        out = {
            "query_id": record["query_id"],
            "candidate_ids": candidate_ids,
            "parent_scores": parent_scores,
            "child_scores": child_scores,
        }
        if "skill_gram" in record:
            out["skill_gram"] = record["skill_gram"]
        return out

    # Single-path / parent-query reranking mode: produces scores and best-first ranking
    if "serialized_query" in record:
        prompt = record["serialized_query"]
    else:
        current = record["current_query"] if "current_query" in record else record["query"]
        history = record.get("history", ())
        prompt = make_query(history, current)

    scores = reranker.score_serialized_queries(
        [(prompt, docs[sid]) for sid in candidate_ids],
        microbatch=microbatch,
    )
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    ranking = [candidate_ids[int(i)] for i in order]
    out = {}
    if "query_id" in record:
        out["query_id"] = record["query_id"]
    out["candidate_ids"] = candidate_ids
    out["scores"] = scores
    out["ranking"] = ranking
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="JSONL with queries/paths and candidate_ids")
    parser.add_argument("--library", required=True, type=Path, help="MSR-Bench skill/skill.jsonl or library JSONL")
    parser.add_argument("--adapter", type=Path, default=None, help="Path-Rank LoRA checkpoint directory")
    parser.add_argument(
        "--backbone",
        default=None,
        help="Base R3 reranker path or Hugging Face ID (defaults to adapter config or tencent/R3-rerank-0.6b)",
    )
    parser.add_argument("--max-length", type=int, default=4096, help="Maximum prompt token length (default: 4096)")
    parser.add_argument("--microbatch", type=int, default=16, help="Scoring microbatch size (default: 16)")
    parser.add_argument("--device", default=None, help="Torch device (defaults to cuda if available else cpu)")
    parser.add_argument("--local-files-only", action="store_true", help="Do not download model files from Hugging Face")
    args = parser.parse_args()

    docs = load_skill_documents(args.library)
    reranker = PathReranker(
        base=args.backbone,
        max_length=args.max_length,
        adapter=args.adapter,
        device=args.device,
        local_files_only=args.local_files_only,
    )
    for record in rows(args.inputs):
        result = score_record(reranker, record, docs, microbatch=args.microbatch)
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
