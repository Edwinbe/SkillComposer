"""Run SkillComposer from original queries and a skill library."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from urllib.parse import urlsplit

import numpy as np

from evaluation.evaluate import rows
from .audit import AuditFailure, Verifier, audit_payload, solve
from .audit_rules import CONFIG, digest, read, save
from .evidence import EvidenceMemoizer
from .paths import expand_paths, make_query
from .selector import GRAM_REGULARIZATION, SCORE_SCALE, rank_skills


EMBEDDING_MODEL = "tencent/R3-embedding-0.6b"
EMBEDDING_REVISION = "9df7e112330d858f4fd0a9d1aa5e1def15d5d25a"


def model_label(value):
    if value is None:
        return None
    path = Path(value)
    return path.name if path.is_dir() else str(value)


def load_documents(path):
    docs = {}
    for record in rows(path):
        sid = record.get("skill_id") or record.get("id")
        doc = record.get("document", record.get("text"))
        if not isinstance(sid, str) or not sid or sid in docs:
            raise ValueError(f"Missing or duplicate skill ID in {path}")
        if not isinstance(doc, str) or not doc.strip():
            raise ValueError(f"Empty skill document for {sid} in {path}")
        docs[sid] = doc
    if len(docs) < 10:
        raise ValueError("Provide a skill library with at least ten distinct skills")
    return docs


def load_queries(inputs, benchmark):
    if benchmark:
        files = sorted((benchmark / "query").glob("*.jsonl"))
        if not files:
            raise ValueError(f"No query JSONL files found under {benchmark / 'query'}")
    else:
        files = [inputs]
    seeds = []
    seen = set()
    for path in files:
        for row in rows(path):
            query_id = row.get("query_id", row.get("id"))
            query = row.get("parent_query", row.get("query"))
            if not isinstance(query_id, str) or not query_id or query_id in seen:
                raise ValueError(f"Missing or duplicate query ID in {path}")
            if not isinstance(query, str) or not query.strip():
                raise ValueError(f"Empty query for {query_id}")
            seen.add(query_id)
            seeds.append({"query_id": query_id, "parent_query": query})
    if not seeds:
        raise ValueError("The query input is empty")
    return seeds


class EmbeddingIndex:
    def __init__(self, model, ids, docs, vector_path, frozen_vectors, batch_size):
        self.model = model
        self.ids = ids
        self.positions = {sid: i for i, sid in enumerate(ids)}
        self.batch_size = batch_size
        if frozen_vectors is not None:
            self.vectors = np.load(frozen_vectors, mmap_mode="r", allow_pickle=False)
        else:
            if not vector_path.exists():
                self.build_vectors(docs, vector_path)
            self.vectors = np.load(vector_path, mmap_mode="r", allow_pickle=False)
        width = self.model.get_sentence_embedding_dimension()
        if self.vectors.shape != (len(ids), width) or self.vectors.dtype.kind != "f":
            raise ValueError("Corpus vectors must match skill-library order and the embedding model dimension")
        if not np.isfinite(self.vectors).all():
            raise ValueError("Corpus embeddings contain nonfinite values")

    def build_vectors(self, docs, target):
        width = self.model.get_sentence_embedding_dimension()
        temp = target.with_suffix(".partial.npy")
        matrix = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=(len(self.ids), width))
        for start in range(0, len(self.ids), self.batch_size):
            chunk = self.ids[start:start + self.batch_size]
            matrix[start:start + len(chunk)] = self.model.encode_document(
                [docs[sid] for sid in chunk], normalize_embeddings=True, convert_to_numpy=True,
                batch_size=self.batch_size, show_progress_bar=False,
            )
        matrix.flush()
        del matrix
        temp.replace(target)

    def search(self, queries, counts):
        start = perf_counter()
        encoded = self.model.encode_query(
            queries, normalize_embeddings=True, convert_to_numpy=True,
            batch_size=self.batch_size, show_progress_bar=False,
        )
        similarities = self.vectors @ encoded.T
        recalled = [
            [self.ids[int(i)] for i in np.argsort(-similarities[:, j], kind="stable")[:count]]
            for j, count in enumerate(counts)
        ]
        return recalled, {"seconds": perf_counter() - start}

    def gram(self, ids):
        vectors = np.asarray(self.vectors[[self.positions[sid] for sid in ids]], dtype=float)
        return vectors @ vectors.T


class RetrievalBackend:
    def __init__(self, index, reranker, docs, score_docs, qwen_tokenizer, microbatch):
        self.index = index
        self.reranker = reranker
        self.docs = docs
        self.score_docs = score_docs
        self.qtok = qwen_tokenizer
        self.evidence_window = EvidenceMemoizer(reranker.tokenizer)
        self.microbatch = microbatch

    payload = audit_payload

    def evidence(self, sid, query):
        return self.evidence_window(self.docs[sid], query, self.reranker.tokenizer)[0]

    def gram(self, row):
        raw = self.index.gram(row["candidate_ids"])
        return raw + np.eye(len(raw)) * GRAM_REGULARIZATION

    def select(self, row):
        return rank_skills(
            row["candidate_ids"], row["parent_logits"], row["child_logits"],
            self.index.gram(row["candidate_ids"]),
        )

    def score(self, row, previous=None):
        started = perf_counter()
        ids = row["candidate_ids"]
        root = make_query([], row["parent_query"])
        paths = {pid: row["path_nodes"][pid]["path_text"] for frontier in row["frontier"].values()
                 for pid in frontier}
        cached = {}
        if previous is not None:
            old_ids = previous["candidate_ids"]
            cached.update(((root, sid), score) for sid, score in zip(old_ids, previous["parent_logits"]))
            for pid, logits in previous["path_logits"].items():
                path = previous["path_nodes"][pid]["path_text"]
                cached.update(((path, sid), score) for sid, score in zip(old_ids, logits))
        missing = list(dict.fromkeys(
            (query, sid) for query in (root, *paths.values()) for sid in ids if (query, sid) not in cached
        ))
        if missing:
            values = self.reranker.score_serialized_queries(
                [(query, self.score_docs[sid]) for query, sid in missing], microbatch=self.microbatch
            )
            if len(values) != len(missing) or not np.isfinite(values).all():
                raise ValueError("Path-Rank returned invalid scores")
            cached.update(zip(missing, values))
        row["parent_logits"] = [cached[root, sid] for sid in ids]
        row["path_logits"] = {pid: [cached[text, sid] for sid in ids] for pid, text in paths.items()}
        row["child_logits"] = [
            np.max([row["path_logits"][pid] for pid in row["frontier"][r["requirement_id"]]], axis=0).tolist()
            for r in row["requirements"]
        ]
        # The audit guards compare calibrated scores. The selector takes raw logits.
        row["parent_scores"] = (np.asarray(row["parent_logits"]) * SCORE_SCALE).tolist()
        row["child_scores"] = (np.asarray(row["child_logits"]) * SCORE_SCALE).tolist()
        return {"new_score_pairs": len(missing), "scoring_seconds": perf_counter() - started}

    def initial(self, seed, decomposition):
        row = {**seed, **decomposition, "path_nodes": {}, "frontier": {}}
        root = seed["parent_query"]
        for req in row["requirements"]:
            rid = req["requirement_id"]
            current = req["search_query"]
            pid = rid + ".r1.q0"
            row["path_nodes"][pid] = {
                "path_id": pid, "parent_path_id": None, "requirement_id": rid,
                "round": 1, "query": current, "path_text": make_query([root, req["capability"]], current),
            }
            row["frontier"][rid] = [pid]
        queries = [root, *(r["search_query"] for r in row["requirements"])]
        counts = [CONFIG["initial_parent_recall"]] + [CONFIG["initial_child_recall"]] * len(row["requirements"])
        recalled, timing = self.index.search(queries, counts)
        row["candidate_ids"] = list(dict.fromkeys(sid for group in recalled for sid in group))
        scores = self.score(row)
        row["baseline_ranking"] = self.select(row)
        return row, {"action": "initial_retrieval", "initial_queries": queries, "recalled": recalled,
                     "recall_timing": timing, **scores}

    def update(self, row, gaps, round_no):
        updated, added_paths = expand_paths(row, gaps, round_no)
        recalled, timing = self.index.search(
            [g["search_query"] for g in gaps], [CONFIG["recall_per_gap"]] * len(gaps)
        )
        updated["candidate_ids"] = list(dict.fromkeys(
            row["candidate_ids"] + [sid for group in recalled for sid in group]
        ))
        scores = self.score(updated, previous=row)
        return updated, {"action": "parallel_path_retrieval", "round": round_no, "queries": gaps,
                         "added_paths": added_paths, "recalled": recalled, "recall_timing": timing, **scores}


def models(args, docs, score_docs, out):
    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer

    from .reranker import PathReranker

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    embedder = SentenceTransformer(
        args.embedding_model, device=device, local_files_only=args.local_files_only,
        model_kwargs={"dtype": dtype}, revision=args.embedding_revision,
    )
    embedder.max_seq_length = 4096
    index = EmbeddingIndex(embedder, list(docs), docs, out / "corpus_embeddings.npy",
                           args.frozen_embeddings, args.embedding_batch_size)
    reranker = PathReranker(
        args.base, adapter=args.adapter, device=device, local_files_only=args.local_files_only,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.qwen_tokenizer, local_files_only=args.local_files_only)
    return RetrievalBackend(index, reranker, docs, score_docs, tokenizer, args.reranker_batch_size)


def write_predictions(out, predictions):
    target = out / "predictions.jsonl"
    temp = out / "predictions.tmp"
    with temp.open("w", encoding="utf-8") as stream:
        for result in predictions:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    temp.replace(target)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--queries", type=Path, help="JSONL with query_id and query")
    inputs.add_argument("--benchmark", type=Path, help="Extracted MSR-Bench release directory")
    parser.add_argument("--library", type=Path, help="JSONL with id and text (default: benchmark's public corpus)")
    parser.add_argument("--score-library", type=Path, help="Optional separate, frozen Path-Rank document JSONL")
    parser.add_argument("--frozen-embeddings", type=Path, help="Optional existing .npy in the exact skill-library row order")
    parser.add_argument("--adapter", type=Path, help="Extracted Path-Rank-0.6B LoRA directory")
    parser.add_argument("--base", help="Standalone Path-Rank model or base R3 reranker path / Hugging Face ID")
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL)
    parser.add_argument("--embedding-revision")
    parser.add_argument("--qwen-tokenizer", default=CONFIG["model"])
    parser.add_argument("--qwen-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--rounds", type=int, choices=range(6), default=5, help="0 = decomposition + recall + rerank only")
    parser.add_argument("--limit", type=int, help="Use the first N queries for a smoke run")
    parser.add_argument("--device", help="PyTorch device, e.g. cuda:0")
    parser.add_argument("--embedding-batch-size", type=int, default=8)
    parser.add_argument("--reranker-batch-size", type=int, default=8)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(argv)
    if args.embedding_model == EMBEDDING_MODEL and args.embedding_revision is None:
        args.embedding_revision = EMBEDDING_REVISION
    if args.library is None:
        if args.benchmark is None:
            parser.error("--library is required with --queries")
        args.library = args.benchmark / "skill" / "skill.jsonl"
    if min(args.embedding_batch_size, args.reranker_batch_size) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch sizes and --limit must be positive")
    if args.adapter is None and args.base is None:
        parser.error("Supply --adapter (LoRA directory) or --base (standalone model path / Hugging Face ID)")
    if args.adapter is not None and not (args.adapter / "adapter_config.json").is_file():
        parser.error("--adapter must point to an extracted Path-Rank adapter directory")
    endpoint = urlsplit(args.qwen_url)
    if endpoint.scheme not in ("http", "https") or not endpoint.hostname or endpoint.username or endpoint.query or endpoint.fragment:
        parser.error("--qwen-url must be an OpenAI-compatible base URL without credentials or query parameters")
    return args


def run(args):
    seeds = load_queries(args.queries, args.benchmark)[:args.limit]
    out = args.run_dir
    out.mkdir(parents=True, exist_ok=True)
    signature = {
        "queries": digest(seeds),
        "library": args.library.name,
        "score_library": args.score_library.name if args.score_library else None,
        "frozen_embeddings": args.frozen_embeddings.name if args.frozen_embeddings else None,
        "adapter": model_label(args.adapter),
        "base": model_label(args.base),
        "embedding_model": model_label(args.embedding_model),
        "embedding_revision": args.embedding_revision,
        "qwen_tokenizer": model_label(args.qwen_tokenizer),
        "qwen_url": args.qwen_url.rstrip("/"),
        "rounds": args.rounds,
        "protocol": digest(CONFIG),
    }
    manifest = out / "run.json"
    if manifest.exists():
        if read(manifest) != signature:
            raise ValueError("Inputs or settings changed. Use a new --run-dir.")
    else:
        if any(out.iterdir()):
            raise ValueError("--run-dir must be empty or contain the matching run.json")
        save(manifest, signature)
    results = [(seed, out / "results" / (digest(seed["query_id"]) + ".json")) for seed in seeds]
    pending = [(seed, result) for seed, result in results if not result.is_file()]
    if pending:
        docs = load_documents(args.library)
        score_docs = load_documents(args.score_library) if args.score_library else docs
        if docs.keys() != score_docs.keys():
            raise ValueError("The score library must contain exactly the same skill IDs as the retrieval library")
        # Check the endpoint before building the corpus index.
        verifier = Verifier(None, out, [args.qwen_url.rstrip("/")])
        backend = models(args, docs, score_docs, out)
        verifier.backend = backend

        def progress(query_id, stage, round_no):
            print(json.dumps({"query_id": query_id, "stage": stage, "round": round_no}), file=sys.stderr, flush=True)

        for seed, result in pending:
            value = solve(seed, backend, verifier, progress, round_limit=args.rounds)
            save(result, value)
    predictions = []
    for seed, result in results:
        record = read(result)
        if record["query_id"] != seed["query_id"]:
            raise ValueError("A saved result does not match its input query")
        predictions.append({"query_id": record["query_id"], "ranking": record["rankings"]["final"]})
    write_predictions(out, predictions)
    return out / "predictions.jsonl"


def main():
    parser_args = parse_args()
    try:
        result = run(parser_args)
    except (AuditFailure, OSError, ValueError) as error:
        raise SystemExit(f"msr-retrieve: {error}") from error
    print(result)


if __name__ == "__main__":
    main()

