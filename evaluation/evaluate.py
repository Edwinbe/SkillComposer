import argparse
from collections import defaultdict
import json
from pathlib import Path


REPORT_GROUPS = ("single", "multi", "overall")
METRICS = ("SetCom", "R@5", "R@10")


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_references(root):
    query_files = sorted((root / "query").glob("*.jsonl"))
    if not query_files:
        raise ValueError(f"No query JSONL files found under {root / 'query'}")
    references = {}
    for path in query_files:
        for row in rows(path):
            query_id = row["id"]
            gold = frozenset(row["skill_ids"])
            alternatives = frozenset(frozenset(s) for s in row.get("alternative_skill_sets", []))
            if query_id in references or not gold or len(gold) != len(row["skill_ids"]):
                raise ValueError(f"Invalid or duplicate annotation for {query_id}")
            if gold in alternatives or any(len(s) != len(gold) for s in alternatives):
                raise ValueError(f"Invalid alternative skill set for {query_id}")
            references[query_id] = (gold, alternatives)
    return references


def score_ranking(ranking, gold, alternatives):
    prefix = frozenset(ranking[:len(gold)])
    return (
        prefix == gold or prefix in alternatives,
        len(gold.intersection(ranking[:5])) / len(gold),
        len(gold.intersection(ranking[:10])) / len(gold),
    )


def evaluate(root, predictions, *, strict_gold=False):
    references = load_references(root)
    skills = {row["id"] for row in rows(root / "skill" / "skill.jsonl")}
    results = defaultdict(list)
    seen = set()
    for row in rows(predictions):
        query_id, ranking = row["query_id"], row["ranking"]
        if query_id not in references or query_id in seen:
            raise ValueError(f"Unexpected or duplicate query ID: {query_id}")
        if (
            not isinstance(ranking, list)
            or len(ranking) < 10
            or any(not isinstance(skill, str) for skill in ranking)
            or len(set(ranking)) != len(ranking)
            or set(ranking) - skills
        ):
            raise ValueError(f"Expected at least ten unique known skill IDs for {query_id}")
        seen.add(query_id)
        gold, alternatives = references[query_id]
        metrics = score_ranking(ranking, gold, () if strict_gold else alternatives)
        results["single" if len(gold) == 1 else "multi"].append(metrics)
        results["overall"].append(metrics)
    if seen != references.keys():
        raise ValueError(f"Missing rankings for {len(references.keys() - seen)} queries")
    return {
        group: {
            "n": len(results[group]),
            **{
                name: round(100 * sum(values[i] for values in results[group]) / len(results[group]), 8)
                for i, name in enumerate(METRICS)
            },
        }
        for group in REPORT_GROUPS
        if results[group]
    }


def main():
    parser = argparse.ArgumentParser(description="Score MSR-Bench skill rankings.")
    parser.add_argument("predictions", type=Path, help="JSONL file with query_id and ranking for every query")
    parser.add_argument("--root", required=True, type=Path, help="Benchmark directory containing query/ and skill/")
    parser.add_argument("--strict-gold", action="store_true", help="Count only the original Gold set for SetCom")
    args = parser.parse_args()
    result = evaluate(args.root, args.predictions, strict_gold=args.strict_gold)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
