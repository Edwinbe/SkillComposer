import hashlib
import json

from .common import normalize, rows


REQUIRED_PAIR_FIELDS = (
    "pair_id",
    "current_query",
    "path_a",
    "path_b",
    "positive_skill_ids_a",
    "positive_skill_ids_b",
    "candidate_skill_ids",
)


def validate_pair(pair, library, candidates_per_state=8):
    for key in REQUIRED_PAIR_FIELDS:
        if key not in pair:
            raise ValueError(f"Missing field {key}")

    path_a, path_b = pair["path_a"], pair["path_b"]
    candidate_ids = pair["candidate_skill_ids"]

    if not isinstance(path_a, list) or not isinstance(path_b, list) or len(path_a) != len(path_b) or not path_a:
        raise ValueError("Invalid path arrays")
    if "key_node_index" in pair:
        key_idx = pair["key_node_index"]
        if type(key_idx) is not int or key_idx < 0 or key_idx >= len(path_a):
            raise ValueError("Invalid key_node_index")
    if any(not isinstance(node, str) or not node.strip() for node in path_a + path_b):
        raise ValueError("Empty path node")
    if len(path_a) > 1 and normalize(path_a[0]) != normalize(path_b[0]):
        raise ValueError("Paired paths must share the same root query")
    if [normalize(x) for x in path_a] == [normalize(y) for y in path_b]:
        raise ValueError("Paired paths must differ in at least one intermediate node")
    if not isinstance(pair["current_query"], str) or not pair["current_query"].strip():
        raise ValueError("Empty current_query")
    if (
        len(candidate_ids) != candidates_per_state
        or len(candidate_ids) != len(set(candidate_ids))
        or any(sid not in library for sid in candidate_ids)
    ):
        raise ValueError("Invalid or unknown candidate_skill_ids")

    candidate_set = set(candidate_ids)
    for side in ("a", "b"):
        positives = pair[f"positive_skill_ids_{side}"]
        if len(positives) != len(set(positives)) or not set(positives) < candidate_set or not positives:
            raise ValueError("Each state requires at least one positive and one negative candidate")

    if "task_family_id" in pair and (not isinstance(pair["task_family_id"], str) or not pair["task_family_id"].strip()):
        raise ValueError("Invalid task_family_id")
    return pair


def load_library(path):
    library = {}
    for record in rows(path):
        sid = record.get("skill_id") or record["id"]
        doc = record["document"] if "document" in record else record["text"]
        library[sid] = {
            "skill_id": sid,
            "name": record.get("name", ""),
            "document": doc,
        }
    return library


def load_pairs(path, library, k=8):
    pairs = rows(path)
    seen = set()
    for pair in pairs:
        validate_pair(pair, library, k)
        if pair["pair_id"] in seen:
            raise ValueError(f"Duplicate pair_id: {pair['pair_id']}")
        seen.add(pair["pair_id"])
    return pairs


def split_pairs(pairs, seed=20261023, validation_fraction=0.2):
    """Group connected task families and target skill sets into the same split."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    for pair in pairs:
        family_id = pair.get("task_family_id") or pair["pair_id"]
        family_key = "family:" + normalize(family_id)
        targets = pair.get(
            "target_skill_ids",
            sorted(set(pair["positive_skill_ids_a"]) | set(pair["positive_skill_ids_b"])),
        )
        skill_key = "skills:" + json.dumps(sorted(targets))
        parent[find(skill_key)] = find(family_key)

    groups = {}
    for pair in pairs:
        family_id = pair.get("task_family_id") or pair["pair_id"]
        root = find("family:" + normalize(family_id))
        groups.setdefault(root, []).append(pair)

    train, validation = [], []
    for key, group in sorted(groups.items()):
        value = int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:8], 16) / 2**32
        (validation if value < validation_fraction else train).extend(group)
    return train, validation


def masks_for(pairs, device):
    import torch

    result = []
    for pair in pairs:
        for side in ("a", "b"):
            positives = set(pair[f"positive_skill_ids_{side}"])
            result.append([sid in positives for sid in pair["candidate_skill_ids"]])
    return torch.tensor(result, dtype=torch.bool, device=device)


def context_flip_accuracy(scores, pairs):
    """Compute Context Flip Accuracy over paired A/B states."""
    good = 0
    eligible = 0
    for i, pair in enumerate(pairs):
        ids = pair["candidate_skill_ids"]
        targets = pair.get("target_skill_ids")
        if pair.get("cfa_eligible") is False:
            continue
        if targets is None:
            only_a = set(pair["positive_skill_ids_a"]) - set(pair["positive_skill_ids_b"])
            only_b = set(pair["positive_skill_ids_b"]) - set(pair["positive_skill_ids_a"])
            if len(only_a) != 1 or len(only_b) != 1:
                raise ValueError("Explicit target_skill_ids required for multi-positive pairs")
            targets = [next(iter(only_a)), next(iter(only_b))]
        if len(targets) != 2 or len(set(targets)) != 2 or not set(targets) <= set(ids):
            raise ValueError("Invalid target_skill_ids")
        ia, ib = map(ids.index, targets)
        eligible += 1
        row_a, row_b = scores[2 * i], scores[2 * i + 1]
        aa, ab = float(row_a[ia]), float(row_a[ib])
        ba, bb = float(row_b[ia]), float(row_b[ib])
        good += int(aa > ab and bb > ba)
    return {
        "correct_pairs": good,
        "pairs": len(pairs),
        "eligible_pairs": eligible,
        "cfa_coverage": eligible / len(pairs) if pairs else None,
        "context_flip_accuracy": good / eligible if eligible else None,
    }
