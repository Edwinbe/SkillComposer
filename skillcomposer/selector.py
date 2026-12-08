"""Rank a fixed candidate pool with the MSR-Bench first-stage selector."""
import argparse
from functools import lru_cache
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from evaluation.evaluate import rows


DEFAULT_WEIGHTS = (0.5, 0.5, 0.25)
SCORE_SCALE = 0.0275
GRAM_REGULARIZATION = 1e-6
PREFIX_LENGTH = 3


@lru_cache(maxsize=8)
def prefix_indices(candidate_count):
    return np.asarray(list(permutations(range(candidate_count), PREFIX_LENGTH)), dtype=np.int32)


def rank_skills(candidate_ids, parent_scores, child_scores, skill_gram, weights=DEFAULT_WEIGHTS):
    """Choose an ordered three-skill prefix and append the rest by parent score.

    Logits and both Gram axes follow the supplied candidate order. The Gram
    matrix contains unregularized inner products of the stored skill vectors.
    """
    count = len(candidate_ids)
    if count < PREFIX_LENGTH or len(set(candidate_ids)) != count:
        raise ValueError("Expected at least three distinct candidate IDs")
    parent = np.asarray(parent_scores, dtype=float)
    children = np.asarray(child_scores, dtype=float)
    gram = np.asarray(skill_gram, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if parent.shape != (count,) or children.ndim != 2 or children.shape[1] != count or not len(children):
        raise ValueError("Expected one parent score and at least one row of child scores per candidate")
    if gram.shape != (count, count) or not np.allclose(gram, gram.T):
        raise ValueError("Expected a symmetric Gram matrix aligned with the candidates")
    if weights.shape != (3,) or (weights < 0).any():
        raise ValueError("Expected three nonnegative objective weights")
    if not all(np.isfinite(array).all() for array in (parent, children, gram, weights)):
        raise ValueError("Expected finite scores, Gram entries, and weights")
    gram = gram + np.eye(count) * GRAM_REGULARIZATION

    parent_order = np.argsort(-parent, kind="stable")
    prefixes = parent_order[prefix_indices(count)]
    prefix_values = []
    for length in range(1, PREFIX_LENGTH + 1):
        combinations, inverse = np.unique(
            np.sort(prefixes[:, :length], axis=1), axis=0, return_inverse=True
        )
        relevance = (parent * SCORE_SCALE)[combinations].mean(axis=1)
        coverage = (children * SCORE_SCALE)[:, combinations].max(axis=2).mean(axis=0)
        sign, logdet = np.linalg.slogdet(gram[combinations[:, :, None], combinations[:, None, :]])
        if (sign <= 0).any():
            raise ValueError("Expected positive determinants for regularized prefix Gram matrices")
        objective = weights[0] * relevance + weights[1] * coverage + weights[2] * (logdet / length)
        prefix_values.append(objective[inverse])
    one, two, three = prefix_values
    prefix = prefixes[np.argmax((one + two + three) / PREFIX_LENGTH)].tolist()
    selected = set(prefix)
    return [candidate_ids[i] for i in prefix + [i for i in parent_order if i not in selected]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, help="JSONL with candidate scores and their Gram matrix")
    parser.add_argument("--weights", nargs=3, type=float, default=DEFAULT_WEIGHTS,
                        metavar=("REL", "COV", "DIV"))
    args = parser.parse_args()
    for row in rows(args.scores):
        ranking = rank_skills(row["candidate_ids"], row["parent_scores"], row["child_scores"],
                              row["skill_gram"], args.weights)
        print(json.dumps({"query_id": row["query_id"], "ranking": ranking}))


if __name__ == "__main__":
    main()
