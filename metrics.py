"""
Ranking metrics. numpy only, so train.py can import them without pulling in eval.py.

Gain function note (DESIGN.md 4.6): the standard exponential gain 2^rel - 1 overflows at
rel = 100. Everything here defaults to LINEAR gain on the raw 0-100 grade. If you switch
to exponential gain, bin the labels to 0-5 first and say so in the run notes — two
evaluation runs using different gains are not comparable.
"""
from __future__ import annotations

import numpy as np


def dcg(gains: np.ndarray, k: int | None = None) -> float:
    gains = np.asarray(gains, dtype=float)
    if k is not None:
        gains = gains[:k]
    if gains.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, gains.size + 2))
    return float(np.sum(gains * discounts))


def ndcg_at_k(scores: np.ndarray, labels: np.ndarray, k: int | None = None,
              exponential: bool = False) -> float:
    """NDCG of the ordering induced by `scores` against graded `labels`.

    Ties in `scores` are broken by label descending, which is the optimistic convention;
    it matters only when a model emits identical scores, and a model that does that has a
    bigger problem than the tie-break.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=float)
    if scores.size == 0 or labels.size == 0:
        return 0.0

    gains = (np.power(2.0, labels) - 1.0) if exponential else labels
    order = np.lexsort((-gains, -scores))
    ideal = np.sort(gains)[::-1]

    ideal_dcg = dcg(ideal, k)
    if ideal_dcg <= 0:
        return 0.0
    return dcg(gains[order], k) / ideal_dcg


def mean_ndcg(groups: dict, k: int | None = None, exponential: bool = False) -> float:
    """groups: {group_id: (scores, labels)}."""
    values = [ndcg_at_k(s, l, k, exponential) for s, l in groups.values()
              if len(s) >= 2]
    return float(np.mean(values)) if values else 0.0


def recall_at_k(scores: np.ndarray, labels: np.ndarray, k: int,
                threshold: float) -> float:
    """Share of items with label >= threshold that land in the top k."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=float)
    relevant = labels >= threshold
    total = int(relevant.sum())
    if total == 0:
        return float("nan")
    top = np.argsort(-scores)[:k]
    return float(relevant[top].sum() / total)


def mrr(scores: np.ndarray, relevant_mask: np.ndarray) -> float:
    """Reciprocal rank of the first relevant item."""
    scores = np.asarray(scores, dtype=float)
    relevant_mask = np.asarray(relevant_mask, dtype=bool)
    if not relevant_mask.any():
        return 0.0
    order = np.argsort(-scores)
    for rank, index in enumerate(order, start=1):
        if relevant_mask[index]:
            return 1.0 / rank
    return 0.0


def kendall_tau(a: np.ndarray, b: np.ndarray) -> float:
    """Tau-b, for teacher-vs-human agreement (DESIGN.md 7, Gate 2)."""
    from scipy.stats import kendalltau
    value = kendalltau(np.asarray(a, dtype=float), np.asarray(b, dtype=float)).correlation
    return float(value) if value == value else 0.0


def cohens_kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Unweighted kappa on discrete band labels."""
    a = np.asarray(a).astype(int)
    b = np.asarray(b).astype(int)
    labels = np.union1d(a, b)
    index = {label: i for i, label in enumerate(labels)}
    n = len(labels)
    matrix = np.zeros((n, n), dtype=float)
    for x, y in zip(a, b):
        matrix[index[x], index[y]] += 1
    total = matrix.sum()
    if total == 0:
        return 0.0
    observed = np.trace(matrix) / total
    expected = float((matrix.sum(0) * matrix.sum(1)).sum()) / (total * total)
    if expected >= 1.0:
        return 0.0
    return float((observed - expected) / (1.0 - expected))
