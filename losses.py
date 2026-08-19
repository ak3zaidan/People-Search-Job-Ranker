"""
The three-term training objective (DESIGN.md 5.1).

    L = 0.6 * listwise_softmax_CE(scores_in_group, softmax(grade/tau))
      + 0.3 * Huber(sigmoid(main_logit), grade/100)
      + 0.1 * mean_axis MSE(sigmoid(aux_logit), sub_score/max)

Each term does a different job:

  listwise   Optimizes ordering WITHIN a group, and is where the 0-100 resolution
             actually gets used: relative order survives the +/-5-10 point jitter that
             absolute values do not.

  pointwise  Anchors the absolute scale. Without it, scores are comparable only within a
             list — a job scored highest in a weak list would outrank a mediocre job in a
             strong one — and the product needs a global threshold (76) and a displayed
             "% match". Huber rather than MSE: MSE treats a 73-vs-76 disagreement as real
             signal and squares it, which is exactly the label noise data/variance.py
             measures.

  aux        Free supervision from labels already paid for. Multi-task auxiliary
             regression on related targets is a well-established regularizer, and it
             makes failures diagnosable — if the ranker over-promotes senior roles for
             junior candidates, the seniority_fit head's error shows it directly.

Ablate every term. The Ettin reranker family reached production quality with pointwise
MSE on teacher logits alone; do not assume the complex loss wins.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from config import HUBER_DELTA, LISTWISE_TEMPERATURE, LOSS_WEIGHTS, SUBSCORE_AXES, SUBSCORE_MAX

_AXIS_MAX = torch.tensor([float(SUBSCORE_MAX[a]) for a in SUBSCORE_AXES])


def listwise_softmax_ce(logits: torch.Tensor, grades: torch.Tensor,
                        mask: torch.Tensor | None = None,
                        temperature: float = LISTWISE_TEMPERATURE) -> torch.Tensor:
    """Cross-entropy between the predicted and the grade-derived distribution over a list.

    logits, grades: (G, L). mask: (G, L) bool, True = real item.

    Soft targets rather than a one-hot argmax: with graded labels the whole point is that
    an 84 and a 79 are both good, just ordered. `temperature` controls how peaked the
    target is — at tau=10 on a 0-100 scale, a 20-point gap is roughly a 7x probability
    ratio.
    """
    if mask is None:
        mask = torch.ones_like(logits, dtype=torch.bool)

    neg_inf = torch.finfo(logits.dtype).min
    logits = logits.masked_fill(~mask, neg_inf)
    target_logits = (grades.float() / temperature).masked_fill(~mask, neg_inf)

    target = torch.softmax(target_logits, dim=-1)
    log_pred = torch.log_softmax(logits, dim=-1)

    per_group = -(target * log_pred.masked_fill(~mask, 0.0)).sum(dim=-1)
    # A group with fewer than two real items carries no ordering information.
    valid = mask.sum(dim=-1) >= 2
    if not valid.any():
        return logits.sum() * 0.0
    return per_group[valid].mean()


def pointwise_huber(logits: torch.Tensor, targets: torch.Tensor,
                    mask: torch.Tensor | None = None,
                    delta: float = HUBER_DELTA) -> torch.Tensor:
    """Huber on sigmoid(logit) against a target already normalized to [0, 1]."""
    pred = torch.sigmoid(logits)
    loss = F.huber_loss(pred, targets.float(), reduction="none", delta=delta)
    if mask is not None:
        loss = loss * mask.float()
        denom = mask.float().sum().clamp(min=1.0)
        return loss.sum() / denom
    return loss.mean()


def auxiliary_mse(aux_logits: torch.Tensor, sub_scores: torch.Tensor,
                  valid: torch.Tensor | None = None) -> torch.Tensor:
    """MSE per sub-score axis on sigmoid(logit) vs sub_score / axis_max.

    `sub_scores` is (N, A) with NaN where the grader omitted an axis; those entries are
    masked out rather than imputed, so a missing axis costs nothing instead of teaching
    the model a fabricated zero.
    """
    axis_max = _AXIS_MAX.to(aux_logits.device, aux_logits.dtype)
    targets = sub_scores.float() / axis_max
    present = torch.isfinite(targets)
    if valid is not None:
        present = present & valid.unsqueeze(-1)
    if not present.any():
        return aux_logits.sum() * 0.0

    pred = torch.sigmoid(aux_logits)
    targets = torch.nan_to_num(targets, nan=0.0)
    loss = F.mse_loss(pred, targets, reduction="none") * present.float()
    return loss.sum() / present.float().sum().clamp(min=1.0)


def ranker_loss(main_logits: torch.Tensor, aux_logits: torch.Tensor,
                grades: torch.Tensor, sub_scores: torch.Tensor,
                mask: torch.Tensor, *, pointwise_targets: torch.Tensor | None = None,
                weights: dict[str, float] | None = None) -> tuple[torch.Tensor, dict]:
    """Combined objective.

    Shapes:
        main_logits (G, L)      aux_logits (G, L, A)
        grades      (G, L)      sub_scores (G, L, A)
        mask        (G, L) bool

    `pointwise_targets` (G, L) in [0, 1] lets the caller feed a binned label instead of
    grade/100 — that is the fallback data/variance.py prescribes when the fine scale turns
    out to be noise. Defaults to grades/100.
    """
    weights = weights or LOSS_WEIGHTS
    if pointwise_targets is None:
        pointwise_targets = grades.float() / 100.0

    listwise = listwise_softmax_ce(main_logits, grades, mask)
    pointwise = pointwise_huber(main_logits, pointwise_targets, mask)
    aux = auxiliary_mse(
        aux_logits.reshape(-1, aux_logits.shape[-1]),
        sub_scores.reshape(-1, sub_scores.shape[-1]),
        mask.reshape(-1),
    )

    total = (weights.get("listwise", 0.0) * listwise
             + weights.get("pointwise", 0.0) * pointwise
             + weights.get("aux", 0.0) * aux)

    return total, {
        "loss": float(total.detach()),
        "listwise": float(listwise.detach()),
        "pointwise": float(pointwise.detach()),
        "aux": float(aux.detach()),
    }
