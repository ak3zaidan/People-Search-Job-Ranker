"""
Final-stage scoring: neural relevance x explicit adjustments (DESIGN.md 5.2).

Replaces the LightGBM fusion layer with a readable Python function. The cross-encoder
already absorbed most of the location/seniority signal from the same LLM grades a GBDT
would learn from; what a transformer genuinely cannot do is exact arithmetic. That is what
this file does, in ~8 named factors instead of 40 tree features.

    final = sigmoid(ce_score) x  eligibility x experience x salary
                              x  location x recency x company x volume x employment

Design choices worth knowing:

  * MULTIPLICATIVE, not additive. Each factor answers "what fraction of this job's appeal
    survives this mismatch?", which composes sensibly and keeps the result on the same
    0-1 scale as the base probability. An additive boost (today's
    TARGET_COMPANY_BOOST = 0.30) can push a bad job above a good one on its own; a
    multiplicative one cannot.

  * The base is a PROBABILITY, not a raw logit. The pointwise Huber term in losses.py
    trains sigmoid(ce_score) to approximate grade/100, so the base is already roughly
    calibrated and the displayed "% match" needs no separate fitted artifact.

  * Every factor returns a REASON. In a hiring product you want to be able to say why a
    job ranked where it did. explain() reconstructs that for any (profile, job).

  * The constants are TUNED, not guessed — see tune() and README. Hand-picking them is
    how backend/generate_recs.py ended up with RECENCY_BOOST = 0.15, a number nobody
    validated. The difference here is that there is a test set to fit against.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Sequence

from features import FEATURE_NAMES, feature_dict


@dataclass(frozen=True)
class Weights:
    """Every tunable constant, in one place. tune() fits these; nothing else is magic.

    INVARIANT: every factor lies in (0, 1]. 1.0 means "no penalty", never "bonus".

    That is deliberate. With boosts above 1.0, a strong job with several small boosts
    multiplies past 1.0, gets clamped, and displays 99% — so every good job shows 99% and
    the percentage stops discriminating at exactly the top of the list, which is the same
    defect as normalizing within a list. Keeping every factor <= 1 means the final score
    can never exceed sigmoid(ce_score), the quantity the pointwise loss actually
    calibrated, so the displayed percentage stays anchored to something measured.

    Preferences are expressed as smaller penalties for the preferred case rather than
    bonuses: a target company is 1.0 and everything else 0.85, which orders identically to
    target=1.25/other=1.0 but cannot saturate.
    """

    # -- experience ---------------------------------------------------------------
    # Slack (in years) before any penalty applies. Mirrors backend
    # EXPERIENCE_RANGE_PADDING = 2.
    exp_tolerance: float = 2.0
    # Penalty per year beyond tolerance. Under-qualified is penalized harder than
    # over-qualified: a job demanding 5 more years than you have will usually reject
    # you, whereas one demanding 5 fewer is merely a downshift you might still want.
    exp_penalty_under: float = 0.10
    exp_penalty_over: float = 0.05
    exp_floor: float = 0.35

    # -- salary -------------------------------------------------------------------
    # Continuous in the pay/target ratio rather than bucketed. An earlier bucketed
    # version gave pay at 58% of target the same mild penalty as pay at 95%, because the
    # severe bucket keyed off an explicit min_salary_usd that most profiles do not have.
    salary_knee: float = 0.60          # ratio at or below which the full penalty applies
    salary_worst: float = 0.70         # factor at the knee
    salary_below_floor: float = 0.65   # explicit walk-away number breached: at most this
    salary_unknown: float = 1.0        # never punish a posting for omitting pay

    # -- location -----------------------------------------------------------------
    location_same_city: float = 1.0
    location_remote: float = 0.98          # remote and they want remote
    location_same_state: float = 0.97
    location_same_country: float = 0.90
    location_relocating: float = 0.85      # abroad but willing to move
    location_foreign_onsite: float = 0.45  # onsite abroad, not willing to relocate

    # -- recency ------------------------------------------------------------------
    # Replaces RECENCY_BOOST = 0.15. Same 1/sqrt(age) shape, expressed as decay from 1.0
    # so a day-old posting is unpenalized rather than boosted.
    recency_decay: float = 0.12
    recency_unknown: float = 1.0

    # -- company ------------------------------------------------------------------
    company_target: float = 1.0        # on their target list
    company_notable: float = 0.97      # carries a company_tag
    company_other: float = 0.93

    # -- posting volume (spam) ----------------------------------------------------
    # One role fanned out across many cities. Discount the duplicates so a single
    # employer cannot flood the head; _diversify_by_company downstream is the backstop.
    dup_tolerance: int = 2
    dup_penalty: float = 0.06
    dup_floor: float = 0.55

    # -- employment type ----------------------------------------------------------
    internship_mismatch: float = 0.40

    # -- display ------------------------------------------------------------------
    # Never show a literal 100%: it reads as a guarantee we cannot make.
    max_display_pct: int = 99

    tuned_on: str = field(default="defaults (untuned)", compare=False)


DEFAULT_WEIGHTS = Weights()


@dataclass
class Factor:
    name: str
    value: float
    reason: str


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _ok(x: float | None) -> bool:
    return x is not None and x == x  # rejects NaN


# ---------------------------------------------------------------------------------------
# Factors
# ---------------------------------------------------------------------------------------

def _experience(f: dict, w: Weights) -> Factor:
    delta = f.get("exp_delta")
    if not _ok(delta):
        return Factor("experience", 1.0, "experience level unknown")
    excess = abs(delta) - w.exp_tolerance
    if excess <= 0:
        return Factor("experience", 1.0, f"experience within {w.exp_tolerance:g}y")
    rate = w.exp_penalty_under if delta > 0 else w.exp_penalty_over
    value = max(w.exp_floor, 1.0 - rate * excess)
    direction = "under-qualified" if delta > 0 else "over-qualified"
    return Factor("experience", value, f"{direction} by {abs(delta):.0f}y")


def _salary(f: dict, w: Weights) -> Factor:
    """Continuous in pay/target.

    Only real `pay_range_*` counts — `ai_salary` is a model estimate and far too noisy to
    reject a job on. A posting that states no pay is left alone entirely: omission is not
    evidence of a bad salary, and penalizing it would systematically bury every employer
    whose policy is not to publish bands.
    """
    if f.get("has_real_pay") != 1.0:
        return Factor("salary", w.salary_unknown, "no stated pay range")
    ratio = f.get("salary_ratio")
    if not _ok(ratio):
        return Factor("salary", w.salary_unknown, "no salary target on profile")

    if ratio >= 1.0:
        return Factor("salary", 1.0, f"pay at {ratio:.0%} of target")

    span = max(1e-6, 1.0 - w.salary_knee)
    position = max(0.0, (ratio - w.salary_knee) / span)          # 0 at knee, 1 at target
    value = w.salary_worst + (1.0 - w.salary_worst) * position

    # An explicitly breached walk-away number caps the factor regardless of the curve.
    if f.get("salary_meets_floor") == 0.0:
        value = min(value, w.salary_below_floor)
        return Factor("salary", value, f"below their floor ({ratio:.0%} of target)")
    return Factor("salary", value, f"pay at {ratio:.0%} of target")


def _location(f: dict, w: Weights) -> Factor:
    if f.get("same_city") == 1.0:
        return Factor("location", w.location_same_city, "same city")
    if f.get("is_remote") == 1.0 and f.get("remote_match") == 1.0:
        return Factor("location", w.location_remote, "remote and they want remote")
    if f.get("same_state") == 1.0:
        return Factor("location", w.location_same_state, "same state")
    if f.get("same_country") == 1.0:
        return Factor("location", w.location_same_country, "same country, different metro")
    if f.get("remote_match") == 1.0:
        return Factor("location", w.location_relocating, "abroad but open to relocating")
    return Factor("location", w.location_foreign_onsite, "onsite in another country")


def _recency(f: dict, w: Weights) -> Factor:
    hours = f.get("hours_since_posted")
    if not _ok(hours):
        return Factor("recency", w.recency_unknown, "post date unknown")
    age_days = max(1.0, math.ceil(hours / 24.0))
    # 1.0 for a fresh posting, decaying toward (1 - recency_decay) as it ages.
    value = 1.0 - w.recency_decay * (1.0 - 1.0 / math.sqrt(age_days))
    return Factor("recency", value, f"posted {age_days:.0f}d ago")


def _company(f: dict, w: Weights) -> Factor:
    if f.get("is_target_company") == 1.0:
        return Factor("company", w.company_target, "on their target-company list")
    tags = [n for n in FEATURE_NAMES if n.startswith("company_tag_")]
    if any(f.get(tag) == 1.0 for tag in tags):
        return Factor("company", w.company_notable, "notable employer")
    return Factor("company", w.company_other, "")


def _volume(f: dict, w: Weights) -> Factor:
    density = f.get("dup_density")
    if not _ok(density) or density <= w.dup_tolerance:
        return Factor("volume", 1.0, "")
    value = max(w.dup_floor, 1.0 - w.dup_penalty * (density - w.dup_tolerance))
    return Factor("volume", value, f"same role posted {int(density)}x in this list")


def _employment(f: dict, w: Weights) -> Factor:
    if f.get("internship_match") == 0.0:
        which = "internship for a non-student" if f.get("is_internship") == 1.0 \
            else "full-time role for a student"
        return Factor("employment", w.internship_mismatch, which)
    return Factor("employment", 1.0, "")


FACTORS = (_experience, _salary, _location, _recency, _company, _volume, _employment)


# ---------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------

def score_row(feature_row: Sequence[float], weights: Weights = DEFAULT_WEIGHTS
              ) -> tuple[float, list[Factor]]:
    """Score one (profile, job) pair from its feature row. Returns (score, factors)."""
    f = feature_dict(feature_row)

    ce = f.get("ce_score")
    base = _sigmoid(ce) if _ok(ce) else (f.get("pinecone_cosine") if _ok(f.get("pinecone_cosine")) else 0.5)

    # Hard gate. A job they cannot legally take is not a weak match, it is not a match.
    # Returned as an explicit 0 so the caller can drop it rather than rank it last.
    if f.get("visa_blocked") == 1.0:
        return 0.0, [Factor("eligibility", 0.0, "needs sponsorship this posting excludes")]

    factors = [factor(f, weights) for factor in FACTORS]
    score = base
    for factor in factors:
        score *= factor.value
    return max(0.0, min(1.0, score)), factors


def score_matrix(matrix: Sequence[Sequence[float]],
                 weights: Weights = DEFAULT_WEIGHTS) -> list[float]:
    return [score_row(row, weights)[0] for row in matrix]


def match_pct(score: float, weights: Weights = DEFAULT_WEIGHTS) -> int:
    """Displayed "% match".

    Absolute, not relative to the day's candidate set. sigmoid(ce_score) is trained by the
    pointwise Huber term to approximate grade/100, so this is already a claim about the
    job itself: "roughly this likely to be a genuine match."

    Deliberately NOT normalized within a list. Forcing the top result to 99% would mean a
    user whose best candidate is mediocre still sees a 99% match, the number would stop
    being comparable across days, and MIN_DISPLAY_MATCH_PCT would silently become a
    rank cutoff instead of a quality floor. backend/generate_recs.py:55 makes the same
    call for the same reason.
    """
    return int(round(max(0.0, min(score, weights.max_display_pct / 100.0)) * 100))


def explain(feature_row: Sequence[float], weights: Weights = DEFAULT_WEIGHTS) -> str:
    """Human-readable attribution for one ranking decision."""
    score, factors = score_row(feature_row, weights)
    f = feature_dict(feature_row)
    base = _sigmoid(f["ce_score"]) if _ok(f.get("ce_score")) else float("nan")
    lines = [f"relevance {base:.3f}"]
    for factor in factors:
        if abs(factor.value - 1.0) < 1e-9 and not factor.reason:
            continue
        arrow = "+" if factor.value > 1 else "-"
        lines.append(f"  {arrow} {factor.name:<11} x{factor.value:.2f}  {factor.reason}")
    lines.append(f"= {score:.3f}  ({match_pct(score, weights)}% match)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------
# Tuning — the reason these constants are not just guesses
# ---------------------------------------------------------------------------------------

# Candidate values per constant. All <= 1.0 for the factor weights — see the Weights
# docstring for why bonuses are not allowed.
TUNABLE = [
    ("exp_tolerance", [0.0, 1.0, 2.0, 3.0]),
    ("exp_penalty_under", [0.0, 0.05, 0.10, 0.15, 0.25]),
    ("exp_penalty_over", [0.0, 0.03, 0.05, 0.10]),
    ("exp_floor", [0.2, 0.35, 0.5]),
    ("salary_knee", [0.4, 0.6, 0.8]),
    ("salary_worst", [0.4, 0.55, 0.70, 0.85, 1.0]),
    ("salary_below_floor", [0.4, 0.65, 0.85, 1.0]),
    ("location_remote", [0.90, 0.98, 1.0]),
    ("location_same_state", [0.90, 0.97, 1.0]),
    ("location_same_country", [0.75, 0.90, 1.0]),
    ("location_relocating", [0.70, 0.85, 1.0]),
    ("location_foreign_onsite", [0.2, 0.45, 0.7, 1.0]),
    ("recency_decay", [0.0, 0.06, 0.12, 0.20]),
    ("company_notable", [0.90, 0.97, 1.0]),
    ("company_other", [0.75, 0.85, 0.93, 1.0]),
    ("dup_penalty", [0.0, 0.06, 0.12]),
    ("internship_mismatch", [0.2, 0.4, 0.7, 1.0]),
]


def tune(features_path, weights: Weights = DEFAULT_WEIGHTS, rounds: int = 3,
         k: int = 10, verbose: bool = True) -> Weights:
    """Fit the constants by coordinate descent on NDCG@k.

    Run on the VAL split, for the same reason the GBDT would have: ce_score on the
    cross-encoder's own training rows is overfit, so tuning there would teach these
    factors to matter less than they really do.

    Coordinate descent rather than a full grid: 15 constants at ~4 values each is 10^9
    combinations, while a few sweeps over one axis at a time converges in seconds and is
    plenty for factors this smooth.
    """
    import numpy as np
    import pandas as pd

    from metrics import ndcg_at_k

    frame = pd.read_parquet(features_path)
    groups = [
        (block[FEATURE_NAMES].to_numpy(), block["score"].to_numpy(dtype=float))
        for _, block in frame.groupby("group_id", sort=False) if len(block) >= 2
    ]
    if not groups:
        raise SystemExit("tune: no usable groups")

    def objective(w: Weights) -> float:
        return float(np.mean([
            ndcg_at_k(np.array(score_matrix(rows, w)), labels, k)
            for rows, labels in groups
        ]))

    best = objective(weights)
    if verbose:
        print(f"tune: {len(groups):,} groups, baseline ndcg@{k} = {best:.4f}")

    for round_index in range(rounds):
        improved = False
        for name, candidates in TUNABLE:
            current = getattr(weights, name)
            for candidate in candidates:
                if candidate == current:
                    continue
                trial = replace(weights, **{name: candidate})
                value = objective(trial)
                if value > best + 1e-6:
                    best, weights, improved = value, trial, True
                    if verbose:
                        print(f"  {name} {current} -> {candidate}  ndcg@{k}={value:.4f}")
                    current = candidate
        if not improved:
            break
        if verbose:
            print(f"  round {round_index + 1} done, ndcg@{k} = {best:.4f}")

    weights = replace(weights, tuned_on=str(features_path))
    if verbose:
        print(f"\ntune: final ndcg@{k} = {best:.4f}")
        print(f"  neural score alone = "
              f"{np.mean([ndcg_at_k(rows[:, FEATURE_NAMES.index('ce_score')], labels, k) for rows, labels in groups]):.4f}")
    return weights


def save_weights(weights: Weights, path) -> None:
    import json
    from dataclasses import asdict
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(asdict(weights), fh, indent=2)


def load_weights(path) -> Weights:
    import json
    from pathlib import Path

    if not Path(path).exists():
        return DEFAULT_WEIGHTS
    with open(path) as fh:
        blob = json.load(fh)
    known = {f: blob[f] for f in Weights.__dataclass_fields__ if f in blob}
    return Weights(**known)


if __name__ == "__main__":
    import argparse

    from config import ARTIFACT_DIR, SPLIT_DIR

    parser = argparse.ArgumentParser(description="Tune the heuristic scoring weights")
    parser.add_argument("--features", default=str(SPLIT_DIR / "features_val.parquet"))
    parser.add_argument("--out", default=str(ARTIFACT_DIR / "weights.json"))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()

    save_weights(tune(args.features, rounds=args.rounds, k=args.k), args.out)
    print(f"saved -> {args.out}")
