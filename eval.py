"""
The three evaluation gates (DESIGN.md 7).

The training labels come from an LLM, so evaluating on LLM labels measures agreement with
the teacher, not quality. Three independent gates, in increasing order of trustworthiness:

  gate1   LLM-labeled test split. Fast, run on every training run. Compares models; never
          decides whether the system is good. Reported separately for linkedin vs
          synthetic profiles — a large gap means the model learned to recognize LLM prose.

  gate1b  Deep eval set: every candidate graded for ~200 profiles. The only way to get a
          true Recall@250/NDCG@250, and the only honest place to measure Recall@2000 of
          the retriever itself — which is the ceiling on everything downstream.

  gate2   Human-anchored golden set. Teacher-vs-human agreement. If the teacher does not
          agree with humans, nothing downstream can be better than the teacher, and the
          project's ceiling is set here. Run this in Phase 1, before spending on 3.5M
          labels.

  gate3   Real behavior: do jobs the 15 real users actually applied to rank highly? 15
          users with 3 dominating is a directional smoke test, not a significance test. A
          large regression is disqualifying; a small improvement is not proof.

Usage:
    python eval.py gate1  --ranker artifacts/ranker
    python eval.py gate1b --ranker artifacts/ranker
    python eval.py gate2  --human golden_set.csv
    python eval.py gate3  --ranker artifacts/ranker --service-account ../admin/service.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (  # noqa: E402
    ARTIFACT_DIR, CANDIDATE_POOL, DEEP_EVAL_PARQUET, GOOD_MATCH_THRESHOLD, SPLIT_DIR,
    TOP_N,
)
from metrics import cohens_kappa, kendall_tau, mean_ndcg, mrr, ndcg_at_k, recall_at_k  # noqa: E402


def _band(score: float) -> int:
    from config import GRADE_BANDS
    for index, (low, high, _) in enumerate(GRADE_BANDS):
        if low <= score <= high:
            return index
    return len(GRADE_BANDS) - 1


# ---------------------------------------------------------------------------------------
# Gate 1 — LLM-labeled test split
# ---------------------------------------------------------------------------------------

def gate1(ranker_dir: str, split: str = "test", split_dir: Path = SPLIT_DIR,
          fusion: bool = False, limit: int | None = None) -> dict:
    from model import DEVICE, load_ranker, score_pairs

    labels = pd.read_parquet(split_dir / f"{split}.parquet")
    profile_text = pd.read_parquet(split_dir / "profile_text.parquet")
    job_text = pd.read_parquet(split_dir / "job_text.parquet")

    texts = dict(zip(profile_text["profile_id"], profile_text["profile_text"]))
    sources = dict(zip(profile_text["profile_id"], profile_text["source"]))
    families = dict(zip(profile_text["profile_id"], profile_text["job_family"]))
    jobs = dict(zip(job_text["job_id"], job_text["job_text"]))

    model, tokenizer, _ = load_ranker(local_dir=ranker_dir)

    per_group: dict[str, tuple[list[float], list[float]]] = {}
    baseline: dict[str, tuple[list[float], list[float]]] = {}
    meta: dict[str, dict] = {}

    group_ids = list(labels["group_id"].unique())
    if limit:
        group_ids = group_ids[:limit]

    for count, group_id in enumerate(group_ids, 1):
        block = labels[labels["group_id"] == group_id]
        profile_id = block.iloc[0]["profile_id"]
        rows = [r for r in block.to_dict("records") if r["job_id"] in jobs]
        if len(rows) < 2 or profile_id not in texts:
            continue
        scores, _ = score_pairs(model, tokenizer, texts[profile_id],
                                [jobs[r["job_id"]] for r in rows], device=DEVICE)
        grades = [float(r["score"]) for r in rows]
        per_group[group_id] = (scores, grades)
        # Retrieval cosine is the incumbent ranking signal — the honest baseline.
        pine = [float(r.get("pinecone_score") or 0.0) for r in rows]
        baseline[group_id] = (pine, grades)
        meta[group_id] = {"source": sources.get(profile_id),
                          "job_family": families.get(profile_id)}
        if count % 200 == 0:
            print(f"  {count:,}/{len(group_ids):,}", end="\r", flush=True)

    result = {
        "groups": len(per_group),
        "ndcg@10": mean_ndcg(per_group, 10),
        "ndcg@25": mean_ndcg(per_group, 25),
        "ndcg@full": mean_ndcg(per_group, None),
        "baseline_ndcg@10": mean_ndcg(baseline, 10),
        "baseline_ndcg@25": mean_ndcg(baseline, 25),
    }

    print("\n" + "=" * 68)
    print(f"GATE 1 — LLM-labeled {split} split")
    print("=" * 68)
    for key, value in result.items():
        print(f"  {key:<20} {value:.4f}" if isinstance(value, float) else
              f"  {key:<20} {value:,}")

    print("\n  by profile source:")
    for source in sorted({m["source"] for m in meta.values() if m["source"]}):
        subset = {g: v for g, v in per_group.items() if meta[g]["source"] == source}
        if subset:
            print(f"    {source:<12} n={len(subset):>6,}  "
                  f"ndcg@10={mean_ndcg(subset, 10):.4f}  "
                  f"ndcg@25={mean_ndcg(subset, 25):.4f}")
    gap = (mean_ndcg({g: v for g, v in per_group.items()
                      if meta[g]["source"] == "synthetic"}, 10)
           - mean_ndcg({g: v for g, v in per_group.items()
                        if meta[g]["source"] == "linkedin"}, 10))
    if abs(gap) > 0.05:
        print(f"\n  WARNING: synthetic - linkedin ndcg@10 gap is {gap:+.3f}. The model may "
              "be keying on LLM prose rather than on job fit.")

    print("\n  by job family (lowest 8):")
    by_family: dict[str, dict] = defaultdict(dict)
    for group_id, value in per_group.items():
        by_family[meta[group_id]["job_family"] or "unknown"][group_id] = value
    ranked = sorted(((f, mean_ndcg(v, 10), len(v)) for f, v in by_family.items()),
                    key=lambda x: x[1])
    for family, value, n in ranked[:8]:
        print(f"    {family:<24} n={n:>5,}  ndcg@10={value:.4f}")

    _ = fusion
    return result


# ---------------------------------------------------------------------------------------
# Gate 1b — deep eval set
# ---------------------------------------------------------------------------------------

def gate1b(ranker_dir: str, deep_path: Path = DEEP_EVAL_PARQUET,
           split_dir: Path = SPLIT_DIR) -> dict:
    """Full-list metrics, plus the retrieval-ceiling measurement.

    Recall@2000 answers the question DESIGN.md 1.2 and 10 both hang on: what share of
    genuinely good jobs the retriever surfaces at all. No reranker can recover a job that
    was never in the candidate list.
    """
    from model import DEVICE, load_ranker, score_pairs

    deep = pd.read_parquet(deep_path)
    profile_text = pd.read_parquet(split_dir / "profile_text.parquet")
    job_text = pd.read_parquet(split_dir / "job_text.parquet")
    texts = dict(zip(profile_text["profile_id"], profile_text["profile_text"]))
    jobs = dict(zip(job_text["job_id"], job_text["job_text"]))

    model, tokenizer, _ = load_ranker(local_dir=ranker_dir)

    ndcg_250, ndcg_25, recall_250, recall_pine, good_counts = [], [], [], [], []
    for profile_id, block in deep.groupby("profile_id", sort=False):
        if profile_id not in texts:
            continue
        rows = [r for r in block.to_dict("records") if r["job_id"] in jobs]
        if len(rows) < 50:
            continue
        grades = np.array([float(r["score"]) for r in rows])
        scores, _ = score_pairs(model, tokenizer, texts[profile_id],
                                [jobs[r["job_id"]] for r in rows], device=DEVICE)
        scores = np.array(scores)
        pine = np.array([float(r.get("pinecone_score") or 0.0) for r in rows])

        ndcg_250.append(ndcg_at_k(scores, grades, TOP_N))
        ndcg_25.append(ndcg_at_k(scores, grades, 25))
        recall_250.append(recall_at_k(scores, grades, TOP_N, GOOD_MATCH_THRESHOLD))
        recall_pine.append(recall_at_k(pine, grades, TOP_N, GOOD_MATCH_THRESHOLD))
        good_counts.append(int((grades >= GOOD_MATCH_THRESHOLD).sum()))

    result = {
        "profiles": len(ndcg_250),
        "ndcg@25": float(np.nanmean(ndcg_25)) if ndcg_25 else 0.0,
        f"ndcg@{TOP_N}": float(np.nanmean(ndcg_250)) if ndcg_250 else 0.0,
        f"recall@{TOP_N}_ranker": float(np.nanmean(recall_250)) if recall_250 else 0.0,
        f"recall@{TOP_N}_retrieval_only": float(np.nanmean(recall_pine)) if recall_pine else 0.0,
        "good_jobs_per_list": float(np.mean(good_counts)) if good_counts else 0.0,
    }

    print("\n" + "=" * 68)
    print("GATE 1b — deep eval set (every candidate graded)")
    print("=" * 68)
    for key, value in result.items():
        print(f"  {key:<28} {value:.4f}" if isinstance(value, float)
              else f"  {key:<28} {value:,}")
    print(f"\n  Interpretation: of the jobs graded >= {GOOD_MATCH_THRESHOLD} inside the "
          f"{CANDIDATE_POOL}-candidate pool,")
    print(f"  the ranker surfaces {result[f'recall@{TOP_N}_ranker']:.1%} in the top {TOP_N} "
          f"vs {result[f'recall@{TOP_N}_retrieval_only']:.1%} for retrieval order alone.")
    print("\n  NOTE: this measures recall WITHIN the candidate pool. Recall of the whole")
    print("  index (are the good jobs in the 2,000 at all?) needs a separate sweep — see")
    print("  DESIGN.md Phase 0.")
    return result


# ---------------------------------------------------------------------------------------
# Gate 2 — human-anchored golden set
# ---------------------------------------------------------------------------------------

def gate2(human_csv: Path, graded_path: Path | None = None) -> dict:
    """Teacher vs human agreement.

    `human_csv` columns: profile_id, job_id, score [, plus optional per-axis columns].
    Merge is on (profile_id, job_id) against the LLM-graded corpus.
    """
    from config import GRADED_PARQUET

    human = pd.read_csv(human_csv)
    teacher = pd.read_parquet(graded_path or GRADED_PARQUET)
    merged = human.merge(teacher, on=["profile_id", "job_id"], suffixes=("_human", "_llm"))
    if merged.empty:
        raise SystemExit("gate2: no overlapping (profile_id, job_id) rows")

    h = merged["score_human"].to_numpy(dtype=float)
    t = merged["score_llm"].to_numpy(dtype=float)

    result = {
        "pairs": int(len(merged)),
        "kendall_tau": kendall_tau(h, t),
        "pearson_r": float(np.corrcoef(h, t)[0, 1]),
        "mae": float(np.mean(np.abs(h - t))),
        "band_kappa": cohens_kappa([_band(v) for v in h], [_band(v) for v in t]),
        "band_agreement": float(np.mean([_band(a) == _band(b) for a, b in zip(h, t)])),
    }

    print("\n" + "=" * 68)
    print("GATE 2 — teacher vs human")
    print("=" * 68)
    for key, value in result.items():
        print(f"  {key:<20} {value:.4f}" if isinstance(value, float)
              else f"  {key:<20} {value:,}")

    print("\n  Where the teacher diverges (worst 10):")
    merged["delta"] = t - h
    for row in merged.reindex(merged["delta"].abs().sort_values(ascending=False).index
                              ).head(10).to_dict("records"):
        print(f"    human={row['score_human']:>3.0f} llm={row['score_llm']:>3.0f} "
              f"({row['delta']:+.0f})  {str(row.get('why') or '')[:60]}")

    # The known LLM-judge failure mode: rewarding verbose postings that repeat the
    # candidate's keywords rather than genuine fit.
    over = merged[merged["delta"] > 15]
    if len(over) > len(merged) * 0.15:
        print(f"\n  WARNING: the teacher over-grades {len(over) / len(merged):.0%} of pairs "
              "by >15 points. Check for length/keyword bias before scaling.")

    if result["kendall_tau"] < 0.6:
        print("\n  GATE FAILED: Kendall tau < 0.6. Nothing downstream can beat the "
              "teacher — fix the rubric or move to a stronger grader BEFORE labeling at "
              "scale (DESIGN.md 8, Phase 1).")
    return result


# ---------------------------------------------------------------------------------------
# Gate 3 — real behavior
# ---------------------------------------------------------------------------------------

def gate3(ranker_dir: str, service_account: str | None = None,
          min_applied: int = 5, max_users: int | None = None) -> dict:
    """Do jobs real users applied to rank highly among their candidates?

    Candidate set = today's retrieval for that user UNION the jobs they applied to, so the
    applied jobs are guaranteed scoreable even when they have aged out of the index.
    """
    sys.path.append(str(Path(__file__).resolve().parents[1] / "backend"))
    import dbClient as dbc

    from data.candidates import install_embedding_cache, replay_one
    from format import profile_from_firestore, render_job_text, render_profile_text
    from model import DEVICE, load_ranker, score_pairs

    install_embedding_cache(dbc)
    db_client = dbc.FirebaseDatabaseClient()
    model, tokenizer, _ = load_ranker(local_dir=ranker_dir)

    users = db_client.db.collection("users").stream()
    rows: list[dict] = []
    evaluated = 0

    for user_doc in users:
        if max_users and evaluated >= max_users:
            break
        uid = user_doc.id
        applied_ids = [d.id for d in db_client.db.collection("users").document(uid)
                       .collection("applied").stream()]
        if len(applied_ids) < min_applied:
            continue

        user = user_doc.to_dict() or {}
        try:
            sections = db_client.get_complete_user_profile(uid)
        except Exception:
            sections = {}
        profile = profile_from_firestore(user, sections, profile_id=uid)
        if not profile["objective"]["career_interests"]:
            continue

        candidates = replay_one(db_client, profile, 0)
        candidate_ids = [c["job_id"] for c in candidates]
        pine = {c["job_id"]: c["pinecone_score"] for c in candidates}
        all_ids = list(dict.fromkeys(candidate_ids + applied_ids))
        if len(all_ids) < 50:
            continue

        documents = {j["job_id"]: j for j in db_client.get_jobs_by_ids(all_ids)}
        scoreable = [job_id for job_id in all_ids if job_id in documents]
        if not scoreable:
            continue

        profile_text = render_profile_text(profile)
        job_texts = [render_job_text(documents[job_id]) for job_id in scoreable]
        scores, _ = score_pairs(model, tokenizer, profile_text, job_texts, device=DEVICE)

        applied_mask = np.array([job_id in set(applied_ids) for job_id in scoreable])
        if not applied_mask.any():
            continue

        scores = np.array(scores)
        pine_scores = np.array([pine.get(job_id, 0.0) for job_id in scoreable])
        order = np.argsort(-scores)
        ranks = np.empty(len(scores), dtype=int)
        ranks[order] = np.arange(1, len(scores) + 1)

        rows.append({
            "uid": uid,
            "n_candidates": len(scoreable),
            "n_applied": int(applied_mask.sum()),
            "mrr_ranker": mrr(scores, applied_mask),
            "mrr_retrieval": mrr(pine_scores, applied_mask),
            "applied_in_top25": float(np.mean(ranks[applied_mask] <= 25)),
            "applied_in_top250": float(np.mean(ranks[applied_mask] <= TOP_N)),
            "median_applied_rank": float(np.median(ranks[applied_mask])),
        })
        evaluated += 1
        print(f"  {uid}: {applied_mask.sum()} applied among {len(scoreable)} candidates",
              flush=True)

    if not rows:
        raise SystemExit("gate3: no users with enough applications and candidates")

    frame = pd.DataFrame(rows)
    result = {
        "users": len(frame),
        "total_applied": int(frame["n_applied"].sum()),
        "mrr_ranker": float(frame["mrr_ranker"].mean()),
        "mrr_retrieval_baseline": float(frame["mrr_retrieval"].mean()),
        "applied_in_top25": float(frame["applied_in_top25"].mean()),
        "applied_in_top250": float(frame["applied_in_top250"].mean()),
    }

    print("\n" + "=" * 68)
    print("GATE 3 — real user behavior")
    print("=" * 68)
    for key, value in result.items():
        print(f"  {key:<28} {value:.4f}" if isinstance(value, float)
              else f"  {key:<28} {value:,}")
    print("\n  per user:")
    print(frame.to_string(index=False))
    print("\n  CAVEAT: a handful of users, application counts dominated by a few of them.")
    print("  This is a directional smoke test, not a significance test. A large")
    print("  regression here is disqualifying; a small improvement is not proof.")
    return result


def compare_final_stage(features_path: Path, weights_path: Path | None = None,
                        k: int = 10) -> dict:
    """Heuristics vs GBDT vs cross-encoder alone, on the same feature rows.

    The whole justification for dropping the GBDT is that it does not earn its
    complexity. That is a measurement, not an opinion — run it before choosing.
    """
    from config import WEIGHTS_PATH
    from features import FEATURE_NAMES
    from heuristics import DEFAULT_WEIGHTS, load_weights, score_matrix

    frame = pd.read_parquet(features_path)
    groups = [(block[FEATURE_NAMES].to_numpy(), block["score"].to_numpy(dtype=float))
              for _, block in frame.groupby("group_id", sort=False) if len(block) >= 2]
    ce_index = FEATURE_NAMES.index("ce_score")

    tuned = load_weights(weights_path or WEIGHTS_PATH)
    result = {
        "groups": len(groups),
        "cross_encoder_only": float(np.mean(
            [ndcg_at_k(rows[:, ce_index], labels, k) for rows, labels in groups])),
        "heuristic_default": float(np.mean(
            [ndcg_at_k(np.array(score_matrix(rows, DEFAULT_WEIGHTS)), labels, k)
             for rows, labels in groups])),
        "heuristic_tuned": float(np.mean(
            [ndcg_at_k(np.array(score_matrix(rows, tuned)), labels, k)
             for rows, labels in groups])),
    }

    try:
        import lightgbm as lgb

        from config import FUSION_MODEL_PATH
        booster = lgb.Booster(model_file=str(FUSION_MODEL_PATH))
        scores = booster.predict(frame[FEATURE_NAMES],
                                 num_iteration=booster.best_iteration or None)
        frame = frame.assign(_gbdt=scores)
        result["gbdt"] = float(np.mean([
            ndcg_at_k(block["_gbdt"].to_numpy(), block["score"].to_numpy(dtype=float), k)
            for _, block in frame.groupby("group_id", sort=False) if len(block) >= 2]))
    except Exception as exc:
        result["gbdt"] = float("nan")
        print(f"  (no GBDT to compare: {exc})")

    print("\n" + "=" * 68)
    print(f"FINAL STAGE COMPARISON — NDCG@{k} on {features_path.name}")
    print("=" * 68)
    for key, value in sorted(result.items(), key=lambda kv: -(kv[1] if isinstance(kv[1], float) else 0)):
        if key == "groups":
            continue
        print(f"  {key:<22} {value:.4f}")
    print(f"\n  groups: {result['groups']:,}")

    gbdt = result.get("gbdt", float("nan"))
    best_heuristic = max(result["heuristic_default"], result["heuristic_tuned"])
    if gbdt == gbdt and gbdt > best_heuristic + 0.005:
        print(f"\n  The GBDT wins by {gbdt - best_heuristic:+.4f}. Set "
              "JOB_RANKER_FINAL_STAGE=gbdt and keep the artifact.")
    else:
        print("\n  The heuristic matches or beats the GBDT. Ship the heuristic — it is "
              "readable, explainable, and has no artifact to version or retrain.")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Job ranker evaluation gates")
    sub = parser.add_subparsers(dest="gate", required=True)

    pc = sub.add_parser("compare", help="heuristics vs GBDT vs cross-encoder alone")
    pc.add_argument("--features", default=str(SPLIT_DIR / "features_test.parquet"))
    pc.add_argument("--weights", default=None)
    pc.add_argument("--k", type=int, default=10)

    p1 = sub.add_parser("gate1")
    p1.add_argument("--ranker", default=str(ARTIFACT_DIR / "ranker"))
    p1.add_argument("--split", default="test")
    p1.add_argument("--limit", type=int, default=None)

    p1b = sub.add_parser("gate1b")
    p1b.add_argument("--ranker", default=str(ARTIFACT_DIR / "ranker"))
    p1b.add_argument("--deep", default=str(DEEP_EVAL_PARQUET))

    p2 = sub.add_parser("gate2")
    p2.add_argument("--human", required=True, help="CSV: profile_id,job_id,score")
    p2.add_argument("--graded", default=None)

    p3 = sub.add_parser("gate3")
    p3.add_argument("--ranker", default=str(ARTIFACT_DIR / "ranker"))
    p3.add_argument("--service-account", default=None)
    p3.add_argument("--min-applied", type=int, default=5)
    p3.add_argument("--max-users", type=int, default=None)

    args = parser.parse_args()
    if args.gate == "compare":
        compare_final_stage(Path(args.features),
                            Path(args.weights) if args.weights else None, args.k)
    elif args.gate == "gate1":
        gate1(args.ranker, args.split, limit=args.limit)
    elif args.gate == "gate1b":
        gate1b(args.ranker, Path(args.deep))
    elif args.gate == "gate2":
        gate2(Path(args.human), Path(args.graded) if args.graded else None)
    else:
        gate3(args.ranker, args.service_account, args.min_applied, args.max_users)


if __name__ == "__main__":
    main()
