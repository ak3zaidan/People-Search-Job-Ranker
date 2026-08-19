"""
Fusion layer + calibration (DESIGN.md 5.2, 5.3).

LightGBM lambdarank over the cross-encoder score plus ~40 structured features, then an
isotonic map from fused score to a displayable probability.

Two split rules that are easy to get wrong and expensive to discover late:

  * The GBDT trains on the VAL split, not train. `ce_score` is one of its inputs, and a
    cross-encoder's scores on its own training rows are overfit — they look far more
    reliable there than they will at serving time. A GBDT fitted on those rows learns to
    over-trust the neural score and under-weight salary and location, and the failure is
    invisible until production.

  * Calibration fits on the DEEP EVAL set, not on the graded training corpus. A
    calibration map is a claim about frequencies, so it is only valid on a sample that
    reflects the true candidate distribution — and the stratified sample deliberately
    over-samples the head by ~20x. Calibrating on it would stamp an "80% match" badge on
    jobs that are genuinely good perhaps 40% of the time.

Labels are binned to the six rubric bands (0-5) here: lambdarank indexes labels into a
`label_gain` array whose default exponential gain is sized for a handful of levels, and a
tree over ~40 features cannot exploit sub-band resolution anyway.

Usage:
    python fusion.py extract --split val   --ranker artifacts/ranker
    python fusion.py train
    python fusion.py calibrate --ranker artifacts/ranker
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (  # noqa: E402
    ARTIFACT_DIR, CALIBRATION_PATH, DEEP_EVAL_PARQUET, FORMAT_VERSION,
    FUSION_MODEL_PATH, GOOD_MATCH_THRESHOLD, GRADE_BANDS, SPLIT_DIR, SUBSCORE_AXES,
)
from features import CATEGORICAL_FEATURES, FEATURE_NAMES, build_feature_matrix  # noqa: E402


# ---------------------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------------------

def extract_features(split: str, ranker_dir: str | Path, split_dir: Path = SPLIT_DIR,
                     out: Path | None = None, batch_size: int = 64,
                     labels_path: Path | None = None) -> Path:
    """Score a split with the trained cross-encoder and materialize the feature matrix."""
    import torch

    from model import DEVICE, load_ranker, score_pairs

    labels = pd.read_parquet(labels_path or split_dir / f"{split}.parquet")
    profile_text = pd.read_parquet(split_dir / "profile_text.parquet")
    job_text = pd.read_parquet(split_dir / "job_text.parquet")
    job_meta = pd.read_parquet(split_dir / "job_meta.parquet")

    profiles = {row["profile_id"]: json.loads(row["profile_json"])
                for row in profile_text.to_dict("records")}
    texts = dict(zip(profile_text["profile_id"], profile_text["profile_text"]))
    job_texts = dict(zip(job_text["job_id"], job_text["job_text"]))
    jobs = job_meta.set_index("job_id", drop=False).to_dict("index")

    model, tokenizer, meta = load_ranker(local_dir=ranker_dir)
    _assert_fingerprint(meta)
    print(f"extract[{split}]: {labels['group_id'].nunique():,} groups")

    rows: list[dict] = []
    for count, (group_id, block) in enumerate(labels.groupby("group_id", sort=False), 1):
        profile_id = block.iloc[0]["profile_id"]
        profile = profiles.get(profile_id)
        if profile is None:
            continue

        records = [r for r in block.to_dict("records")
                   if r["job_id"] in job_texts and r["job_id"] in jobs]
        if len(records) < 2:
            continue

        job_rows = []
        for record in records:
            job = dict(jobs[record["job_id"]])
            job["retrieval_rank"] = record.get("retrieval_rank")
            job["pinecone_score"] = record.get("pinecone_score")
            job_rows.append(job)

        scores, aux = score_pairs(
            model, tokenizer, texts[profile_id],
            [job_texts[r["job_id"]] for r in records],
            batch_size=batch_size, device=DEVICE)

        matrix = build_feature_matrix(profile, job_rows, ce_scores=scores, ce_aux=aux)
        for record, feature_row in zip(records, matrix):
            rows.append({
                "group_id": group_id, "profile_id": profile_id,
                "job_id": record["job_id"], "score": record["score"],
                "band": record.get("band"), "label": record.get("band"),
                **dict(zip(FEATURE_NAMES, feature_row)),
            })

        if count % 200 == 0:
            print(f"  {count:,} groups, {len(rows):,} rows", end="\r", flush=True)

    frame = pd.DataFrame(rows)
    out = out or (SPLIT_DIR / f"features_{split}.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False, compression="zstd")
    print(f"\nextract[{split}]: {len(frame):,} rows -> {out}")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _assert_fingerprint(meta: dict) -> None:
    trained = meta.get("format_version")
    if trained and trained != FORMAT_VERSION:
        raise SystemExit(
            f"format skew: model was trained on format {trained}, code is "
            f"{FORMAT_VERSION}. Retrain or check out the matching revision — the "
            "representation changed and the scores are not comparable."
        )


# ---------------------------------------------------------------------------------------
# LightGBM lambdarank
# ---------------------------------------------------------------------------------------

def _group_sizes(frame: pd.DataFrame) -> np.ndarray:
    return frame.groupby("group_id", sort=False).size().to_numpy()


def train_fusion(features_path: Path, eval_path: Path | None = None,
                 out: Path = FUSION_MODEL_PATH, num_round: int = 600,
                 early_stopping: int = 50) -> Path:
    import lightgbm as lgb

    frame = pd.read_parquet(features_path).sort_values("group_id", kind="stable")
    frame = frame[frame["label"].notna()]
    x = frame[FEATURE_NAMES]
    y = frame["label"].astype(int)

    categorical = [c for c in CATEGORICAL_FEATURES if c in FEATURE_NAMES]
    train_set = lgb.Dataset(x, label=y, group=_group_sizes(frame),
                            categorical_feature=categorical, free_raw_data=False)

    valid_sets, valid_names = [train_set], ["train"]
    if eval_path and Path(eval_path).exists():
        eval_frame = pd.read_parquet(eval_path).sort_values("group_id", kind="stable")
        eval_frame = eval_frame[eval_frame["label"].notna()]
        valid_sets.append(lgb.Dataset(
            eval_frame[FEATURE_NAMES], label=eval_frame["label"].astype(int),
            group=_group_sizes(eval_frame), categorical_feature=categorical,
            reference=train_set, free_raw_data=False))
        valid_names.append("eval")

    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [10, 25],
        # Band labels are 0-5, so the default exponential gain (2^i - 1) is well within
        # range. Raw 0-100 labels would need an explicit 101-entry linear gain.
        "label_gain": [2 ** i - 1 for i in range(len(GRADE_BANDS))],
        "lambdarank_truncation_level": 30,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 50,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "verbosity": -1,
        "seed": 42,
    }

    callbacks = [lgb.log_evaluation(period=50)]
    if len(valid_sets) > 1:
        callbacks.append(lgb.early_stopping(early_stopping, first_metric_only=True))

    booster = lgb.train(params, train_set, num_boost_round=num_round,
                        valid_sets=valid_sets, valid_names=valid_names,
                        callbacks=callbacks)

    out.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(out))
    with open(out.with_suffix(".meta.json"), "w") as fh:
        json.dump({"feature_names": FEATURE_NAMES, "format_version": FORMAT_VERSION,
                   "best_iteration": booster.best_iteration}, fh, indent=2)

    print(f"\nfusion: saved -> {out}")
    _report_importance(booster)
    return out


def _report_importance(booster) -> None:
    gains = booster.feature_importance("gain")
    order = np.argsort(-gains)
    total = gains.sum() or 1.0
    print("\n  top features by gain:")
    for index in order[:20]:
        print(f"    {FEATURE_NAMES[index]:<32} {gains[index] / total:6.2%}")

    # If skill_overlap dominates, the teacher was probably rewarding keyword repetition
    # rather than fit — the known LLM-judge length/keyword bias (DESIGN.md 7, Gate 2).
    share = dict(zip(FEATURE_NAMES, gains / total))
    if share.get("skill_overlap", 0) > 0.25:
        print("\n  WARNING: skill_overlap dominates the model. Cross-check the golden set "
              "for keyword-repetition bias in the teacher's grades.")
    if share.get("ce_score", 0) > 0.80:
        print("\n  WARNING: ce_score dominates — the structured features are contributing "
              "almost nothing. Confirm the GBDT was fitted on `val`, not on the "
              "cross-encoder's own training rows.")


# ---------------------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------------------

def fit_calibration(features_path: Path, booster_path: Path = FUSION_MODEL_PATH,
                    out: Path = CALIBRATION_PATH,
                    threshold: int = GOOD_MATCH_THRESHOLD) -> Path:
    """Isotonic map: fused score -> P(teacher grade >= threshold).

    MUST be fitted on the deep eval set (every candidate graded for a few profiles), which
    is the true candidate distribution. See the module docstring.
    """
    import lightgbm as lgb
    from sklearn.isotonic import IsotonicRegression

    frame = pd.read_parquet(features_path)
    booster = lgb.Booster(model_file=str(booster_path))
    raw = booster.predict(frame[FEATURE_NAMES],
                          num_iteration=booster.best_iteration or None)
    good = (frame["score"] >= threshold).astype(int).to_numpy()

    if good.sum() == 0 or good.sum() == len(good):
        raise SystemExit(
            f"calibrate: all rows are on one side of the {threshold} threshold — "
            "the calibration set is not representative.")

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(raw, good)

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        json.dump({
            "x": [float(v) for v in iso.X_thresholds_],
            "y": [float(v) for v in iso.y_thresholds_],
            "threshold": threshold,
            "format_version": FORMAT_VERSION,
            "n": int(len(frame)),
            "base_rate": float(good.mean()),
        }, fh)

    predicted = iso.predict(raw)
    print(f"calibrate: {len(frame):,} rows, base rate {good.mean():.1%}")
    print(f"  Brier score: {float(np.mean((predicted - good) ** 2)):.4f}")
    print("  reliability (predicted -> observed):")
    bins = np.clip((predicted * 10).astype(int), 0, 9)
    for b in range(10):
        rows = bins == b
        if rows.sum() >= 10:
            print(f"    {b * 10:>3}-{b * 10 + 9:<3}%  n={rows.sum():>6,}  "
                  f"observed {good[rows].mean():.1%}")
    print(f"  -> {out}")
    return out


# ---------------------------------------------------------------------------------------
# Serving-side wrapper
# ---------------------------------------------------------------------------------------

class FusionRanker:
    """Loads the booster + calibration and turns feature rows into scores and badges."""

    def __init__(self, booster_path: Path = FUSION_MODEL_PATH,
                 calibration_path: Path = CALIBRATION_PATH):
        import lightgbm as lgb

        self.booster = lgb.Booster(model_file=str(booster_path))
        self.best_iteration = self.booster.best_iteration or None
        self.iso_x = self.iso_y = None
        if Path(calibration_path).exists():
            with open(calibration_path) as fh:
                blob = json.load(fh)
            self.iso_x = np.asarray(blob["x"], dtype=float)
            self.iso_y = np.asarray(blob["y"], dtype=float)
            self.threshold = blob.get("threshold", GOOD_MATCH_THRESHOLD)

    def score(self, matrix: list[list[float]]) -> np.ndarray:
        if not matrix:
            return np.empty(0)
        frame = pd.DataFrame(matrix, columns=FEATURE_NAMES)
        return self.booster.predict(frame, num_iteration=self.best_iteration)

    def match_pct(self, fused: np.ndarray) -> np.ndarray:
        """Calibrated P(good match), as a 0-100 integer for display.

        Falls back to a rank-free logistic squash when no calibration artifact is present,
        which keeps the serving path alive but should be treated as uncalibrated — never
        ship the badge without the artifact.
        """
        if self.iso_x is None:
            return np.clip(100.0 / (1.0 + np.exp(-fused)), 0, 99).round()
        probability = np.interp(fused, self.iso_x, self.iso_y, left=self.iso_y[0],
                                right=self.iso_y[-1])
        # Never display a literal 100%: it reads as a guarantee we cannot make.
        return np.clip(probability * 100.0, 0, 99).round()


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Fusion layer + calibration")
    sub = parser.add_subparsers(dest="command", required=True)

    p_extract = sub.add_parser("extract")
    p_extract.add_argument("--split", default="val")
    p_extract.add_argument("--ranker", default=str(ARTIFACT_DIR / "ranker"))
    p_extract.add_argument("--labels", default=None,
                           help="Override the labels parquet (used for the deep eval set).")
    p_extract.add_argument("--out", default=None)

    p_train = sub.add_parser("train")
    p_train.add_argument("--features", default=str(SPLIT_DIR / "features_val.parquet"))
    p_train.add_argument("--eval-features", default=str(SPLIT_DIR / "features_test.parquet"))
    p_train.add_argument("--out", default=str(FUSION_MODEL_PATH))
    p_train.add_argument("--rounds", type=int, default=600)

    p_cal = sub.add_parser("calibrate")
    p_cal.add_argument("--features", default=str(SPLIT_DIR / "features_deep.parquet"))
    p_cal.add_argument("--booster", default=str(FUSION_MODEL_PATH))
    p_cal.add_argument("--out", default=str(CALIBRATION_PATH))

    args = parser.parse_args()

    if args.command == "extract":
        extract_features(args.split, args.ranker,
                         out=Path(args.out) if args.out else None,
                         labels_path=Path(args.labels) if args.labels else None)
    elif args.command == "train":
        train_fusion(Path(args.features), Path(args.eval_features), Path(args.out),
                     args.rounds)
    else:
        if not Path(args.features).exists():
            raise SystemExit(
                f"{args.features} not found. Build the deep eval set first:\n"
                f"  python -m data.grade --deep --profiles-n 200\n"
                f"  python fusion.py extract --split deep "
                f"--labels {DEEP_EVAL_PARQUET}")
        fit_calibration(Path(args.features), Path(args.booster), Path(args.out))


if __name__ == "__main__":
    main()
