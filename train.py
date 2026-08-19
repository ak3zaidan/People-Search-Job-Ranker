"""
Cross-encoder training loop (DESIGN.md 5.1).

Importable from train_cross_encoder.ipynb (Runpod) and runnable as a script.

The structural point: a batch is G WHOLE GROUPS of L items, not G*L random rows, because
the listwise softmax is computed within a list. Shuffling happens at the group level;
shuffling rows would destroy the loss. Everything else follows from that.

nn.DataParallel-safe: forward() returns per-sequence logits and the grouped loss is
computed on the gathered output, so replicas never need to see whole groups.

Usage:
    python train.py --epochs 3 --out artifacts/ranker
    python train.py --pointwise-label decile      # if data/variance.py said 5 < sigma <= 10
    python train.py --pointwise-label band        # if sigma > 10
    python train.py --loss-ablation pointwise_only
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (  # noqa: E402
    ARTIFACT_DIR, BASE_MODEL, EPOCHS, EVAL_EVERY_STEPS, FORMAT_VERSION,
    GRAD_ACCUM_GROUPS, GRADE_BANDS, GROUPS_PER_BATCH, JOB_MAX_TOKENS, LEARNING_RATE,
    LOSS_WEIGHTS, MAX_LENGTH, PROFILE_MAX_TOKENS, SEED, SPLIT_DIR, SUBSCORE_AXES,
    WARMUP_RATIO, WEIGHT_DECAY,
)
from losses import ranker_loss  # noqa: E402
from metrics import mean_ndcg  # noqa: E402
from model import DEVICE, JobRankerModel, encode_pairs, get_tokenizer, save_ranker  # noqa: E402


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------

POINTWISE_LABELS = ("raw", "decile", "band")


class GroupDataset(Dataset):
    """One item = one whole graded list."""

    def __init__(self, split: str, split_dir: Path = SPLIT_DIR,
                 pointwise_label: str = "raw", max_groups: int | None = None):
        labels = pd.read_parquet(split_dir / f"{split}.parquet")
        profile_text = pd.read_parquet(split_dir / "profile_text.parquet",
                                       columns=["profile_id", "profile_text"])
        job_text = pd.read_parquet(split_dir / "job_text.parquet")

        self.profiles = dict(zip(profile_text["profile_id"], profile_text["profile_text"]))
        self.jobs = dict(zip(job_text["job_id"], job_text["job_text"]))
        self.pointwise_label = pointwise_label

        self.groups: list[dict] = []
        for group_id, block in labels.groupby("group_id", sort=False):
            profile_id = block.iloc[0]["profile_id"]
            profile = self.profiles.get(profile_id)
            if not profile:
                continue
            rows = [r for r in block.to_dict("records") if r["job_id"] in self.jobs]
            if len(rows) < 2:
                continue
            self.groups.append({"group_id": group_id, "profile_id": profile_id,
                                "profile_text": profile, "rows": rows})
            if max_groups and len(self.groups) >= max_groups:
                break

        sizes = [len(g["rows"]) for g in self.groups]
        self.max_list = max(sizes) if sizes else 0
        print(f"{split}: {len(self.groups):,} groups, "
              f"{sum(sizes):,} pairs, list size {min(sizes)}-{self.max_list}")

    def __len__(self) -> int:
        return len(self.groups)

    def _pointwise(self, row: dict) -> float:
        if self.pointwise_label == "decile":
            return float(row.get("decile", round(row["score"] / 10.0))) / 10.0
        if self.pointwise_label == "band":
            return float(row["band"]) / float(len(GRADE_BANDS) - 1)
        return float(row["score"]) / 100.0

    def __getitem__(self, index: int) -> dict:
        group = self.groups[index]
        rows = group["rows"]
        return {
            "group_id": group["group_id"],
            "profile_text": group["profile_text"],
            "job_texts": [self.jobs[r["job_id"]] for r in rows],
            "grades": [float(r["score"]) for r in rows],
            "pointwise": [self._pointwise(r) for r in rows],
            "sub_scores": [
                [float(r[axis]) if r.get(axis) is not None and r.get(axis) == r.get(axis)
                 else float("nan") for axis in SUBSCORE_AXES]
                for r in rows
            ],
        }


def collate(batch: list[dict], max_list: int) -> dict:
    """Pad ragged groups to a rectangle and carry a mask.

    Padding rather than dropping short groups keeps the out-of-funnel and carry buckets in
    the corpus; the mask makes the padding invisible to every loss term.
    """
    g = len(batch)
    n_aux = len(SUBSCORE_AXES)

    profile_texts: list[str] = []
    job_texts: list[str] = []
    mask = torch.zeros(g, max_list, dtype=torch.bool)
    grades = torch.zeros(g, max_list, dtype=torch.float)
    pointwise = torch.zeros(g, max_list, dtype=torch.float)
    subs = torch.full((g, max_list, n_aux), float("nan"), dtype=torch.float)

    for i, item in enumerate(batch):
        n = min(len(item["job_texts"]), max_list)
        for j in range(n):
            profile_texts.append(item["profile_text"])
            job_texts.append(item["job_texts"][j])
            mask[i, j] = True
            grades[i, j] = item["grades"][j]
            pointwise[i, j] = item["pointwise"][j]
            subs[i, j] = torch.tensor(item["sub_scores"][j], dtype=torch.float)
        # Pad slots get a real (but masked) sequence so the tokenizer batch stays
        # rectangular and index arithmetic below is trivial.
        for _ in range(max_list - n):
            profile_texts.append(item["profile_text"])
            job_texts.append("")

    return {"profile_texts": profile_texts, "job_texts": job_texts, "mask": mask,
            "grades": grades, "pointwise": pointwise, "sub_scores": subs,
            "group_ids": [item["group_id"] for item in batch]}


# ---------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, tokenizer, loader, max_list: int, device, *,
             max_batches: int | None = None) -> dict:
    model.eval()
    groups: dict[str, tuple[list[float], list[float]]] = {}
    for index, batch in enumerate(loader):
        if max_batches and index >= max_batches:
            break
        encoded = encode_pairs(tokenizer, batch["profile_texts"], batch["job_texts"],
                               device=device)
        with torch.autocast(device_type=device.type,
                            dtype=torch.bfloat16, enabled=device.type == "cuda"):
            main, _ = model(**encoded)
        main = main.float().reshape(len(batch["group_ids"]), max_list).cpu().numpy()
        mask = batch["mask"].numpy()
        grades = batch["grades"].numpy()
        for i, group_id in enumerate(batch["group_ids"]):
            keep = mask[i]
            groups[group_id] = (main[i][keep].tolist(), grades[i][keep].tolist())

    model.train()
    return {
        "ndcg@10": mean_ndcg(groups, 10),
        "ndcg@25": mean_ndcg(groups, 25),
        "ndcg@full": mean_ndcg(groups, None),
        "groups": len(groups),
    }


# ---------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------

ABLATIONS = {
    "full": LOSS_WEIGHTS,
    "pointwise_only": {"listwise": 0.0, "pointwise": 1.0, "aux": 0.0},
    "listwise_only": {"listwise": 1.0, "pointwise": 0.0, "aux": 0.0},
    "no_aux": {"listwise": 0.65, "pointwise": 0.35, "aux": 0.0},
}


def train(args: argparse.Namespace) -> Path:
    set_seed(args.seed)
    device = DEVICE
    print(f"device={device} cuda_devices={torch.cuda.device_count()}")

    train_ds = GroupDataset("train", Path(args.split_dir), args.pointwise_label,
                            args.max_groups)
    val_ds = GroupDataset("val", Path(args.split_dir), args.pointwise_label,
                          args.max_val_groups)
    max_list = max(train_ds.max_list, val_ds.max_list)

    train_loader = DataLoader(
        train_ds, batch_size=args.groups_per_batch, shuffle=True, num_workers=args.workers,
        collate_fn=lambda b: collate(b, max_list), drop_last=True, pin_memory=True)
    val_loader = DataLoader(
        val_ds, batch_size=args.groups_per_batch, shuffle=False, num_workers=args.workers,
        collate_fn=lambda b: collate(b, max_list))

    tokenizer = get_tokenizer(args.base_model)
    model = JobRankerModel(args.base_model, dropout=args.dropout)
    model.to(device)
    if torch.cuda.device_count() > 1:
        print(f"DataParallel across {torch.cuda.device_count()} GPUs")
        model = torch.nn.DataParallel(model)

    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay if any(k in name for k in ("bias", "LayerNorm.weight", "norm.weight"))
         else decay).append(param)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)

    steps_per_epoch = max(1, len(train_loader) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup = int(total_steps * WARMUP_RATIO)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return step / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    weights = ABLATIONS[args.loss_ablation]
    print(f"loss weights: {weights} | pointwise label: {args.pointwise_label}")
    print(f"{total_steps:,} optimizer steps ({steps_per_epoch:,}/epoch), warmup {warmup}")

    run = _init_wandb(args, weights)
    out_dir = Path(args.out)
    best = -1.0
    step = 0
    started = time.monotonic()

    for epoch in range(args.epochs):
        running = defaultdict(float)
        for index, batch in enumerate(train_loader):
            encoded = encode_pairs(tokenizer, batch["profile_texts"], batch["job_texts"],
                                   max_length=args.max_length, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                main, aux = model(**encoded)

            g = len(batch["group_ids"])
            main = main.float().reshape(g, max_list)
            aux = aux.float().reshape(g, max_list, len(SUBSCORE_AXES))

            loss, parts = ranker_loss(
                main, aux,
                batch["grades"].to(device), batch["sub_scores"].to(device),
                batch["mask"].to(device),
                pointwise_targets=batch["pointwise"].to(device),
                weights=weights,
            )
            (loss / args.grad_accum).backward()
            for key, value in parts.items():
                running[key] += value

            if (index + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if step % args.log_every == 0:
                    n = args.log_every * args.grad_accum
                    line = " ".join(f"{k}={running[k] / n:.4f}" for k in sorted(running))
                    rate = step / max(1e-9, time.monotonic() - started)
                    print(f"  epoch {epoch} step {step}/{total_steps} {line} "
                          f"lr={scheduler.get_last_lr()[0]:.2e} ({rate:.2f} steps/s)")
                    if run:
                        run.log({f"train/{k}": v / n for k, v in running.items()}
                                | {"lr": scheduler.get_last_lr()[0], "step": step})
                    running.clear()

                if step % args.eval_every == 0:
                    metrics = evaluate(model, tokenizer, val_loader, max_list, device,
                                       max_batches=args.eval_batches)
                    print(f"  [eval] step {step} " +
                          " ".join(f"{k}={v:.4f}" for k, v in metrics.items()
                                   if k != "groups"))
                    if run:
                        run.log({f"val/{k}": v for k, v in metrics.items()} | {"step": step})
                    if metrics["ndcg@10"] > best:
                        best = metrics["ndcg@10"]
                        _save(model, tokenizer, out_dir, args, weights, best, step)
                        print(f"  [eval] new best ndcg@10={best:.4f} -> {out_dir}")

        metrics = evaluate(model, tokenizer, val_loader, max_list, device)
        print(f"epoch {epoch} complete: " +
              " ".join(f"{k}={v:.4f}" for k, v in metrics.items() if k != "groups"))
        if metrics["ndcg@10"] > best:
            best = metrics["ndcg@10"]
            _save(model, tokenizer, out_dir, args, weights, best, step)

    print(f"\ntraining done. best val ndcg@10 = {best:.4f} -> {out_dir}")
    if run:
        run.finish()
    return out_dir


def _save(model, tokenizer, out_dir: Path, args, weights: dict, best: float,
          step: int) -> None:
    save_ranker(model, tokenizer, out_dir, {
        "base_model": args.base_model,
        # The representation fingerprint. serve.py refuses a model whose fingerprint
        # disagrees with the running code — the train/serve skew guard.
        "format_version": FORMAT_VERSION,
        "profile_max_tokens": PROFILE_MAX_TOKENS,
        "job_max_tokens": JOB_MAX_TOKENS,
        "max_length": args.max_length,
        "subscore_axes": SUBSCORE_AXES,
        "pointwise_label": args.pointwise_label,
        "loss_weights": weights,
        "best_val_ndcg@10": best,
        "step": step,
    })


def _init_wandb(args, weights):
    if not args.wandb:
        return None
    try:
        import wandb
        return wandb.init(project=args.wandb_project, config={
            **vars(args), "loss_weights": weights})
    except Exception as exc:
        print(f"wandb unavailable ({exc}); continuing without it")
        return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the job ranker cross-encoder")
    parser.add_argument("--split-dir", default=str(SPLIT_DIR))
    parser.add_argument("--out", default=str(ARTIFACT_DIR / "ranker"))
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--groups-per-batch", type=int, default=GROUPS_PER_BATCH)
    parser.add_argument("--grad-accum", type=int, default=GRAD_ACCUM_GROUPS)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY_STEPS)
    parser.add_argument("--eval-batches", type=int, default=60)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--max-groups", type=int, default=None)
    parser.add_argument("--max-val-groups", type=int, default=2000)
    parser.add_argument("--pointwise-label", choices=POINTWISE_LABELS, default="raw",
                        help="Set from data/variance.py's verdict.")
    parser.add_argument("--loss-ablation", choices=sorted(ABLATIONS), default="full")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="job-ranker")
    return parser


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    train(build_parser().parse_args())
