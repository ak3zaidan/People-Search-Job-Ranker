"""
The cross-encoder (DESIGN.md 5.1).

A ModernBERT-class encoder over the joint (profile, job) pair with seven linear heads:
one main relevance score plus six auxiliary heads, one per sub-score axis. Joint encoding
is the whole point — every profile token can attend to every job token, so the model can
notice that "5+ years required" conflicts with two years of experience. A bi-encoder,
embedding each side separately, structurally cannot do that.

forward() returns raw logits and computes no loss, which keeps it nn.DataParallel-safe:
the listwise loss needs whole groups, so it is computed on the gathered output in
train.py rather than per-replica. Same pattern as job_predictor/model.py.

The auxiliary heads are discarded at serving time unless the fusion layer was fitted with
the ce_aux_* features.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from config import (
    BASE_MODEL, DROPOUT, HF_REPO_ID, INFERENCE_BATCH_SIZE, MAX_LENGTH, SUBSCORE_AXES,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class JobRankerModel(nn.Module):
    def __init__(self, model_name: str = BASE_MODEL, dropout: float = DROPOUT,
                 n_aux: int = len(SUBSCORE_AXES), trust_remote_code: bool = True):
        super().__init__()
        try:
            import flash_attn  # noqa: F401
            attn = "flash_attention_2"  # ModernBERT's native path: unpads, fast, correct
        except ImportError:
            # ModernBERT's sdpa path NaNs on padded batches (fully-masked
            # sliding-window attention rows); eager is the correct fallback.
            attn = "eager"
        kwargs = {"trust_remote_code": trust_remote_code, "attn_implementation": attn}
        if torch.cuda.device_count() > 1:
            # ModernBERT's self-compiled embeddings (reference_compile) crash inside
            # nn.DataParallel replicas; eager embeddings are required for multi-GPU.
            kwargs["reference_compile"] = False
        self.encoder = AutoModel.from_pretrained(model_name, **kwargs)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.main_head = nn.Linear(hidden, 1)
        self.aux_head = nn.Linear(hidden, n_aux)
        self.n_aux = n_aux

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.encoder(**kwargs)
        # CLS pooling. ModernBERT has no pooler_output; take position 0 explicitly so the
        # behaviour is identical whichever backbone is swapped in.
        cls = outputs.last_hidden_state[:, 0, :].float()
        cls = self.dropout(cls)
        return self.main_head(cls).squeeze(-1), self.aux_head(cls)


# ---------------------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------------------

def get_tokenizer(model_name: str = BASE_MODEL):
    return AutoTokenizer.from_pretrained(model_name)


def encode_pairs(tokenizer, profile_texts: list[str], job_texts: list[str],
                 max_length: int = MAX_LENGTH, device: torch.device | None = None):
    """Tokenize (profile, job) as a SENTENCE PAIR, not a concatenated string.

    `truncation="longest_first"` trims whichever side is longer, so a very long job
    description cannot evict the entire profile — the failure mode of naive
    concatenate-then-truncate.
    """
    encoded = tokenizer(
        profile_texts, job_texts,
        padding=True, truncation="longest_first", max_length=max_length,
        return_tensors="pt",
    )
    if device is not None:
        encoded = {k: v.to(device) for k, v in encoded.items()}
    return encoded


# ---------------------------------------------------------------------------------------
# Loading / saving
# ---------------------------------------------------------------------------------------

def _strip_ddp(state_dict: dict) -> dict:
    if any(key.startswith("module.") for key in state_dict):
        return {key.replace("module.", "", 1): value for key, value in state_dict.items()}
    return state_dict


def save_ranker(model: JobRankerModel, tokenizer, out_dir: Path, meta: dict) -> Path:
    """Persist weights + tokenizer + the representation fingerprint.

    `meta` records FORMAT_VERSION and the rendering budgets. serve.py refuses to load a
    model whose fingerprint disagrees with the running code — that is the train/serve skew
    guard, and it needs to fail loudly rather than silently degrade.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
    torch.save(state, out_dir / "pytorch_model.bin")
    tokenizer.save_pretrained(out_dir)
    with open(out_dir / "ranker_config.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    return out_dir


def load_ranker(source: str = HF_REPO_ID, base_model: str = BASE_MODEL,
                device: torch.device | None = None,
                local_dir: str | Path | None = None):
    """Load (model, tokenizer, meta). `source` is an HF repo id; `local_dir` overrides it."""
    device = device or DEVICE

    if local_dir is not None:
        local = Path(local_dir)
        weights = local / "pytorch_model.bin"
        meta_path = local / "ranker_config.json"
        tokenizer = AutoTokenizer.from_pretrained(str(local))
    else:
        from huggingface_hub import hf_hub_download
        weights = Path(hf_hub_download(repo_id=source, filename="pytorch_model.bin"))
        try:
            meta_path = Path(hf_hub_download(repo_id=source,
                                             filename="ranker_config.json"))
        except Exception:
            meta_path = None
        tokenizer = AutoTokenizer.from_pretrained(source)

    meta = {}
    if meta_path and Path(meta_path).exists():
        with open(meta_path) as fh:
            meta = json.load(fh)

    model = JobRankerModel(meta.get("base_model", base_model))
    state = torch.load(weights, map_location="cpu", weights_only=False)
    model.load_state_dict(_strip_ddp(state))
    model.to(device).eval()
    return model, tokenizer, meta


# ---------------------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------------------

@torch.no_grad()
def score_pairs(model, tokenizer, profile_text: str, job_texts: list[str],
                *, batch_size: int = INFERENCE_BATCH_SIZE,
                device: torch.device | None = None,
                max_length: int = MAX_LENGTH,
                return_aux: bool = True) -> tuple[list[float], list[list[float]]]:
    """Score one profile against many jobs. Returns (main_logits, aux_logits)."""
    device = device or DEVICE
    model.eval()
    scores: list[float] = []
    aux: list[list[float]] = []

    autocast = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if device.type == "cuda" else torch.autocast(device_type="cpu",
                                                             enabled=False))
    for start in range(0, len(job_texts), batch_size):
        chunk = job_texts[start:start + batch_size]
        encoded = encode_pairs(tokenizer, [profile_text] * len(chunk), chunk,
                               max_length=max_length, device=device)
        with autocast:
            main, aux_logits = model(**encoded)
        scores.extend(main.float().cpu().tolist())
        if return_aux:
            aux.extend(aux_logits.float().cpu().tolist())

    return scores, aux


@torch.no_grad()
def score_flat(model, tokenizer, profile_texts: list[str], job_texts: list[str],
               *, batch_size: int = INFERENCE_BATCH_SIZE,
               device: torch.device | None = None) -> tuple[list[float], list[list[float]]]:
    """Score aligned (profile, job) pairs — used by eval and by fusion feature extraction,
    where each row can have a different profile."""
    device = device or DEVICE
    model.eval()
    scores: list[float] = []
    aux: list[list[float]] = []
    autocast = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if device.type == "cuda" else torch.autocast(device_type="cpu",
                                                             enabled=False))
    for start in range(0, len(job_texts), batch_size):
        p_chunk = profile_texts[start:start + batch_size]
        j_chunk = job_texts[start:start + batch_size]
        encoded = encode_pairs(tokenizer, p_chunk, j_chunk, device=device)
        with autocast:
            main, aux_logits = model(**encoded)
        scores.extend(main.float().cpu().tolist())
        aux.extend(aux_logits.float().cpu().tolist())
    return scores, aux
