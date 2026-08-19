# People2JobRanker

A cross-encoder that reranks job postings for a job seeker — the layer that sits on top of
vector search and decides what actually goes at the top of the list.

Dense retrieval gets you 500 plausible jobs. It is bad at ordering them: inside a filtered
candidate pool the cosine scores span a hair's breadth, so the "best match" is close to
arbitrary. This model reads the seeker and the posting **together** in one encoder pass, so
it can notice that "5+ years required" conflicts with two years of experience, or that a
"Casting Director" search should not surface die-casting engineers.

<p align="center">
  <a href="https://huggingface.co/akzaidan/People2JobRanker">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-lg-dark.svg">
      <img alt="Model on Hugging Face" src="https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-lg.svg">
    </picture>
  </a>
  &nbsp;
  <a href="https://huggingface.co/datasets/akzaidan/Profile-Jobs-Ranked">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/datasets/huggingface/badges/resolve/main/dataset-on-hf-lg-dark.svg">
      <img alt="Dataset on Hugging Face" src="https://huggingface.co/datasets/huggingface/badges/resolve/main/dataset-on-hf-lg.svg">
    </picture>
  </a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square"></a>
  <a href="https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base"><img alt="base model" src="https://img.shields.io/badge/base-ModernBERT-8A2BE2?style=flat-square"></a>
  <img alt="NDCG@10" src="https://img.shields.io/badge/test%20NDCG%4010-0.746-success?style=flat-square">
  <img alt="training pairs" src="https://img.shields.io/badge/graded%20pairs-6M-orange?style=flat-square">
</p>

**Model:** [akzaidan/People2JobRanker](https://huggingface.co/akzaidan/People2JobRanker) ·
**Dataset:** [akzaidan/Profile-Jobs-Ranked](https://huggingface.co/datasets/akzaidan/Profile-Jobs-Ranked) — 6M LLM-graded (profile, job) pairs

## Results

Held out completely: 6,002 profiles / 146,855 pairs, never seen in training or model
selection. Labels are LLM judge grades (see [Honest limitations](#honest-limitations)).

| metric | model | retrieval order | random |
|---|---|---|---|
| NDCG@10 | **0.746** | 0.640 | 0.521 |
| NDCG@full | **0.794** | — | — |
| judge-label of the #1 result | **55.7** | 46.3 | *(oracle 65.8)* |

- Pair-level agreement with the judge: Pearson **0.716**, Spearman 0.699
- When a strong match exists in the pool, it lands in the model's **top-3 for 86.9%** of lists
- Beats retrieval order on 66% of lists; **every** job family improves (+0.08 to +0.15 NDCG@10)
- Counterfactual fairness probe: flipping the seeker's sponsorship phrase moves scores by
  mean |Δ| = 0.23 points (ordering stability τ = 0.981) — the model ignores work authorization

## Architecture

```
profile text ─┐
              ├─► ModernBERT cross-encoder ─► CLS ─┬─► relevance score  (ranking)
job text     ─┘   (gte-reranker-modernbert-base)   └─► 3 aux heads      (role/skill/level fit)
```

Trained with a three-term objective (`losses.py`): **0.6 × listwise softmax CE** within each
25-job list (ordering), **0.3 × pointwise Huber** (anchors the absolute scale), **0.1 × aux
MSE** (multi-task regularizer, and makes failures diagnosable per axis).

Labels are relevance-only — `0.55·role_fit + 0.45·skill_fit`, scaled 0–100. Location,
compensation, seniority and work authorization are deliberately **excluded** from the
learned score: they are exact computations, and asking a neural net for a fuzzy
approximation of arithmetic costs tokens and accuracy. They belong in the feature/heuristic
layer (`features.py`, `heuristics.py`, `fusion.py`).

## Quickstart

### Use the model

```python
import torch, torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from huggingface_hub import hf_hub_download

REPO = "akzaidan/People2JobRanker"
tok = AutoTokenizer.from_pretrained(REPO)

class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained("Alibaba-NLP/gte-reranker-modernbert-base")
        h = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.main_head, self.aux_head = nn.Linear(h, 1), nn.Linear(h, 3)
    def forward(self, **enc):
        cls = self.dropout(self.encoder(**enc).last_hidden_state[:, 0].float())
        return self.main_head(cls).squeeze(-1), self.aux_head(cls)

model = Ranker()
model.load_state_dict(torch.load(hf_hub_download(REPO, "pytorch_model.bin"), map_location="cpu"))
model.eval()

enc = tok([profile_text] * len(job_texts), job_texts, truncation="longest_first",
          max_length=2048, padding=True, return_tensors="pt")
scores, aux = model(**enc)      # rank by `scores` (higher = better fit)
```

Input text must be rendered by `format.py` — training and serving share that renderer, and
divergence degrades the model silently. `ranker_config.json` carries a fingerprint of the
rendering code so a mismatched deployment fails loudly instead.

### Reproduce training

[`train_from_hf.ipynb`](train_from_hf.ipynb) runs the whole thing end to end on a
2–4× H100 box: pulls the dataset, renders text, splits by profile, smoke-trains, trains,
evaluates on the held-out split, and pushes to the Hub. Test cells after every stage.

```bash
pip install -r requirements.txt
python -m data.build          # assemble + split the corpus
python train.py --epochs 2    # DataParallel across visible GPUs
```

~11 hours on 4× H100 for 2 epochs over 5.7M pairs (~$150 of rented GPU). The loop
checkpoints the best-val model, so interrupting early keeps the best so far.

## Repo layout

| path | what it is |
|---|---|
| `format.py` | **The representation layer.** Adapters → canonical ProfileJSON → rendered text. Training and serving both go through it. PII-free by construction. |
| `model.py` `losses.py` `train.py` `metrics.py` | Cross-encoder, three-term objective, DataParallel training loop, NDCG. |
| `eval.py` | Evaluation gates: does model B beat model A, and is the system good enough to ship. |
| `features.py` `heuristics.py` `fusion.py` | The exact-computation layer that sits over the neural score — years gap, location, comp, visa gating, GBDT fusion. |
| `data/` | Corpus construction: synthetic profile generation (`synth.py`, `profiles.py`), candidate retrieval (`candidates_v2.py`), LLM grading via the OpenAI Batch API (`grade_batch.py`), corpus assembly and splitting (`build.py`). |
| `modal_app.py` | Serving on Modal. |
| `DESIGN.md` | The full design doc — why each decision was made, and what was rejected. |

## How the dataset was built

1. **Profiles** — 248k synthetic US job seekers across 803 occupations and 13 realism
   cohorts (sparse, career-changer, return-to-work, …). No scraped resumes; PII-checked.
2. **Candidates** — for each profile, a seeded randomized query (one career interest +
   5–10 skills) against a Pinecone index of ~12.7M live postings, filtered by the profile's
   location preferences and an experience band. Top 500 → 5 rank buckets → 25 jobs spanning
   the full quality range, from best-available to background noise.
3. **Grading** — each 25-job list graded listwise in one call by `gpt-5-nano`
   (`reasoning_effort=low`) via the Batch API against a banded 0–100 rubric with sub-scores.
   6M pairs for ~$195. The judge never saw ethnicity, legal status, sponsorship need, or the
   free-text bio — those are excluded from the prompt by a whitelist renderer with an
   automated leak check.

<img width="1416" height="250" alt="Screenshot 2026-08-19 at 12 22 43 PM" src="https://github.com/user-attachments/assets/ca933ed9-4c13-4796-869d-1c467feee3ec" />
<img width="858" height="480" alt="Screenshot 2026-08-19 at 12 23 16 PM" src="https://github.com/user-attachments/assets/700f6f9f-3d88-4d03-a826-80b06ee5c73e" />
<img width="849" height="478" alt="Screenshot 2026-08-19 at 12 23 37 PM" src="https://github.com/user-attachments/assets/3ea646c3-b5f6-4e88-8897-1044ab81efd8" />


## Honest limitations

- **Labels are model opinions, not ground truth.** One judge, one rubric, one call per
  list, no human validation. Judge biases transfer directly into the model — and into the
  test metric that scores it.
- **Raw scores are for ordering only.** `sigmoid(score)×100` is inflated (disqualified pairs
  average ~62%). Fit a monotone recalibration before displaying a "% match";
  `calibration/val_preds.parquet` in the model repo has the val predictions to fit on.
- **No seniority, location, comp or eligibility penalty** in the learned score, by design.
  Without the fusion layer, a junior seeker will see staff roles ranked high.
- **~19% of profiles have no good match available** — niche title × narrow geography. No
  ranker fixes an empty market; that is a supply problem.
- **Weakest on licensed professions** (healthcare NDCG@10 0.649), where the unlabeled half
  of qualification fit — degrees, licences, certifications — matters most.
- US market, August 2026 snapshot, synthetic seekers. Validate on real interaction data
  before trusting any of these numbers in production.
