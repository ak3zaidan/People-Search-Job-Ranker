"""
Structured features for the LightGBM fusion layer (DESIGN.md 5.2).

These are the signals a transformer handles badly — exact salary deltas, seniority gaps,
geographic containment, recency — plus the time-varying and user-relative ones that are
deliberately kept out of the encoder text so job representations stay cacheable
(DESIGN.md 3.1).

FEATURE_NAMES pins the column order. It is written into the fusion artifact and checked
at load time; appending is safe, reordering is not.

Missing values are emitted as NaN rather than 0 — LightGBM handles NaN natively and
learns a separate split for "unknown", whereas 0 would be read as a real magnitude.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Sequence

from config import SUBSCORE_AXES

NAN = float("nan")

# Sampled from the live `jobs` collection (2k docs across the keyspace), most frequent
# first. Unknown/absent values fall into the trailing "other" bucket.
COMPANY_TAGS = ["S&P 500", "Fortune 100", "Unicorn", "FAANG", "Frontier AI",
                "Startup", "YC"]
BOARDS = ["linkedin", "workday", "indeed", "icims", "naukri", "smartrecruiters",
          "seek", "greenhouse", "oraclecloud", "adp", "paycom", "paylocity",
          "workable", "ukg pro", "lever", "ashby", "other"]

FEATURE_NAMES: list[str] = (
    ["ce_score", "ce_prob"]
    + [f"ce_aux_{axis}" for axis in SUBSCORE_AXES]
    + [
        "pinecone_cosine",
        "bi_encoder_cosine",
        "retrieval_rank",
        "retrieval_rank_pct",
        "exp_delta",
        "abs_exp_delta",
        "exp_in_range",
        "salary_ratio",
        "salary_meets_floor",
        "has_real_pay",
        "same_city",
        "same_state",
        "same_country",
        "is_remote",
        "remote_match",
        "hours_since_posted",
        "log_hours_since_posted",
        "is_new_today",
        "is_target_company",
        "log_employee_count",
        "num_jobs_last_30_days",
        "internship_match",
        "is_internship",
        "visa_blocked",
        "skill_overlap",
        "skill_overlap_count",
        "dup_density",
        "title_token_overlap",
        "board",
    ]
    + [f"company_tag_{t.lower().replace(' ', '_').replace('&', 'and')}" for t in COMPANY_TAGS]
)

# LightGBM categorical columns, by name.
CATEGORICAL_FEATURES = ["board"]

_TOKEN = re.compile(r"[a-z0-9+#.]+")


def _norm(text: Any) -> str:
    return (text or "").strip().lower() if isinstance(text, str) else ""


def _tokens(text: Any) -> set[str]:
    return set(_TOKEN.findall(_norm(text)))


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) or math.isinf(number) else number


def _dt(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value), tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str) and value:
        for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d %H:%M:%S%z", "%Y-%m-%d"):
            try:
                parsed = datetime.strptime(value[:26] if "%z" in fmt else value[:10], fmt)
                return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
            except ValueError:
                continue
    return None


def build_feature_matrix(
    profile: dict,
    jobs: Sequence[dict],
    *,
    ce_scores: Sequence[float] | None = None,
    ce_aux: Sequence[Sequence[float]] | None = None,
    target_companies: set[str] | None = None,
    companies: dict[str, dict] | None = None,
    now: datetime | None = None,
) -> list[list[float]]:
    """Build the (n_jobs, len(FEATURE_NAMES)) feature matrix for one candidate list.

    Operates on a whole list rather than a single pair because two features
    (`dup_density`, `retrieval_rank_pct`) are defined relative to the candidate set.

    `jobs` rows carry the job document fields plus the retrieval metadata attached by
    data/candidates.py or the serving client: `retrieval_rank`, `pinecone_score`, and
    optionally `bi_encoder_score`.
    """
    now = now or datetime.now(timezone.utc)
    target_companies = {_norm(c) for c in (target_companies or set()) if c}
    companies = companies or {}
    n = len(jobs)

    # Set-relative: how many postings share a (title, company) key. High counts are the
    # signature of a single role fanned out across many cities, which the ranker should
    # discount rather than let flood the head.
    dup_counts = Counter(
        (_norm(j.get("title")), _norm(j.get("company"))) for j in jobs
    )

    ident = profile.get("identity") or {}
    loc = profile.get("location") or {}
    obj = profile.get("objective") or {}
    elig = profile.get("eligibility") or {}
    skills_block = profile.get("skills") or {}

    user_years = _as_float(ident.get("years_experience"))
    user_city = _norm(loc.get("city"))
    user_state = _norm(loc.get("state"))
    user_country = _norm(loc.get("country"))
    wants_remote = bool(loc.get("open_to_remote"))
    will_relocate = bool(loc.get("open_to_relocation"))
    desired = _as_float(obj.get("desired_salary_usd"))
    floor = _as_float(obj.get("min_salary_usd"))
    is_student = bool(ident.get("is_student")) or bool(obj.get("open_to_internships"))
    needs_sponsorship = bool(elig.get("sponsorship_needed"))
    auth_countries = {_norm(c) for c in (elig.get("work_authorization_countries") or []) if c}

    user_skills = [s for s in (skills_block.get("primary") or []) + (skills_block.get("secondary") or []) if s]
    user_skill_tokens = [(_norm(s), _tokens(s)) for s in user_skills]
    interest_tokens: set[str] = set()
    for interest in (obj.get("career_interests") or []):
        interest_tokens |= _tokens(interest)

    rows: list[list[float]] = []
    for i, job in enumerate(jobs):
        f: dict[str, float] = {}

        # ---- neural stage -------------------------------------------------------
        score = _as_float(ce_scores[i]) if ce_scores is not None else None
        f["ce_score"] = score if score is not None else NAN
        f["ce_prob"] = 1.0 / (1.0 + math.exp(-score)) if score is not None else NAN
        for k, axis in enumerate(SUBSCORE_AXES):
            value = None
            if ce_aux is not None and i < len(ce_aux) and k < len(ce_aux[i]):
                value = _as_float(ce_aux[i][k])
            f[f"ce_aux_{axis}"] = value if value is not None else NAN

        # ---- retrieval ----------------------------------------------------------
        pine = _as_float(job.get("pinecone_score"))
        f["pinecone_cosine"] = pine if pine is not None else NAN
        bi = _as_float(job.get("bi_encoder_score"))
        f["bi_encoder_cosine"] = bi if bi is not None else NAN
        rank = _as_float(job.get("retrieval_rank"))
        f["retrieval_rank"] = rank if rank is not None else NAN
        f["retrieval_rank_pct"] = (rank / n) if (rank is not None and n) else NAN

        # ---- seniority ----------------------------------------------------------
        job_years = _as_float(job.get("expected_experience_years"))
        if job_years is not None and user_years is not None:
            delta = job_years - user_years
            f["exp_delta"] = delta
            f["abs_exp_delta"] = abs(delta)
            # Mirrors backend EXPERIENCE_RANGE_PADDING = 2.
            f["exp_in_range"] = float(-2.0 <= delta <= 2.0)
        else:
            f["exp_delta"] = f["abs_exp_delta"] = f["exp_in_range"] = NAN

        # ---- compensation -------------------------------------------------------
        lower = _as_float(job.get("pay_range_lower"))
        upper = _as_float(job.get("pay_range_upper"))
        has_real = lower is not None or upper is not None
        pay = lower if lower is not None else upper
        if pay is None:
            pay = _as_float(job.get("ai_salary"))
        f["has_real_pay"] = float(has_real)
        f["salary_ratio"] = (pay / desired) if (pay and desired) else NAN
        f["salary_meets_floor"] = float(pay >= floor) if (pay and floor) else NAN

        # ---- geography ----------------------------------------------------------
        job_city = _norm(job.get("city"))
        job_state = _norm(job.get("state"))
        job_country = _norm(job.get("country"))
        remote = bool(job.get("is_remote"))
        f["same_city"] = float(bool(job_city) and job_city == user_city)
        f["same_state"] = float(bool(job_state) and job_state == user_state)
        f["same_country"] = float(bool(job_country) and job_country == user_country)
        f["is_remote"] = float(remote)
        # Reachable = remote-and-wanted, same city, or willing to relocate.
        f["remote_match"] = float(
            (remote and wants_remote) or f["same_city"] == 1.0 or will_relocate)

        # ---- recency (time-varying: never in the encoder text) -------------------
        posted = _dt(job.get("posted_at") or job.get("created_at") or job.get("posted_date"))
        if posted:
            hours = max(0.0, (now - posted).total_seconds() / 3600.0)
            f["hours_since_posted"] = hours
            f["log_hours_since_posted"] = math.log1p(hours)
            f["is_new_today"] = float(hours < 24)
        else:
            f["hours_since_posted"] = f["log_hours_since_posted"] = f["is_new_today"] = NAN

        # ---- company ------------------------------------------------------------
        company_name = _norm(job.get("company"))
        f["is_target_company"] = float(bool(company_name) and company_name in target_companies)
        company = companies.get(company_name) or companies.get(job.get("company_doc_id") or "") or {}
        headcount = _as_float(company.get("employee_count"))
        f["log_employee_count"] = math.log1p(headcount) if headcount else NAN
        volume = _as_float(company.get("num_jobs_last_30_days"))
        f["num_jobs_last_30_days"] = volume if volume is not None else NAN

        job_tags = {str(t) for t in (job.get("company_tags") or [])}
        for tag in COMPANY_TAGS:
            key = f"company_tag_{tag.lower().replace(' ', '_').replace('&', 'and')}"
            f[key] = float(tag in job_tags)

        # ---- eligibility / type -------------------------------------------------
        internship = bool(job.get("is_internship"))
        f["is_internship"] = float(internship)
        f["internship_match"] = float(internship == is_student)
        # Hard gate: needs sponsorship and the posting is outside where they can work.
        f["visa_blocked"] = float(
            needs_sponsorship and bool(job_country) and bool(auth_countries)
            and job_country not in auth_countries)

        # ---- textual overlap ----------------------------------------------------
        desc_tokens = _tokens(job.get("desc"))
        title_tokens = _tokens(job.get("title"))
        haystack = desc_tokens | title_tokens
        if user_skill_tokens:
            hits = sum(1 for _, toks in user_skill_tokens if toks and toks <= haystack)
            f["skill_overlap"] = hits / len(user_skill_tokens)
            f["skill_overlap_count"] = float(hits)
        else:
            f["skill_overlap"] = f["skill_overlap_count"] = NAN
        f["title_token_overlap"] = (
            len(title_tokens & interest_tokens) / len(interest_tokens)
            if interest_tokens else NAN)

        # ---- set-relative -------------------------------------------------------
        f["dup_density"] = float(dup_counts[(_norm(job.get("title")), company_name)])

        # ---- provenance ---------------------------------------------------------
        board = _norm(job.get("board"))
        f["board"] = float(BOARDS.index(board)) if board in BOARDS else float(len(BOARDS) - 1)

        rows.append([f.get(name, NAN) for name in FEATURE_NAMES])

    return rows


def feature_dict(row: Sequence[float]) -> dict[str, float]:
    """Zip a feature row back into a name->value mapping (debugging / attribution)."""
    return dict(zip(FEATURE_NAMES, row))
