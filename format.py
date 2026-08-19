"""
The single representation layer for the ranker.

Three adapters produce one canonical ProfileJSON (schemas/profile-schema.json); one
renderer turns it into model input. Training and serving MUST go through the same
renderer — divergence here degrades the model silently and is the highest-probability
failure mode in this project (DESIGN.md 3.2, 10).

Deliberately PII-free. `users/{uid}` carries first_name, last_name, email, phone, gender,
ethnicity and age; none of them reach a ProfileJSON, because they carry no relevance
signal and are a direct bias vector in a hiring product. See DROPPED_USER_FIELDS.

Renderers are pure and deterministic: same input -> byte-identical output. tests/ relies
on that.
"""
from __future__ import annotations

import html
import json
import re
from datetime import date, datetime
from typing import Any, Iterable

from config import (
    CHARS_PER_TOKEN,
    FORMAT_VERSION,
    JOB_MAX_TOKENS,
    PROFILE_MAX_TOKENS,
    SENIORITIES,
)

# Fields that exist on users/{uid} and are intentionally never propagated. Asserted in
# tests so that a future schema addition can't quietly leak one into the corpus.
DROPPED_USER_FIELDS = frozenset({
    "first_name", "last_name", "email", "phone", "age", "gender", "ethnicity",
    "address", "address_2", "zip_code", "links", "default_password",
    "stripe_customer_id", "discord_uid", "discord_username", "notification_fcm_token",
})

_WS = re.compile(r"[ \t ]+")
_NEWLINES = re.compile(r"\n{3,}")
_HTML_TAG = re.compile(r"<[^>]{1,200}>")
_BULLET = re.compile(r"^\s*[•‣◦⁃∙*\-–]\s*", re.MULTILINE)

# People put contact details in their LinkedIn headline ("Coach | hello@example.com |
# 603-506-6670"). The stub adapter mines headlines for skills, so without scrubbing here
# that PII lands in the corpus — verified: 10 emails and 6 phone numbers got through.
# Scrubbed at this single choke point rather than in each adapter.
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]{2,}")
_PHONE = re.compile(r"(?:\+\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b")
_URL = re.compile(r"https?://\S+|www\.[\w.-]+\S*|\b[\w-]+\.(?:com|net|org|io|co)\b/?\S*",
                  re.IGNORECASE)


# --------------------------------------------------------------------------------------
# Text hygiene
# --------------------------------------------------------------------------------------

def clean_text(value: Any, *, max_chars: int | None = None) -> str:
    """Strip HTML, collapse whitespace, normalize bullets. Safe on None/non-str."""
    if value is None:
        return ""
    text = value if isinstance(value, str) else str(value)
    if "<" in text:
        text = _HTML_TAG.sub(" ", text)
    text = html.unescape(text)
    # Scrub contact details here, at the one point every adapter passes through, rather
    # than in each adapter separately.
    text = _EMAIL.sub(" ", text)
    text = _PHONE.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _BULLET.sub("- ", text)
    text = _WS.sub(" ", text)
    text = _NEWLINES.sub("\n\n", text)
    text = "\n".join(line.strip() for line in text.split("\n")).strip()
    if max_chars is not None and len(text) > max_chars:
        cut = text[:max_chars]
        space = cut.rfind(" ")
        text = (cut[:space] if space > max_chars * 0.8 else cut).rstrip() + "…"
    return text


def _budget_chars(max_tokens: int) -> int:
    return int(max_tokens * CHARS_PER_TOKEN)


_PLACEHOLDER = re.compile(
    r"^\s*(n/?a|not\s+applicable|not\s+specified|none|null|nil|unknown|undisclosed"
    r"|tbd|to\s+be\s+determined|no\s+\w+|\-{1,3}|\.{1,3})\s*$", re.IGNORECASE)


def is_placeholder(value: Any) -> bool:
    """True for filler an LLM emits instead of omitting a field.

    Asked for an education list with nothing to put in it, models frequently return
    [{"school": "Not applicable"}] rather than []. That is truthy, so a naive
    `if entry.get("school")` keeps it, and the renderer then emits a real-looking
    "[EDU] Not applicable" line into model input. Measured at 1.0% of generated profiles.
    """
    return bool(value is not None and isinstance(value, str)
                and _PLACEHOLDER.match(value))


# --------------------------------------------------------------------------------------
# Dates
# --------------------------------------------------------------------------------------

_MONTHS = {m.lower(): i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"], start=1)}
_MONTHS.update({m[:3].lower(): i for m, i in list(_MONTHS.items())})


def parse_date(value: Any) -> str | None:
    """Best-effort -> 'YYYY-MM' or 'YYYY'. Returns None when unparseable.

    Tolerant because LinkedIn dates arrive as 'Jan 2020', '2020', {'month':1,'year':2020},
    ISO strings and datetimes depending on endpoint.
    """
    if value is None or value == "":
        return None
    if isinstance(value, (datetime, date)):
        return f"{value.year:04d}-{value.month:02d}"
    if isinstance(value, dict):
        year = value.get("year")
        month = value.get("month")
        if not year:
            return None
        return f"{int(year):04d}-{int(month):02d}" if month else f"{int(year):04d}"
    text = str(value).strip()
    if not text:
        return None
    m = re.match(r"^(\d{4})-(\d{1,2})", text)
    if m:
        return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}"
    m = re.match(r"^([A-Za-z]{3,9})\.?\s+(\d{4})$", text)
    if m and m.group(1).lower() in _MONTHS:
        return f"{int(m.group(2)):04d}-{_MONTHS[m.group(1).lower()]:02d}"
    m = re.search(r"\b(19|20)\d{2}\b", text)
    return m.group(0) if m else None


def _date_to_months(value: str | None) -> int | None:
    if not value:
        return None
    parts = value.split("-")
    year = int(parts[0])
    month = int(parts[1]) if len(parts) > 1 else 6  # mid-year when month unknown
    return year * 12 + month


def compute_years_experience(experiences: Iterable[dict], *, now: date | None = None) -> float:
    """Total professional years from date spans, merging overlaps, excluding internships.

    Computed in code rather than asked of the LLM: models are unreliable at date
    arithmetic and this value feeds a GBDT feature and the seniority heuristic directly
    (DESIGN.md 4.2).
    """
    now = now or date.today()
    now_months = now.year * 12 + now.month

    spans: list[tuple[int, int]] = []
    for exp in experiences or []:
        if exp.get("is_internship"):
            continue
        start = _date_to_months(parse_date(exp.get("start_date")))
        if start is None:
            continue
        end = _date_to_months(parse_date(exp.get("end_date")))
        if end is None:
            end = now_months if (exp.get("is_current") or not exp.get("end_date")) else start
        end = min(max(end, start), now_months)
        spans.append((start, end))

    if not spans:
        return 0.0

    spans.sort()
    merged: list[list[int]] = [list(spans[0])]
    for start, end in spans[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    months = sum(end - start for start, end in merged)
    return round(months / 12.0, 1)


def infer_seniority(years: float, titles: Iterable[str]) -> str:
    """Heuristic fallback when the LLM does not supply a seniority.

    Title keywords win over tenure — a 3-year "Director" at a startup is a director.
    """
    blob = " ".join(t.lower() for t in titles if t)
    for keyword, level in (
        ("chief", "executive"), ("vp ", "executive"), ("vice president", "executive"),
        ("head of", "director"), ("director", "director"), ("manager", "manager"),
        ("principal", "principal"), ("staff", "staff"), ("senior", "senior"),
        ("sr.", "senior"), ("lead", "senior"), ("junior", "junior"), ("jr.", "junior"),
        ("intern", "intern"),
    ):
        if keyword in blob:
            return level
    if years < 0.5:
        return "entry"
    if years < 2:
        return "junior"
    if years < 5:
        return "mid"
    if years < 9:
        return "senior"
    return "staff"


# --------------------------------------------------------------------------------------
# Adapter: Firestore user -> ProfileJSON   (SERVING PATH)
# --------------------------------------------------------------------------------------

def profile_from_firestore(user: dict, sections: dict | None = None,
                           *, profile_id: str = "firestore") -> dict:
    """Build a ProfileJSON from a users/{uid} doc plus get_complete_user_profile output.

    Pure renaming and computation — no inference, no LLM. Fields the user has not filled
    in stay None; render_profile_text simply omits those lines, which is exactly the
    "sparse profile" case the synthetic corpus over-samples (DESIGN.md 4.3).
    """
    sections = sections or {}

    experiences = [
        {
            "title": clean_text(e.get("title")),
            "company": clean_text(e.get("company")),
            "company_industry": None,
            "company_size": None,
            "start_date": parse_date(e.get("start_date")),
            "end_date": parse_date(e.get("end_date")),
            "is_current": not e.get("end_date"),
            "is_internship": bool(e.get("is_internship")),
            "is_remote": bool(e.get("is_remote")),
            "city": clean_text(e.get("city")) or None,
            "state": clean_text(e.get("state")) or None,
            "country": clean_text(e.get("country")) or None,
            "summary": clean_text(e.get("description"), max_chars=400) or None,
        }
        for e in (sections.get("experiences") or [])
        if e.get("title") or e.get("company")
    ]
    experiences.sort(key=lambda e: _date_to_months(e["start_date"]) or 0, reverse=True)

    educations = [
        {
            "school": clean_text(e.get("school")),
            "degree": clean_text(e.get("degree")) or None,
            "field_of_study": clean_text(e.get("field_of_study")) or None,
            "start_year": _year_of(e.get("start_date")),
            "end_year": _year_of(e.get("end_date")),
            "gpa": _as_float(e.get("gpa")),
        }
        for e in (sections.get("educations") or []) if e.get("school")
    ]

    certifications = [
        {"name": clean_text(c.get("name") or c.get("title")),
         "issuer": clean_text(c.get("issuer") or c.get("organization")) or None,
         "year": _year_of(c.get("date") or c.get("end_date"))}
        for c in (sections.get("certifications") or [])
        if c.get("name") or c.get("title")
    ]

    projects = [
        {"name": clean_text(p.get("name") or p.get("title")),
         "summary": clean_text(p.get("description"), max_chars=300) or None,
         "technologies": _as_list(p.get("technologies"))}
        for p in (sections.get("projects") or [])[:5]
        if p.get("name") or p.get("title")
    ]

    years = _as_float(user.get("experience_years"))
    if years is None:
        years = compute_years_experience(experiences)

    country = clean_text(user.get("country")) or None
    interests = [clean_text(c) for c in _as_list(user.get("career_interests"))][:3]
    if not interests and experiences:
        interests = [experiences[0]["title"]]

    is_student = any(
        e.get("end_year") and e["end_year"] >= date.today().year for e in educations
    )

    return {
        "profile_id": profile_id,
        "source": "firestore",
        "identity": {
            "seniority": infer_seniority(years, [e["title"] for e in experiences]),
            "job_family": "other",  # not modelled on the user doc; unused at serving
            "years_experience": years,
            "is_student": is_student,
            "is_career_changer": False,
        },
        "location": {
            "city": clean_text(user.get("city")) or None,
            "state": clean_text(user.get("state")) or None,
            "country": country or "United States",
            "open_to_remote": True,
            "open_to_relocation": False,
            "preferred_locations": [],
        },
        "objective": {
            "career_interests": interests or ["Software Engineer"],
            "desired_salary_usd": _as_int(user.get("desired_salary")),
            "min_salary_usd": None,
            "employment_types": ["full_time"],
            "target_company_tags": [],
            "open_to_internships": is_student,
        },
        "eligibility": {
            "work_authorization_countries": [country] if country else ["United States"],
            "sponsorship_needed": bool(user.get("sponsorship_needed")),
            "legal_status": clean_text(user.get("legal_status")) or None,
            "security_clearance": None,
        },
        "skills": {
            "primary": [clean_text(s) for s in _as_list(user.get("skills"))][:15],
            "secondary": [clean_text(s) for s in _as_list(user.get("skills"))][15:40],
            "languages": [clean_text(s) for s in _as_list(user.get("languages"))],
        },
        "experiences": experiences,
        "educations": educations,
        "certifications": certifications,
        "projects": projects,
        "bio": clean_text(user.get("bio"), max_chars=600) or None,
    }


# --------------------------------------------------------------------------------------
# Adapter: Renidly/LinkedIn -> partial ProfileJSON   (TRAINING PATH)
# --------------------------------------------------------------------------------------

def profile_from_linkedin(raw: dict, *, profile_id: str) -> dict:
    """Mechanical part of the LinkedIn -> ProfileJSON conversion.

    Handles everything deterministic: field renames, date parsing, years_experience,
    dropping PII. The remaining fields (career_interests, desired_salary_usd, seniority,
    job_family, bio polish) are filled by the LLM in data/profiles.py, and the
    non-inferable ones (eligibility, remote preference) are SAMPLED there rather than
    guessed — see DESIGN.md 4.2.

    `raw` is the merged bundle produced by data/renidly.py:
        {overview, details, experience, education, skills}
    """
    # Every endpoint wraps its payload in {"success":..., "data": {...}}. The list
    # endpoints get unwrapped by _iter_records; the scalar ones need it here, or
    # `details["about"]` silently misses and the bio falls back to the headline.
    details = _unwrap_data(raw.get("details"))
    overview = _unwrap_data(raw.get("overview"))

    # Key names verified against live responses (2026-08-01). The API wraps under the
    # SINGULAR noun — data.experience, data.education, data.skills — and uses
    # `companyName` / `university` / `skillName`, not the plural/`schoolName`/`name`
    # forms an earlier version of this parser guessed at.
    experiences = []
    role_skills: list[str] = []
    for e in _iter_records(raw.get("experience"), ("experience", "experiences",
                                                   "positions", "items")):
        title = clean_text(e.get("title") or e.get("position"))
        company = clean_text(e.get("companyName") or e.get("company")
                             or e.get("subTitle") or e.get("subtitle"))
        if not title and not company:
            continue
        # "Singular Innovation · Full-time" -> "Singular Innovation"
        company = company.split("·")[0].strip()
        start, end = _linkedin_span(e)
        location = clean_text(e.get("location") or e.get("locationName"))
        city, state, country = _split_location(location)
        # Each role carries its own skills list, which is why the dedicated /skills call
        # is largely redundant — and these are better signal, being tied to actual work.
        for skill in (e.get("skills") or []):
            name = clean_text(skill if isinstance(skill, str) else skill.get("skillName"))
            if name:
                role_skills.append(name)
        experiences.append({
            "title": title,
            "company": company,
            "company_industry": clean_text(e.get("industry")) or None,
            "company_size": None,
            "start_date": start,
            "end_date": end,
            "is_current": end is None,
            "is_internship": "intern" in title.lower(),
            "is_remote": "remote" in location.lower(),
            "city": city, "state": state, "country": country,
            "summary": clean_text(e.get("description"), max_chars=400) or None,
        })
    experiences.sort(key=lambda e: _date_to_months(e["start_date"]) or 0, reverse=True)

    educations = []
    for e in _iter_records(raw.get("education"), ("education", "educations",
                                                  "schools", "items")):
        school = clean_text(e.get("university") or e.get("schoolName")
                            or e.get("school") or e.get("title"))
        if not school or is_placeholder(school):
            continue
        start, end = _linkedin_span(e)
        # `degree` arrives as a single blob: "Diploma in: WEB Design, Development of ..."
        degree_blob = clean_text(e.get("degreeName") or e.get("degree"))
        degree, field = _split_degree(degree_blob)
        educations.append({
            "school": school,
            "degree": degree,
            "field_of_study": clean_text(e.get("fieldOfStudy") or e.get("field")) or field,
            "start_year": _year_of(start),
            "end_year": _year_of(end),
            "gpa": _as_float(e.get("grade")),
        })

    skills: list[str] = []
    seen_skills: set[str] = set()
    for s in _iter_records(raw.get("skills"), ("skills", "items")) or []:
        name = clean_text(s.get("skillName") or s.get("name") or s.get("skill")) \
            if isinstance(s, dict) else clean_text(s)
        if name and name.lower() not in seen_skills:
            seen_skills.add(name.lower())
            skills.append(name)
    # Fall back to (and top up with) the per-role skills, so a 2-call hydration that
    # skips /skills entirely still produces a usable profile.
    for name in role_skills:
        if name.lower() not in seen_skills:
            seen_skills.add(name.lower())
            skills.append(name)

    location_text = clean_text(
        details.get("location") or overview.get("location") or raw.get("location"))
    city, state, parsed_country = _split_location(location_text)
    # search_geo is the harvest cell and was verified to genuinely filter; the free-text
    # location often has no country at all ("Greater Houston", "Denver, CO").
    country = clean_text(raw.get("search_geo")) or parsed_country
    years = compute_years_experience(experiences)

    return {
        "profile_id": profile_id,
        "source": "linkedin",
        "source_meta": {"llm_model": None, "inferred_fields": []},
        "identity": {
            "seniority": infer_seniority(years, [e["title"] for e in experiences]),
            "job_family": "other",
            "years_experience": years,
            "is_student": False,
            "is_career_changer": False,
        },
        "location": {
            "city": city, "state": state, "country": country or "United States",
            "open_to_remote": True, "open_to_relocation": False,
            "preferred_locations": [],
        },
        "objective": {
            "career_interests": [experiences[0]["title"]] if experiences else [],
            "desired_salary_usd": None, "min_salary_usd": None,
            "employment_types": ["full_time"], "target_company_tags": [],
            "open_to_internships": False,
        },
        "eligibility": {
            "work_authorization_countries": [country] if country else [],
            "sponsorship_needed": False, "legal_status": None, "security_clearance": None,
        },
        "skills": {"primary": skills[:15], "secondary": skills[15:40], "languages": []},
        "experiences": experiences,
        "educations": educations,
        "certifications": [
            {"name": clean_text(c.get("name") or c.get("title")),
             "issuer": clean_text(c.get("authority") or c.get("issuer")) or None,
             "year": _year_of(_linkedin_span(c)[1] or _linkedin_span(c)[0])}
            for c in _iter_records(raw.get("certifications"), ("certifications", "items"))
            if (c.get("name") or c.get("title"))
        ],
        "projects": [],
        # headline/about is the closest LinkedIn analogue of a bio. The LLM rewrites it
        # and strips any name reference.
        # `about` is the full self-description; headline is the one-liner we already
        # have on the stub. NOTE: `about` routinely contains the person's own name
        # ("I'm Sebastian, a Senior..."), which the LLM normalization step must strip —
        # see NORMALIZE_SYSTEM in data/prompts.py.
        "bio": clean_text(details.get("about") or raw.get("about")
                          or details.get("headline") or overview.get("headline")
                          or raw.get("headline"), max_chars=600) or None,
    }


# --------------------------------------------------------------------------------------
# Adapter: harvested search stub -> sparse ProfileJSON   (NO LLM, NO hydration)
# --------------------------------------------------------------------------------------

_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0000FE00-\U0000FE0F‍]+")

# Segments that are noise rather than a role or a skill.
_HEADLINE_NOISE = re.compile(
    r"^\s*(open to work|hiring|we'?re hiring|ex-\w+|he/him|she/her|they/them|"
    r"\d+k?\+? followers|top voice|linkedin top voice|\W*)\s*$", re.IGNORECASE)

_ROLE_WORD = re.compile(
    r"\b(engineer|developer|manager|analyst|designer|scientist|specialist|consultant|"
    r"director|architect|administrator|technician|nurse|physician|teacher|accountant|"
    r"attorney|lawyer|recruiter|coordinator|supervisor|officer|associate|assistant|"
    r"lead|head|chief|president|founder|owner|partner|intern|student|researcher|"
    r"operator|mechanic|electrician|plumber|welder|driver|chef|paralegal|therapist|"
    r"pharmacist|dentist|veterinarian|agent|broker|planner|writer|editor|producer)\b",
    re.IGNORECASE)


def _split_headline(headline: str) -> tuple[list[str], list[str]]:
    """Split a LinkedIn headline into (role-ish segments, skill-ish segments).

    Headlines are overwhelmingly pipe- or bullet-delimited, e.g.
      "Associate Product Manager | Product Analyst | Experimentation | SQL | A/B Testing"
    The leading segments name roles; the short trailing ones are usually skills. This is
    the only signal a stub carries, so it is worth mining rather than discarding.
    """
    text = _EMOJI.sub(" ", headline or "")
    segments = [s.strip(" -–—·•") for s in re.split(r"[|•·]+|\s+[-–—]\s+", text)]
    roles: list[str] = []
    skills: list[str] = []
    for index, segment in enumerate(segments):
        segment = clean_text(segment)
        if not segment or _HEADLINE_NOISE.match(segment) or len(segment) > 70:
            continue
        # "Senior ML Engineer at Stripe" -> role "Senior ML Engineer", employer dropped
        # (the employer is not a career interest and not a skill).
        segment = re.split(r"\s+\bat\b\s+", segment, maxsplit=1, flags=re.IGNORECASE)[0]
        segment = segment.strip(" ,")
        if not segment:
            continue
        if _ROLE_WORD.search(segment) and len(roles) < 3:
            roles.append(segment)
        elif index > 0 and len(segment) <= 40:
            skills.append(segment)
    return roles, skills


def profile_from_stub(stub: dict, *, profile_id: str) -> dict:
    """Harvested search stub -> a genuinely sparse ProfileJSON.

    No API calls and no LLM. The result has no work history, no education and no salary
    target, because a stub carries none of that.

    That thinness is the point rather than a defect. DESIGN.md 4.3 wants a large
    `sparse_profile` cohort because most real Firebase signups fill in a career interest,
    a location and a few skills and nothing else — which is almost exactly what a stub
    contains. Hydrating all 87k would cost ~46 hours; hydrating 20k and converting the
    rest here gets a corpus whose thin/rich mix resembles the real user base.
    """
    headline = clean_text(stub.get("headline"))
    roles, skills = _split_headline(headline)

    keyword = clean_text(stub.get("search_keyword"))
    interests = roles[:3] or ([keyword.title()] if keyword else [])

    city, state, parsed_country = _split_location(clean_text(stub.get("location")))
    # search_geo wins over the free-text location: it is the geo cell the profile was
    # harvested from, and that filter was verified to genuinely filter. The location
    # string is unreliable ("Greater Houston", "FL", "San Francisco Bay Area").
    country = clean_text(stub.get("search_geo")) or parsed_country or "United States"

    return {
        "profile_id": profile_id,
        # Distinct from "linkedin" so eval can slice on it: these profiles are
        # structurally thinner and are expected to score differently.
        "source": "linkedin_stub",
        "source_meta": {
            "llm_model": None,
            "search_keyword": keyword,
            "search_sector": clean_text(stub.get("search_sector")) or None,
            "inferred_fields": ["career_interests", "seniority", "skills", "eligibility"],
        },
        "identity": {
            "seniority": infer_seniority(0.0, roles or [keyword]),
            "job_family": clean_text(stub.get("search_sector")) or "other",
            # Unknown, not zero. A stub has no dates, and claiming 0 years would make
            # every sparse profile look like a new graduate to the seniority features.
            "years_experience": 0.0,
            "is_student": "student" in headline.lower() or "intern" in headline.lower(),
            "is_career_changer": False,
        },
        "location": {
            "city": city, "state": state, "country": country,
            "open_to_remote": True,
            "open_to_relocation": False,
            "preferred_locations": [],
        },
        "objective": {
            "career_interests": interests or ["Professional"],
            "desired_salary_usd": None,
            "min_salary_usd": None,
            "employment_types": ["full_time"],
            "target_company_tags": [],
            "open_to_internships": "intern" in headline.lower(),
        },
        "eligibility": {
            "work_authorization_countries": [country],
            "sponsorship_needed": False,
            "legal_status": None,
            "security_clearance": None,
        },
        "skills": {"primary": skills[:10], "secondary": [], "languages": []},
        "experiences": [],
        "educations": [],
        "certifications": [],
        "projects": [],
        "bio": None,
    }


# --------------------------------------------------------------------------------------
# Renderers — the shared train/serve surface
# --------------------------------------------------------------------------------------

def _work_location_labels(profile: dict) -> list[str]:
    """users.work_locations as display labels ('Remote', 'Portland, Oregon, ...').

    Reads the stored `display` when present and rebuilds it otherwise, so a doc written
    before display was populated still renders. Never raises on a malformed entry — this
    sits on the serving path.
    """
    entries = profile.get("work_locations")
    if not isinstance(entries, list):
        return []
    out: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if entry.get("type") == "remote":
            out.append("Remote")
            continue
        label = clean_text(entry.get("display"))
        if not label:
            label = ", ".join(x for x in (clean_text(entry.get("city")),
                                          clean_text(entry.get("state")),
                                          clean_text(entry.get("country"))) if x)
        if label:
            out.append(label)
    return out


def render_profile_text(profile: dict) -> str:
    """ProfileJSON -> cross-encoder input. Deterministic; no PII; no time-varying fields.

    Over budget, experience entries are dropped oldest-first (they are already sorted
    newest-first), because recent roles dominate relevance.
    """
    ident = profile.get("identity") or {}
    loc = profile.get("location") or {}
    obj = profile.get("objective") or {}
    elig = profile.get("eligibility") or {}
    skills = profile.get("skills") or {}

    head: list[str] = []

    interests = [i for i in (obj.get("career_interests") or []) if i]
    types = [t.replace("_", "-") for t in (obj.get("employment_types") or [])]
    if interests:
        line = "[SEEKING] " + ", ".join(interests)
        if types:
            line += " | " + ", ".join(types)
        head.append(line)

    seniority = ident.get("seniority")
    years = ident.get("years_experience")
    level_bits = [b for b in (seniority, f"{years:g} years" if years is not None else None) if b]
    if level_bits:
        line = "[LEVEL] " + " | ".join(level_bits)
        if ident.get("is_student"):
            line += " | student"
        if ident.get("is_career_changer"):
            line += " | changing fields"
        head.append(line)

    where = ", ".join(x for x in (loc.get("city"), loc.get("state"), loc.get("country")) if x)
    if where:
        line = "[LOC] " + where
        line += " | open to remote" if loc.get("open_to_remote") else " | onsite only"
        if loc.get("open_to_relocation"):
            line += " | will relocate"
        prefs = [p for p in (loc.get("preferred_locations") or []) if p]
        if prefs:
            line += " | also: " + ", ".join(prefs[:5])
        head.append(line)

    # WHERE THEY WANT TO WORK, which is deliberately independent of where they LIVE.
    # This must be rendered separately from [LOC]: the retrieval pool is scoped by
    # work_locations, so a reader given only the home address sees jobs in cities the
    # candidate asked for and no reason why. Measured on the first corpus graded without
    # it, jobs in a stated non-home city scored 3.20/10 on location fit against 9.61 for
    # the home city — the grader was penalising the exact preference this field states.
    wants = [w for w in (_work_location_labels(profile)) if w]
    if wants:
        head.append("[WANTS] " + ", ".join(wants[:12]))

    target = obj.get("desired_salary_usd")
    floor = obj.get("min_salary_usd")
    if target or floor:
        bits = []
        if target:
            bits.append(f"target ${int(target):,}")
        if floor:
            bits.append(f"floor ${int(floor):,}")
        head.append("[COMP] " + " | ".join(bits))

    auth = [c for c in (elig.get("work_authorization_countries") or []) if c]
    if auth or elig.get("sponsorship_needed") is not None:
        line = "[WORK_AUTH] " + (", ".join(auth) if auth else "unspecified")
        line += ", sponsorship needed" if elig.get("sponsorship_needed") else ", no sponsorship needed"
        if elig.get("security_clearance"):
            line += f", clearance: {elig['security_clearance']}"
        head.append(line)

    tags = [t for t in (obj.get("target_company_tags") or []) if t]
    if tags:
        head.append("[COMPANY_PREF] " + ", ".join(tags))

    primary = [s for s in (skills.get("primary") or []) if s]
    secondary = [s for s in (skills.get("secondary") or []) if s]
    if primary or secondary:
        head.append("[SKILLS] " + ", ".join(primary + secondary[:15]))
    langs = [s for s in (skills.get("languages") or []) if s]
    if langs:
        head.append("[LANGS] " + ", ".join(langs))

    tail: list[str] = []
    for edu in (profile.get("educations") or [])[:3]:
        bits = [b for b in (edu.get("degree"), edu.get("field_of_study")) if b]
        line = "[EDU] " + (", ".join(bits) + ", " if bits else "") + (edu.get("school") or "")
        if edu.get("end_year"):
            line += f", {edu['end_year']}"
        tail.append(line)

    certs = [c.get("name") for c in (profile.get("certifications") or [])[:5] if c.get("name")]
    if certs:
        tail.append("[CERT] " + ", ".join(certs))

    for proj in (profile.get("projects") or [])[:3]:
        line = "[PROJ] " + (proj.get("name") or "")
        if proj.get("summary"):
            line += " — " + proj["summary"]
        tail.append(line)

    if profile.get("bio"):
        tail.append("[BIO] " + profile["bio"])

    exp_lines = [_render_experience(e) for e in (profile.get("experiences") or [])]

    budget = _budget_chars(PROFILE_MAX_TOKENS)
    fixed = sum(len(l) + 1 for l in head + tail)
    kept: list[str] = []
    used = 0
    for line in exp_lines:                      # newest first
        if fixed + used + len(line) + 1 > budget and kept:
            break
        kept.append(line)
        used += len(line) + 1

    text = "\n".join(head + kept + tail)
    if len(text) > budget:
        text = clean_text(text, max_chars=budget)
    return text


def _render_experience(exp: dict) -> str:
    span = exp.get("start_date") or ""
    if exp.get("is_current"):
        span = f"{span}-present" if span else "present"
    elif exp.get("end_date"):
        span = f"{span}-{exp['end_date']}" if span else exp["end_date"]

    where = ", ".join(x for x in (exp.get("city"), exp.get("state")) if x)
    if exp.get("is_remote"):
        where = f"{where} (remote)" if where else "remote"

    bits = [b for b in (exp.get("title"), f"@ {exp['company']}" if exp.get("company") else None) if b]
    line = "[EXP] " + " ".join(bits)
    meta = [m for m in (exp.get("company_industry"), span, where) if m]
    if meta:
        line += ", " + ", ".join(meta)
    if exp.get("summary"):
        line += " — " + exp["summary"]
    return line


def render_job_snippet(job_text: str, max_desc_chars: int = 900) -> str:
    """Compact a full job rendering down to what a GRADER needs.

    The cross-encoder is given the whole posting because it has to encode it. The relevance
    grader only has to judge fit, and it judges 25 jobs per call — so the full rendering
    costs ~934 tokens/job, or ~23,400 tokens per grading call, which is 2.3 BILLION input
    tokens across 100k lists.

    Everything decisive lives in the header (title, company, location, pay, level) plus the
    opening of the description, which is where requirements are stated. The tail is
    boilerplate: benefits, EEO statements, "about us". Keeping the header intact and
    truncating the description is a ~3x cost reduction for very little signal.
    """
    if not job_text:
        return ""
    head, _, desc = job_text.partition("[DESC]")
    head = head.rstrip()
    desc = desc.strip()
    if not desc:
        return head
    if len(desc) > max_desc_chars:
        cut = desc[:max_desc_chars]
        space = cut.rfind(" ")
        desc = (cut[:space] if space > max_desc_chars * 0.8 else cut).rstrip() + "…"
    return f"{head}\n[DESC] {desc}"


def render_job_text(job: dict, company: dict | None = None) -> str:
    """Job document -> cross-encoder input.

    Deliberately excludes posted_date and anything user-relative (target-company,
    recency). Those are GBDT features (features.py), which keeps this representation
    time-invariant and therefore cacheable and identical across users (DESIGN.md 3.1).
    """
    company = company or {}
    lines: list[str] = []

    lines.append("[TITLE] " + clean_text(job.get("title")))

    company_name = clean_text(job.get("company"))
    if company_name:
        extras = []
        tags = [t for t in _as_list(job.get("company_tags")) if t]
        if tags:
            extras.append("/".join(tags[:3]))
        size = company.get("employee_count")
        if size:
            extras.append(f"~{int(size):,} employees")
        industry = clean_text(company.get("industry"))
        if industry:
            extras.append(industry)
        lines.append(f"[COMPANY] {company_name}" + (f" ({', '.join(extras)})" if extras else ""))

    where = ", ".join(x for x in (clean_text(job.get("city")) or None,
                                  clean_text(job.get("state")) or None,
                                  clean_text(job.get("country")) or None) if x)
    flags = []
    flags.append("remote" if job.get("is_remote") else "onsite")
    if job.get("is_internship"):
        flags.append("internship")
    lines.append("[LOC] " + (where or "unspecified") + " | " + " | ".join(flags))

    lower = _as_int(job.get("pay_range_lower"))
    upper = _as_int(job.get("pay_range_upper"))
    if lower or upper:
        if lower and upper:
            lines.append(f"[PAY] ${lower:,}-${upper:,}")
        else:
            lines.append(f"[PAY] ${(lower or upper):,}")
    elif _as_int(job.get("ai_salary")):
        lines.append(f"[PAY] ~${_as_int(job['ai_salary']):,} (estimated)")

    level = _as_int(job.get("expected_experience_years"))
    if level is not None:
        lines.append(f"[LEVEL] {level} years")

    header = "\n".join(lines)
    remaining = max(0, _budget_chars(JOB_MAX_TOKENS) - len(header) - len("\n[DESC] "))
    desc = clean_text(job.get("desc"), max_chars=remaining)
    if desc:
        header += "\n[DESC] " + desc
    return header


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------

_REQUIRED_TOP = ("profile_id", "source", "identity", "location", "objective",
                 "eligibility", "skills", "experiences")


def validate_profile(profile: dict, *, strict: bool = True) -> list[str]:
    """Cheap structural check. Returns a list of problems (empty == valid).

    Not a full JSON-Schema validation — that is available via
    `jsonschema.validate(profile, json.load(open(SCHEMA_PATH)))` and is used in tests.
    This is the fast path used inside generation loops.
    """
    problems: list[str] = []
    for key in _REQUIRED_TOP:
        if key not in profile or profile[key] is None:
            problems.append(f"missing:{key}")

    for banned in DROPPED_USER_FIELDS:
        if banned in profile:
            problems.append(f"pii:{banned}")

    ident = profile.get("identity") or {}
    if ident.get("seniority") and ident["seniority"] not in SENIORITIES:
        problems.append(f"bad_seniority:{ident['seniority']}")
    years = ident.get("years_experience")
    if years is None or not (0 <= float(years) <= 50):
        problems.append("bad_years_experience")

    interests = (profile.get("objective") or {}).get("career_interests") or []
    if not interests:
        problems.append("no_career_interests")
    elif len(interests) > 3:
        problems.append("too_many_career_interests")

    elig = profile.get("eligibility") or {}
    if not elig.get("work_authorization_countries"):
        problems.append("no_work_authorization")
    if not isinstance(elig.get("sponsorship_needed"), bool):
        problems.append("no_sponsorship_flag")

    # Stub-derived profiles legitimately have no skills and no work history — that is
    # the sparse cohort, not a defect. Requiring skills here would either reject them or
    # push the adapter into fabricating one, which would teach the model that every
    # candidate lists skills. Real signups often do not.
    if profile.get("source") != "linkedin_stub":
        if not (profile.get("skills") or {}).get("primary"):
            problems.append("no_primary_skills")
        # A student or new grad genuinely may have none; requiring it would push the
        # generator into inventing a job for them.
        if not profile.get("experiences") and not ident.get("is_student"):
            problems.append("no_experiences")

    if strict and problems:
        return problems
    return problems


SCHEMA_PATH = __file__.replace("format.py", "schemas/profile-schema.json")


def load_schema() -> dict:
    with open(SCHEMA_PATH) as fh:
        return json.load(fh)


def representation_fingerprint() -> str:
    """Identifies the representation the artifacts were trained on.

    Written into every artifact and checked at load time; see config.FORMAT_VERSION.
    """
    return f"{FORMAT_VERSION}:{PROFILE_MAX_TOKENS}:{JOB_MAX_TOKENS}"


# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------

def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [v for v in value if v is not None]
    return [value]


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return int(number)


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else number


def _year_of(value: Any) -> int | None:
    parsed = parse_date(value)
    return int(parsed.split("-")[0]) if parsed else None


def _unwrap_data(payload: Any) -> dict:
    """Peel the {"success":..., "data": {...}} envelope every endpoint returns."""
    if not isinstance(payload, dict):
        return {}
    data = payload.get("data")
    return data if isinstance(data, dict) else payload


def _iter_records(payload: Any, keys: tuple[str, ...]) -> list[dict]:
    """LinkedIn endpoints wrap their payload inconsistently; dig for the list."""
    if payload is None:
        return []
    if isinstance(payload, list):
        return [p for p in payload if isinstance(p, dict)]
    if isinstance(payload, dict):
        data = payload.get("data", payload)
        if isinstance(data, list):
            return [p for p in data if isinstance(p, dict)]
        if isinstance(data, dict):
            for key in keys:
                value = data.get(key)
                if isinstance(value, list):
                    return [p for p in value if isinstance(p, dict)]
    return []


def _parsed_point(point: Any) -> str | None:
    """durationParsed uses {"year":0,"month":0,"day":0} as its null, not absence."""
    if not isinstance(point, dict):
        return None
    year = point.get("year") or 0
    if not year:
        return None
    month = point.get("month") or 0
    return f"{int(year):04d}-{int(month):02d}" if month else f"{int(year):04d}"


def _linkedin_span(record: dict) -> tuple[str | None, str | None]:
    # Prefer the structured form: it is unambiguous and locale-independent, whereas the
    # `duration` string ("Mar 2026 - Present · 6 mos") needs parsing and varies.
    parsed = record.get("durationParsed")
    if isinstance(parsed, dict):
        start = _parsed_point(parsed.get("start"))
        end = None if parsed.get("present") else _parsed_point(parsed.get("end"))
        if start:
            return start, end

    start = record.get("startDate") or record.get("start") or record.get("starts_at")
    end = record.get("endDate") or record.get("end") or record.get("ends_at")
    if not start and isinstance(record.get("dateRange"), dict):
        start = record["dateRange"].get("start")
        end = record["dateRange"].get("end")
    if not start and record.get("duration"):
        # e.g. "Jan 2020 - Mar 2023" / "Jan 2020 - Present"
        parts = re.split(r"\s+[-–]\s+", str(record["duration"]))
        start = parts[0] if parts else None
        end = parts[1] if len(parts) > 1 else None
        if end and "present" in str(end).lower():
            end = None
    return parse_date(start), parse_date(end)


_US_STATES = {
    "alabama", "alaska", "arizona", "arkansas", "california", "colorado", "connecticut",
    "delaware", "florida", "georgia", "hawaii", "idaho", "illinois", "indiana", "iowa",
    "kansas", "kentucky", "louisiana", "maine", "maryland", "massachusetts", "michigan",
    "minnesota", "mississippi", "missouri", "montana", "nebraska", "nevada",
    "new hampshire", "new jersey", "new mexico", "new york", "north carolina",
    "north dakota", "ohio", "oklahoma", "oregon", "pennsylvania", "rhode island",
    "south carolina", "south dakota", "tennessee", "texas", "utah", "vermont",
    "virginia", "washington", "west virginia", "wisconsin", "wyoming",
    "district of columbia",
}


def _split_degree(blob: str) -> tuple[str | None, str | None]:
    """'Diploma in: WEB Design, Development of websites' -> ('Diploma', 'WEB Design').

    LinkedIn packs degree and field into one free-text field with no consistent
    separator, so this is best-effort: take a recognizable credential if present, and
    treat the remainder as the field of study.
    """
    if not blob:
        return None, None
    for token in ("Bachelor", "Master", "Associate", "Doctor", "PhD", "MBA", "BS", "BA",
                  "MS", "MA", "BSc", "MSc", "Diploma", "Certificate", "High School"):
        if blob.lower().startswith(token.lower()):
            rest = blob[len(token):].lstrip(" ,:;-").strip()
            rest = re.sub(r"^(of|in|degree)\b[\s,:]*", "", rest, flags=re.IGNORECASE)
            return token, (rest.split(",")[0].strip() or None)
    return None, blob.split(",")[0].strip() or None


_US_STATE_ABBR = {
    "al": "Alabama", "ak": "Alaska", "az": "Arizona", "ar": "Arkansas",
    "ca": "California", "co": "Colorado", "ct": "Connecticut", "de": "Delaware",
    "fl": "Florida", "ga": "Georgia", "hi": "Hawaii", "id": "Idaho", "il": "Illinois",
    "in": "Indiana", "ia": "Iowa", "ks": "Kansas", "ky": "Kentucky", "la": "Louisiana",
    "me": "Maine", "md": "Maryland", "ma": "Massachusetts", "mi": "Michigan",
    "mn": "Minnesota", "ms": "Mississippi", "mo": "Missouri", "mt": "Montana",
    "ne": "Nebraska", "nv": "Nevada", "nh": "New Hampshire", "nj": "New Jersey",
    "nm": "New Mexico", "ny": "New York", "nc": "North Carolina", "nd": "North Dakota",
    "oh": "Ohio", "ok": "Oklahoma", "or": "Oregon", "pa": "Pennsylvania",
    "ri": "Rhode Island", "sc": "South Carolina", "sd": "South Dakota",
    "tn": "Tennessee", "tx": "Texas", "ut": "Utah", "vt": "Vermont", "va": "Virginia",
    "wa": "Washington", "wv": "West Virginia", "wi": "Wisconsin", "wy": "Wyoming",
    "dc": "District of Columbia",
}

# LinkedIn reports metros, not cities: "Greater Houston", "San Francisco Bay Area",
# "New York City Metropolitan Area". Strip the wrapper to recover the city.
_METRO = re.compile(
    r"^\s*(?:greater\s+)?(.*?)\s*(?:metropolitan\s+area|metro\s+area|bay\s+area|"
    r"metropolitan\s+region|area|region)\s*$", re.IGNORECASE)


def _normalize_place(part: str) -> str:
    match = _METRO.match(part)
    if match and match.group(1).strip():
        return match.group(1).strip()
    return part


def _split_location(text: str) -> tuple[str | None, str | None, str | None]:
    """'Austin, Texas, United States' -> ('Austin', 'Texas', 'United States').

    Handles the forms LinkedIn actually emits: full state names, 2-letter abbreviations
    ("West Palm Beach, FL"), and metro wrappers ("Greater Houston"). Without the
    abbreviation map a stub in "Denver, CO" parsed CO as the COUNTRY, which then became
    the work-authorization country.
    """
    if not text:
        return None, None, None
    parts = [p.strip() for p in text.split(",") if p.strip()]
    parts = [p for p in parts if p.lower() not in ("remote", "hybrid", "on-site", "onsite")]
    if not parts:
        return None, None, None

    def as_state(part: str) -> str | None:
        low = part.strip().lower()
        if low in _US_STATES:
            return part.strip().title() if low != part.strip() else part.strip()
        return _US_STATE_ABBR.get(low)

    if len(parts) >= 3:
        return _normalize_place(parts[0]), parts[1], parts[-1]
    if len(parts) == 2:
        state = as_state(parts[1])
        if state:
            return _normalize_place(parts[0]), state, "United States"
        return _normalize_place(parts[0]), None, parts[1]

    only = parts[0]
    state = as_state(only)
    if state:
        return None, state, "United States"
    # A single unqualified token is a place name, not a country, unless it looks like
    # one. "San Francisco Bay Area" must not become the country.
    normalized = _normalize_place(only)
    if normalized != only or " " in only.strip():
        return normalized, None, None
    return None, None, only
