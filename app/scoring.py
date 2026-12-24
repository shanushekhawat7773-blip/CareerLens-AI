"""Pure Python deterministic match scoring engine.

Scoring Formula (Documented & Auditable — never LLM-guessed):
-------------------------------------------------------------
    REQUIRED_WEIGHT  = 0.75   (75% of total score)
    PREFERRED_WEIGHT = 0.25   (25% of total score)

    Skill Credit:
        matched (exact or alias verified in a resume line)   -> 1.0
        partial (related/semantic verified resume evidence)  -> 0.5
        missing (no verified evidence in resume)             -> 0.0

    Category Scores:
        required_ratio  = sum(credit for s in required)  / len(required)
        preferred_ratio = sum(credit for s in preferred) / len(preferred)

    Reweighting Edge Cases:
        - If preferred list is empty -> required_weight = 1.0, preferred_weight = 0.0
        - If required list is empty  -> required_weight = 0.0, preferred_weight = 1.0
        - If both lists are empty    -> match_score = 0.0

    Final Match Score (0-100):
        match_score = round(100 * (w_req * required_ratio + w_pref * preferred_ratio), 1)
"""

from __future__ import annotations

from app.schemas import MatchStatus, ScoreBreakdown, SkillMatchResult

REQUIRED_WEIGHT = 0.75
PREFERRED_WEIGHT = 0.25

CREDIT_BY_STATUS: dict[MatchStatus, float] = {
    "matched": 1.0,
    "partial": 0.5,
    "missing": 0.0,
}

FORMULA_DOCUMENTATION = (
    "match_score = 100 * (w_req * required_ratio + w_pref * preferred_ratio), "
    "where default w_req=0.75, w_pref=0.25 (reweighted to 1.0/0.0 if a category is empty), "
    "and skill credit is 1.0 (matched), 0.5 (partial), or 0.0 (missing)."
)


def compute_score_breakdown(skill_matches: list[SkillMatchResult]) -> ScoreBreakdown:
    """Compute a deterministic 0-100 match score from verified skill matches."""
    required = [m for m in skill_matches if m.category == "required"]
    preferred = [m for m in skill_matches if m.category == "preferred"]

    req_total = len(required)
    pref_total = len(preferred)

    req_matched = sum(1 for m in required if m.status == "matched")
    req_partial = sum(1 for m in required if m.status == "partial")
    req_missing = sum(1 for m in required if m.status == "missing")

    pref_matched = sum(1 for m in preferred if m.status == "matched")
    pref_partial = sum(1 for m in preferred if m.status == "partial")
    pref_missing = sum(1 for m in preferred if m.status == "missing")

    if req_total == 0 and pref_total == 0:
        return ScoreBreakdown(
            match_score=0.0,
            required_score_pct=0.0,
            preferred_score_pct=0.0,
            required_weight=0.0,
            preferred_weight=0.0,
            formula_description=FORMULA_DOCUMENTATION,
        )

    if req_total > 0 and pref_total > 0:
        w_req, w_pref = REQUIRED_WEIGHT, PREFERRED_WEIGHT
    elif req_total > 0:
        w_req, w_pref = 1.0, 0.0
    else:
        w_req, w_pref = 0.0, 1.0

    req_ratio = (
        sum(CREDIT_BY_STATUS[m.status] for m in required) / req_total
        if req_total > 0
        else 0.0
    )
    pref_ratio = (
        sum(CREDIT_BY_STATUS[m.status] for m in preferred) / pref_total
        if pref_total > 0
        else 0.0
    )

    final_score = round(100.0 * (w_req * req_ratio + w_pref * pref_ratio), 1)
    final_score = max(0.0, min(100.0, final_score))

    return ScoreBreakdown(
        match_score=final_score,
        required_score_pct=round(req_ratio * 100.0, 1),
        preferred_score_pct=round(pref_ratio * 100.0, 1),
        required_weight=w_req,
        preferred_weight=w_pref,
        required_total=req_total,
        required_matched=req_matched,
        required_partial=req_partial,
        required_missing=req_missing,
        preferred_total=pref_total,
        preferred_matched=pref_matched,
        preferred_partial=pref_partial,
        preferred_missing=pref_missing,
        formula_description=FORMULA_DOCUMENTATION,
    )
