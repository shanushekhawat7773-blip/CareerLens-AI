"""Reviewer agent: rejects any claim, metric, skill, or quote not supported by the resume."""

from __future__ import annotations

import re
import time
from typing import Any

from app.agents.matcher import verify_quote_in_resume
from app.agents.state import AxiomForgeState
from app.schemas import (
    BulletSuggestion,
    ClaimIssue,
    CoachOutput,
    MatchReport,
    ResumeProfile,
    ReviewReport,
    StepLog,
)
from app.skills_catalog import extract_skills_from_text

# Detects numeric claims: percentages, multipliers, dollar amounts, counts, decimals, durations.
_METRIC_RE = re.compile(
    r"(?:\$\s?\d[\d,]*(?:\.\d+)?[kKmMbB]?)"
    r"|(?:\d[\d,]*(?:\.\d+)?\s*%)"
    r"|(?:\b\d+(?:\.\d+)?\s*[xX]\b)"
    r"|(?:\b\d[\d,]*(?:\.\d+)?\+?\b)"
)


def _normalize_number(token: str) -> str:
    return re.sub(r"[\s,$%+xX]", "", token).lower()


def extract_numeric_claims(text: str) -> list[str]:
    """Extract numeric tokens (metrics, counts, percentages, multipliers) from a string."""
    raw = _METRIC_RE.findall(text or "")
    return [tok.strip() for tok in raw if tok.strip()]


def audit_bullet_grounding(
    bullet: BulletSuggestion,
    resume_text: str,
    resume_skills: list[str],
) -> list[ClaimIssue]:
    """Verify a single suggested resume bullet strictly against source resume text."""
    issues: list[ClaimIssue] = []
    suggested = (bullet.suggested_bullet or "").strip()

    if not suggested:
        issues.append(
            ClaimIssue(
                item_type="bullet_suggestion",
                item_id=bullet.id,
                issue_type="unchanged_or_empty",
                flagged_value="",
                explanation="Suggested bullet is empty.",
            )
        )
        return issues

    # Check 1: Every numeric metric in suggested_bullet must exist in the resume text
    resume_nums = {_normalize_number(n) for n in extract_numeric_claims(resume_text)}
    orig_nums = {_normalize_number(n) for n in extract_numeric_claims(bullet.original_bullet)}
    allowed_nums = resume_nums | orig_nums
    # Also permit literal resume percentages/currencies check separately
    resume_low = resume_text.lower()
    for claim in extract_numeric_claims(suggested):
        norm = _normalize_number(claim)
        # Skip plain version markers already present like Python3, ES6, HTML5, CSS3 handled below
        if norm and norm not in allowed_nums:
            issues.append(
                ClaimIssue(
                    item_type="bullet_suggestion",
                    item_id=bullet.id,
                    issue_type="invented_metric",
                    flagged_value=claim,
                    explanation=(
                        f"Metric/number '{claim}' does not appear in the source resume "
                        "and was rejected as an unsupported claim."
                    ),
                )
            )
        elif "%" in claim and claim.replace(" ", "") not in resume_low.replace(" ", ""):
            issues.append(
                ClaimIssue(
                    item_type="bullet_suggestion",
                    item_id=bullet.id,
                    issue_type="invented_metric",
                    flagged_value=claim,
                    explanation=(
                        f"Percentage '{claim}' does not appear as a percentage in the source resume."
                    ),
                )
            )

    # Check 2: Every canonical technical skill claimed in suggested_bullet must exist in resume
    allowed_skills = {s.lower() for s in resume_skills} | {
        s.lower() for s in extract_skills_from_text(resume_text)
    }
    claimed_skills = extract_skills_from_text(suggested)
    for skill in claimed_skills:
        if skill.lower() not in allowed_skills:
            issues.append(
                ClaimIssue(
                    item_type="bullet_suggestion",
                    item_id=bullet.id,
                    issue_type="unsupported_skill",
                    flagged_value=skill,
                    explanation=(
                        f"Skill '{skill}' is not present anywhere in the candidate's resume "
                        "and cannot be added to a suggested bullet."
                    ),
                )
            )

    # Check 3: Original bullet reference should actually appear in resume text
    if bullet.original_bullet and not verify_quote_in_resume(bullet.original_bullet, resume_text):
        issues.append(
            ClaimIssue(
                item_type="bullet_suggestion",
                item_id=bullet.id,
                issue_type="ungrounded_quote",
                flagged_value=bullet.original_bullet[:100],
                explanation="The referenced original bullet was not found verbatim in the resume.",
            )
        )

    return issues


def review_outputs(
    resume_profile: ResumeProfile,
    match_report: MatchReport | None,
    coach_output: CoachOutput | None,
) -> ReviewReport:
    """Run full grounding audit over Matcher evidence quotes and Coach bullet suggestions."""
    issues: list[ClaimIssue] = []
    resume_text = resume_profile.raw_text
    resume_skills = resume_profile.skills

    # Audit Matcher evidence quotes
    if match_report is not None:
        for sm in match_report.skill_matches:
            for ev in sm.evidence:
                if not verify_quote_in_resume(ev.quote, resume_text):
                    issues.append(
                        ClaimIssue(
                            item_type="bullet_suggestion",
                            item_id=f"evidence:{sm.skill}",
                            issue_type="ungrounded_quote",
                            flagged_value=ev.quote[:100],
                            explanation=(
                                f"Evidence quote for skill '{sm.skill}' is not a literal "
                                "substring of the resume text."
                            ),
                        )
                    )

    # Audit Coach bullet suggestions
    rejected_ids: set[str] = set()
    checked_bullets = 0
    if coach_output is not None:
        for b in coach_output.bullet_suggestions:
            checked_bullets += 1
            b_issues = audit_bullet_grounding(b, resume_text, resume_skills)
            if b_issues:
                rejected_ids.add(b.id)
                issues.extend(b_issues)

    approved = len(issues) == 0
    summary = (
        f"All {checked_bullets} suggested bullet(s) and all evidence quotes are grounded in the resume."
        if approved
        else (
            f"Rejected {len(rejected_ids)} of {checked_bullets} bullet(s) due to "
            f"{len(issues)} unsupported claim(s)."
        )
    )
    return ReviewReport(
        approved=approved,
        issues=issues,
        checked_bullets=checked_bullets,
        rejected_bullets=len(rejected_ids),
        unsupported_claim_count=len(issues),
        summary=summary,
    )


def reviewer_node(state: AxiomForgeState) -> dict[str, Any]:
    """LangGraph Reviewer node. Tracks retry count and enforces <= max_review_retries."""
    t0 = time.perf_counter()
    resume_profile: ResumeProfile = state["resume_profile"]
    match_report: MatchReport | None = state.get("match_report")
    coach_output: CoachOutput | None = state.get("coach_output")
    retries = int(state.get("review_retries", 0))
    max_retries = min(2, int(state.get("max_review_retries", 2)))
    logs = list(state.get("step_logs", []))
    warnings = list(state.get("warnings", []))

    report = review_outputs(resume_profile, match_report, coach_output)

    feedback = ""
    next_retries = retries
    pending_bullets: list[BulletSuggestion] = []

    if report.approved:
        pending_bullets = list(coach_output.bullet_suggestions) if coach_output else []
    elif retries < max_retries:
        # Request a revision from Coach within the bounded retry budget
        next_retries = retries + 1
        feedback = "\n".join(
            f"- Bullet {i.item_id} [{i.issue_type}]: {i.explanation}"
            for i in report.issues[:10]
        )
    else:
        # Retry budget exhausted: filter out rejected bullets so NO unsupported claim passes through
        flagged_ids = {i.item_id for i in report.issues if i.item_type == "bullet_suggestion"}
        if coach_output is not None:
            pending_bullets = [
                b for b in coach_output.bullet_suggestions if b.id not in flagged_ids
            ]
        warnings.append(
            f"Reviewer reached max retry limit ({max_retries}); dropped "
            f"{len(flagged_ids)} bullet(s) containing unsupported claims."
        )

    logs.append(
        StepLog(
            step_name="reviewer",
            status="ok" if report.approved else "warning",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            provider="deterministic",
            model="grounding_verifier",
            retry_count=next_retries,
            detail=report.summary,
        )
    )
    return {
        "review_report": report,
        "reviewer_feedback": feedback,
        "review_retries": next_retries,
        "pending_bullets": pending_bullets,
        "step_logs": logs,
        "warnings": warnings,
    }
