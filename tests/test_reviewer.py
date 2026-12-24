"""Unit tests for the Reviewer grounding guard."""

from __future__ import annotations

from app.agents.parser import parse_resume_deterministic
from app.agents.reviewer import audit_bullet_grounding, review_outputs
from app.schemas import BulletSuggestion, CoachOutput, EvidenceQuote, MatchReport, ScoreBreakdown, SkillMatchResult


def test_reviewer_rejects_invented_metric(sample_resume_text: str) -> None:
    resume = parse_resume_deterministic(sample_resume_text)
    bad = BulletSuggestion(
        id="b1",
        original_bullet="Built REST APIs with FastAPI and PostgreSQL to serve weekly report exports for 3 internal teams.",
        suggested_bullet="Built REST APIs with FastAPI and PostgreSQL, boosting revenue by 350% for 3 internal teams.",
        rationale="test",
    )
    issues = audit_bullet_grounding(bad, resume.raw_text, resume.skills)
    assert any(i.issue_type == "invented_metric" and "350" in i.flagged_value for i in issues)


def test_reviewer_rejects_unsupported_skill(sample_resume_text: str) -> None:
    resume = parse_resume_deterministic(sample_resume_text)
    bad = BulletSuggestion(
        id="b2",
        original_bullet="Built REST APIs with FastAPI and PostgreSQL to serve weekly report exports for 3 internal teams.",
        suggested_bullet="Built REST APIs with FastAPI, Kubernetes, and Kafka for 3 internal teams.",
        rationale="test",
    )
    issues = audit_bullet_grounding(bad, resume.raw_text, resume.skills)
    flagged = {i.flagged_value for i in issues if i.issue_type == "unsupported_skill"}
    assert "Kubernetes" in flagged
    assert "Apache Kafka" in flagged


def test_reviewer_accepts_grounded_rewrite(sample_resume_text: str) -> None:
    resume = parse_resume_deterministic(sample_resume_text)
    good = BulletSuggestion(
        id="b3",
        original_bullet="Built REST APIs with FastAPI and PostgreSQL to serve weekly report exports for 3 internal teams.",
        suggested_bullet="Engineered FastAPI and PostgreSQL REST APIs serving weekly report exports to 3 internal teams.",
        rationale="Stronger verb, identical facts.",
    )
    issues = audit_bullet_grounding(good, resume.raw_text, resume.skills)
    assert issues == []


def test_reviewer_flags_fabricated_evidence_quote(sample_resume_text: str) -> None:
    resume = parse_resume_deterministic(sample_resume_text)
    fake_match = MatchReport(
        score_breakdown=ScoreBreakdown(
            match_score=100.0,
            required_score_pct=100.0,
            preferred_score_pct=100.0,
            required_weight=0.75,
            preferred_weight=0.25,
        ),
        skill_matches=[
            SkillMatchResult(
                skill="Kubernetes",
                category="required",
                status="matched",
                credit=1.0,
                evidence=[
                    EvidenceQuote(
                        line_number=1,
                        quote="Managed 50 Kubernetes clusters in production at NASA.",
                        similarity=0.99,
                        match_method="exact",
                    )
                ],
            )
        ],
    )
    report = review_outputs(resume, fake_match, CoachOutput())
    assert not report.approved
    assert any(i.issue_type == "ungrounded_quote" for i in report.issues)
