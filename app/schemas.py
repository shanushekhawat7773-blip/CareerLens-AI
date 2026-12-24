"""Pydantic v2 data models shared across agents, API, UI, and evaluation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


WorkflowRoute = Literal[
    "full_analysis",
    "quick_match",
    "interview_prep",
    "bullet_rewrite",
    "invalid_input",
]

MatchStatus = Literal["matched", "partial", "missing"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Routing & Logging
# ---------------------------------------------------------------------------

class RouterDecision(BaseModel):
    """Decision produced by the Router agent."""

    route: WorkflowRoute = Field(description="Selected workflow path.")
    reason: str = Field(description="Short rationale for selecting this route.")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class StepLog(BaseModel):
    """Telemetry record for a single agent step or LLM call."""

    step_name: str
    status: Literal["ok", "warning", "error", "retried"] = "ok"
    duration_ms: float = 0.0
    provider: str = "deterministic"
    model: str = "none"
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    retry_count: int = 0
    detail: str = ""
    timestamp: str = Field(default_factory=utc_now_iso)


# ---------------------------------------------------------------------------
# Security / Parsing
# ---------------------------------------------------------------------------

class SecurityFlag(BaseModel):
    """Records a detected prompt-injection attempt inside untrusted text."""

    source: Literal["resume", "job_description"]
    pattern: str
    excerpt: str


class ResumeLine(BaseModel):
    """Single numbered line from the resume text for exact citation."""

    line_number: int = Field(ge=1)
    text: str


class ResumeProfile(BaseModel):
    """Structured representation extracted strictly from the resume text."""

    candidate_name: str = ""
    email: str = ""
    education: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    experience_bullets: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    raw_lines: list[ResumeLine] = Field(default_factory=list)
    raw_text: str = ""


class JobProfile(BaseModel):
    """Structured representation extracted strictly from the job description."""

    title: str = ""
    company: str = ""
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    raw_text: str = ""


# ---------------------------------------------------------------------------
# Matching & Scoring
# ---------------------------------------------------------------------------

class EvidenceQuote(BaseModel):
    """Verified exact quote from the resume supporting a skill match."""

    line_number: int = Field(ge=1)
    quote: str
    similarity: float = Field(ge=0.0, le=1.0)
    match_method: Literal["exact", "alias", "semantic"]


class SkillMatchResult(BaseModel):
    """Match outcome for a single required or preferred job skill."""

    skill: str
    category: Literal["required", "preferred"]
    status: MatchStatus
    credit: float = Field(ge=0.0, le=1.0)
    evidence: list[EvidenceQuote] = Field(default_factory=list)


class ScoreBreakdown(BaseModel):
    """Deterministic Python-computed score breakdown."""

    match_score: float = Field(ge=0.0, le=100.0)
    required_score_pct: float = Field(ge=0.0, le=100.0)
    preferred_score_pct: float = Field(ge=0.0, le=100.0)
    required_weight: float = Field(ge=0.0, le=1.0)
    preferred_weight: float = Field(ge=0.0, le=1.0)
    required_total: int = 0
    required_matched: int = 0
    required_partial: int = 0
    required_missing: int = 0
    preferred_total: int = 0
    preferred_matched: int = 0
    preferred_partial: int = 0
    preferred_missing: int = 0
    formula_description: str = ""


class MatchReport(BaseModel):
    """Full output of the Matcher agent."""

    score_breakdown: ScoreBreakdown
    skill_matches: list[SkillMatchResult] = Field(default_factory=list)
    missing_required_skills: list[str] = Field(default_factory=list)
    missing_preferred_skills: list[str] = Field(default_factory=list)
    matched_skills: list[str] = Field(default_factory=list)
    partial_skills: list[str] = Field(default_factory=list)
    evidence_count: int = 0
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Coach & Reviewer
# ---------------------------------------------------------------------------

class BulletSuggestion(BaseModel):
    """Suggested rewrite of an existing resume bullet without inventing facts."""

    id: str
    original_bullet: str
    suggested_bullet: str
    rationale: str
    source_line_numbers: list[int] = Field(default_factory=list)
    grounded_skills: list[str] = Field(default_factory=list)


class LearningWeek(BaseModel):
    """One week of the 4-week learning plan."""

    week: int = Field(ge=1, le=4)
    focus_skills: list[str] = Field(default_factory=list)
    goals: list[str] = Field(default_factory=list)
    hands_on_project: str
    resources: list[str] = Field(default_factory=list)


class InterviewQuestion(BaseModel):
    """Targeted interview question grounded in the JD and resume."""

    index: int = Field(ge=1, le=10)
    category: Literal["technical", "project_deep_dive", "gap_probe", "behavioral"]
    question: str
    what_interviewer_checks: str
    prep_tip: str


class CoachOutput(BaseModel):
    """Artifacts generated by the Coach agent."""

    bullet_suggestions: list[BulletSuggestion] = Field(default_factory=list)
    learning_plan: list[LearningWeek] = Field(default_factory=list)
    interview_questions: list[InterviewQuestion] = Field(default_factory=list)


class ClaimIssue(BaseModel):
    """Specific unsupported claim flagged by the Reviewer agent."""

    item_type: Literal["bullet_suggestion", "learning_plan", "interview_question"]
    item_id: str
    issue_type: Literal[
        "invented_metric",
        "unsupported_skill",
        "ungrounded_quote",
        "unchanged_or_empty",
    ]
    flagged_value: str
    explanation: str


class ReviewReport(BaseModel):
    """Verification report from the Reviewer agent."""

    approved: bool
    issues: list[ClaimIssue] = Field(default_factory=list)
    checked_bullets: int = 0
    rejected_bullets: int = 0
    unsupported_claim_count: int = 0
    summary: str = ""


# ---------------------------------------------------------------------------
# Human-in-the-Loop Approval & Persistence
# ---------------------------------------------------------------------------

class BulletApprovalDecision(BaseModel):
    """User's approval decision for one suggested bullet."""

    bullet_id: str
    action: Literal["approve", "reject"]
    edited_text: str | None = None


class ApprovedBulletRecord(BaseModel):
    """Persisted record saved ONLY after explicit human approval."""

    run_id: str
    saved_at: str = Field(default_factory=utc_now_iso)
    candidate_name: str = ""
    job_title: str = ""
    original_bullet: str
    approved_bullet: str
    bullet_id: str


class ApprovalRequest(BaseModel):
    """API body for resuming a paused LangGraph run."""

    decisions: list[BulletApprovalDecision]


class AnalyzeResponse(BaseModel):
    """Unified API response for both paused-for-approval and completed runs."""

    run_id: str
    status: Literal["awaiting_approval", "completed", "error"]
    route: WorkflowRoute
    match_report: MatchReport | None = None
    coach_output: CoachOutput | None = None
    review_report: ReviewReport | None = None
    resume_profile: ResumeProfile | None = None
    job_profile: JobProfile | None = None
    pending_bullets: list[BulletSuggestion] = Field(default_factory=list)
    saved_bullets: list[ApprovedBulletRecord] = Field(default_factory=list)
    security_flags: list[SecurityFlag] = Field(default_factory=list)
    step_logs: list[StepLog] = Field(default_factory=list)
    total_duration_ms: float = 0.0
    total_cost_usd: float = 0.0
    review_retries: int = 0
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
