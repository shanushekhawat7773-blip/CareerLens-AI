"""LangGraph state definition for the AxiomForge workflow."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from app.schemas import (
    ApprovedBulletRecord,
    BulletSuggestion,
    CoachOutput,
    JobProfile,
    MatchReport,
    ResumeProfile,
    ReviewReport,
    RouterDecision,
    SecurityFlag,
    StepLog,
)


class AxiomForgeState(TypedDict, total=False):
    # Identifiers & execution control
    run_id: str
    mode: Literal["llm", "deterministic"]
    requested_task: str
    max_review_retries: int
    review_retries: int
    auto_skip_approval: bool

    # Raw untrusted inputs
    resume_text: str
    job_text: str

    # Telemetry & safety
    security_flags: list[SecurityFlag]
    step_logs: list[StepLog]
    warnings: list[str]
    error: str | None

    # Agent outputs
    router_decision: RouterDecision
    resume_profile: ResumeProfile
    job_profile: JobProfile
    match_report: MatchReport
    coach_output: CoachOutput
    review_report: ReviewReport
    reviewer_feedback: str

    # Human-in-the-loop approval
    pending_bullets: list[BulletSuggestion]
    approval_decisions: list[dict[str, Any]]
    saved_bullets: list[ApprovedBulletRecord]
    status: Literal["running", "awaiting_approval", "completed", "error"]
