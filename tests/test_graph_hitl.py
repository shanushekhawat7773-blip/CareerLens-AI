"""Unit tests for LangGraph workflow, Reviewer retry bound (<=2), and HITL interrupt/resume."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langgraph.types import Command

from app.graph import build_axiomforge_graph
from app.rag import CareerRAGStore
from app.schemas import BulletSuggestion, CoachOutput, RouterDecision
from app.storage import load_approved_bullets


class _HallucinatingFakeLLM:
    """Test double that ALWAYS invents a fake metric & skill to verify Reviewer <=2 retries."""

    def __init__(self) -> None:
        self.coach_calls = 0

    def with_structured_output(self, schema: Any, include_raw: bool = True):
        outer = self

        class _Runnable:
            def invoke(self, _messages: Any) -> Any:
                if schema is CoachOutput:
                    outer.coach_calls += 1
                    parsed = CoachOutput(
                        bullet_suggestions=[
                            BulletSuggestion(
                                id="bad1",
                                original_bullet="Worked on a personal expense analyzer that imports CSV bank statements and summarizes monthly categories.",
                                suggested_bullet="Scaled Kubernetes clusters by 999% to import CSV bank statements.",
                                rationale="Hallucinated test double",
                            )
                        ]
                    )
                    return {"parsed": parsed, "raw": None, "parsing_error": None}
                if schema is RouterDecision:
                    return {
                        "parsed": RouterDecision(route="full_analysis", reason="test"),
                        "raw": None,
                        "parsing_error": None,
                    }
                # Return empty valid instance for parser enrichment schemas
                return {"parsed": schema(), "raw": None, "parsing_error": None}

        return _Runnable()


def test_hitl_saves_only_after_explicit_approval(
    tmp_path: Path,
    sample_resume_text: str,
    sample_jd_text: str,
    memory_rag: CareerRAGStore,
) -> None:
    bullets_file = tmp_path / "approved.json"
    graph = build_axiomforge_graph(rag_store=memory_rag, bullets_path=str(bullets_file))
    config = {"configurable": {"thread_id": "hitl_test_1"}}

    # Step 1: Run graph — must PAUSE at approval_gate before saving anything
    paused = graph.invoke(
        {
            "run_id": "hitl_test_1",
            "mode": "deterministic",
            "requested_task": "full_analysis",
            "max_review_retries": 2,
            "review_retries": 0,
            "resume_text": sample_resume_text,
            "job_text": sample_jd_text,
            "security_flags": [],
            "step_logs": [],
            "warnings": [],
        },
        config=config,
    )
    assert "__interrupt__" in paused
    assert not bullets_file.exists(), "Bullets must NOT be saved before human approval!"
    assert len(paused["coach_output"].learning_plan) == 4
    assert len(paused["coach_output"].interview_questions) == 10
    pending = paused["pending_bullets"]
    assert len(pending) >= 2

    # Step 2: Approve ONLY the first bullet (with edit) and reject the rest
    decisions = [
        {
            "bullet_id": pending[0].id,
            "action": "approve",
            "edited_text": f"[HUMAN EDITED] {pending[0].original_bullet}",
        },
        *[{"bullet_id": b.id, "action": "reject"} for b in pending[1:]],
    ]
    done = graph.invoke(Command(resume=decisions), config=config)
    assert done["status"] == "completed"
    saved = load_approved_bullets(bullets_file)
    assert len(saved) == 1
    assert saved[0].bullet_id == pending[0].id
    assert saved[0].approved_bullet.startswith("[HUMAN EDITED]")


def test_reviewer_enforces_max_two_retries_and_drops_bad_bullets(
    tmp_path: Path,
    sample_resume_text: str,
    sample_jd_text: str,
    memory_rag: CareerRAGStore,
) -> None:
    fake_llm = _HallucinatingFakeLLM()
    bullets_file = tmp_path / "approved_retries.json"
    graph = build_axiomforge_graph(
        llm=fake_llm,
        rag_store=memory_rag,
        bullets_path=str(bullets_file),
    )
    config = {"configurable": {"thread_id": "retry_test_1"}}
    result = graph.invoke(
        {
            "run_id": "retry_test_1",
            "mode": "llm",
            "requested_task": "full_analysis",
            "max_review_retries": 2,
            "review_retries": 0,
            "resume_text": sample_resume_text,
            "job_text": sample_jd_text,
            "security_flags": [],
            "step_logs": [],
            "warnings": [],
        },
        config=config,
    )
    # Initial call + at most 2 retries = 3 Coach calls total
    assert fake_llm.coach_calls == 3
    assert result["review_retries"] == 2
    # Hallucinated bullet MUST have been dropped so it never reaches approval/saving
    assert result["pending_bullets"] == []
    assert result["saved_bullets"] == []
    assert any("dropped" in w.lower() for w in result["warnings"])
