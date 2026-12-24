"""Human-in-the-Loop approval gate using LangGraph interrupt() + Command(resume=...)."""

from __future__ import annotations

import time
from typing import Any

from langgraph.types import interrupt

from app.agents.state import AxiomForgeState
from app.schemas import ApprovedBulletRecord, BulletSuggestion, StepLog
from app.storage import save_approved_bullets


def make_approval_node(bullets_path: str | None = None):
    """Create the approval_gate node that pauses for human approval before saving edits."""

    def approval_node(state: AxiomForgeState) -> dict[str, Any]:
        t0 = time.perf_counter()
        pending: list[BulletSuggestion] = list(state.get("pending_bullets", []))
        logs = list(state.get("step_logs", []))

        # Skip interrupt only when explicitly configured (e.g., quick_match or batch eval).
        if state.get("auto_skip_approval") or not pending:
            logs.append(
                StepLog(
                    step_name="approval_gate",
                    status="ok",
                    duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                    detail="No pending bullets or approval skipped for read-only route.",
                )
            )
            return {
                "status": "completed",
                "saved_bullets": [],
                "step_logs": logs,
            }

        # Pause graph execution and surface suggested bullets to the human reviewer.
        # IMPORTANT: Nothing is persisted to disk until this interrupt resumes with approvals!
        human_payload = interrupt(
            {
                "question": "Approve, edit, or reject each suggested resume bullet before saving.",
                "run_id": state.get("run_id", ""),
                "pending_bullets": [b.model_dump() for b in pending],
            }
        )

        # Resume path: validate and persist ONLY explicitly approved bullets.
        decisions = human_payload if isinstance(human_payload, list) else []
        by_id = {b.id: b for b in pending}
        resume_profile = state.get("resume_profile")
        job_profile = state.get("job_profile")
        run_id = state.get("run_id", "unknown")

        to_save: list[ApprovedBulletRecord] = []
        for dec in decisions:
            if not isinstance(dec, dict):
                continue
            if str(dec.get("action", "")).lower() != "approve":
                continue
            bid = str(dec.get("bullet_id", ""))
            bullet = by_id.get(bid)
            if bullet is None:
                continue
            edited = dec.get("edited_text")
            final_text = (
                edited.strip()
                if isinstance(edited, str) and edited.strip()
                else bullet.suggested_bullet
            )
            to_save.append(
                ApprovedBulletRecord(
                    run_id=run_id,
                    candidate_name=resume_profile.candidate_name if resume_profile else "",
                    job_title=job_profile.title if job_profile else "",
                    original_bullet=bullet.original_bullet,
                    approved_bullet=final_text,
                    bullet_id=bid,
                )
            )

        saved = save_approved_bullets(to_save, path=bullets_path) if to_save else []
        logs.append(
            StepLog(
                step_name="approval_gate",
                status="ok",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                detail=f"Human approved and saved {len(saved)} of {len(pending)} bullet(s).",
            )
        )
        return {
            "approval_decisions": decisions,
            "saved_bullets": saved,
            "status": "completed",
            "step_logs": logs,
        }

    return approval_node
