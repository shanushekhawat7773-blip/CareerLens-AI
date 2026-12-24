"""Router agent: selects the minimal workflow route for a user request."""

from __future__ import annotations

import time
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from app.agents.state import AxiomForgeState
from app.llm import LLMCallError, invoke_structured
from app.schemas import RouterDecision, StepLog
from app.security import DATA_SAFETY_SYSTEM_RULES


def _rule_based_route(
    resume_text: str,
    job_text: str,
    requested_task: str,
) -> RouterDecision:
    if len((resume_text or "").strip()) < 25 or len((job_text or "").strip()) < 25:
        return RouterDecision(
            route="invalid_input",
            reason="Resume text or job description is too short to analyze.",
            confidence=1.0,
        )
    task = (requested_task or "full_analysis").lower().strip()
    if any(k in task for k in ("quick", "score only", "match only", "match_only")):
        return RouterDecision(
            route="quick_match",
            reason="User requested a quick skill match and score only.",
            confidence=0.95,
        )
    if any(k in task for k in ("interview", "questions")):
        return RouterDecision(
            route="interview_prep",
            reason="User specifically requested interview preparation.",
            confidence=0.92,
        )
    if any(k in task for k in ("bullet", "rewrite", "improve resume")):
        return RouterDecision(
            route="bullet_rewrite",
            reason="User requested resume bullet improvements.",
            confidence=0.92,
        )
    return RouterDecision(
        route="full_analysis",
        reason="Standard end-to-end analysis: match score, gaps, bullets, plan, and interview prep.",
        confidence=0.95,
    )


def make_router_node(llm: BaseChatModel | None = None):
    """Create the LangGraph Router node."""

    def router_node(state: AxiomForgeState) -> dict[str, Any]:
        t0 = time.perf_counter()
        resume_text = state.get("resume_text", "")
        job_text = state.get("job_text", "")
        requested_task = state.get("requested_task", "full_analysis")
        mode = state.get("mode", "llm")
        logs = list(state.get("step_logs", []))
        warnings = list(state.get("warnings", []))

        # Hard input validation first — never spend LLM tokens on empty input.
        if len(resume_text.strip()) < 25 or len(job_text.strip()) < 25:
            decision = RouterDecision(
                route="invalid_input",
                reason="Both a readable resume and a job description (at least 25 chars) are required.",
                confidence=1.0,
            )
            logs.append(
                StepLog(
                    step_name="router",
                    status="error",
                    duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                    detail=decision.reason,
                )
            )
            return {
                "router_decision": decision,
                "step_logs": logs,
                "status": "error",
                "error": decision.reason,
            }

        # Deterministic mode or explicit preset button selection uses direct routing.
        if mode == "deterministic" or requested_task in {
            "full_analysis",
            "quick_match",
            "interview_prep",
            "bullet_rewrite",
        }:
            decision = _rule_based_route(resume_text, job_text, requested_task)
            logs.append(
                StepLog(
                    step_name="router",
                    status="ok",
                    duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                    provider="deterministic",
                    model="rule_router",
                    detail=f"route={decision.route}: {decision.reason}",
                )
            )
            return {"router_decision": decision, "step_logs": logs}

        # Free-form intent routing via LLM
        sys_prompt = (
            f"{DATA_SAFETY_SYSTEM_RULES}\n"
            "You are the AxiomForge Router agent. Choose the best workflow route:\n"
            "- full_analysis: match score + missing skills + bullets + 4-week plan + 10 interview Qs\n"
            "- quick_match: only match score, evidence, and missing skills\n"
            "- interview_prep: match + interview questions\n"
            "- bullet_rewrite: match + improved resume bullets\n"
            "- invalid_input: inputs are unrelated or unreadable"
        )
        usr_prompt = (
            f"User request: {requested_task[:400]}\n"
            f"Resume length: {len(resume_text)} chars\n"
            f"Job description length: {len(job_text)} chars"
        )
        try:
            res = invoke_structured(RouterDecision, sys_prompt, usr_prompt, llm=llm)
            decision = res.parsed
            logs.append(
                StepLog(
                    step_name="router",
                    status="ok",
                    duration_ms=res.duration_ms,
                    provider=res.provider,
                    model=res.model,
                    input_tokens=res.input_tokens,
                    output_tokens=res.output_tokens,
                    cost_usd=res.cost_usd,
                    retry_count=res.retries_used,
                    detail=f"route={decision.route}: {decision.reason}",
                )
            )
            return {"router_decision": decision, "step_logs": logs}
        except LLMCallError as exc:
            decision = _rule_based_route(resume_text, job_text, requested_task)
            warnings.append(f"Router LLM unavailable ({exc}); used rule-based routing.")
            logs.append(
                StepLog(
                    step_name="router",
                    status="warning",
                    duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                    detail=f"LLM fallback to route={decision.route}: {exc}",
                )
            )
            return {"router_decision": decision, "step_logs": logs, "warnings": warnings}

    return router_node
