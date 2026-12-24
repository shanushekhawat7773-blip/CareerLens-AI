"""FastAPI backend for AxiomForge: Multi-Agent Career Intelligence Platform."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app import __version__
from app.config import get_settings
from app.graph import build_axiomforge_graph
from app.llm import active_model_name
from app.pdf_parser import PDFValidationError, extract_text_from_pdf
from app.schemas import AnalyzeResponse, ApprovalRequest, StepLog
from app.storage import append_run_log, load_approved_bullets, read_run_logs

# Shared in-memory checkpointer for pausing/resuming HITL workflows.
_CHECKPOINTER = InMemorySaver()
_GRAPH = build_axiomforge_graph(checkpointer=_CHECKPOINTER)


def get_graph():
    """Return compiled LangGraph instance (overridable in tests)."""
    return _GRAPH


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_settings().ensure_data_dirs()
    yield


app = FastAPI(
    title="AxiomForge API",
    description="Multi-Agent Career Intelligence Platform powered by LangGraph, ChromaDB, and FastAPI.",
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _format_response(run_id: str, raw_result: dict[str, Any]) -> AnalyzeResponse:
    """Convert raw LangGraph state (+ optional interrupt marker) to AnalyzeResponse."""
    step_logs: list[StepLog] = list(raw_result.get("step_logs", []))
    total_ms = round(sum(s.duration_ms for s in step_logs), 2)
    total_cost = round(sum(s.cost_usd for s in step_logs), 6)
    router_dec = raw_result.get("router_decision")
    route = router_dec.route if router_dec else "full_analysis"

    # Detect LangGraph interrupt payload (means execution paused at approval_gate)
    interrupts = raw_result.get("__interrupt__")
    if interrupts:
        first_int = interrupts[0]
        payload = getattr(first_int, "value", first_int)
        pending_raw = payload.get("pending_bullets", []) if isinstance(payload, dict) else []
        pending = raw_result.get("pending_bullets", [])
        if not pending and pending_raw:
            from app.schemas import BulletSuggestion

            pending = [BulletSuggestion.model_validate(b) for b in pending_raw]
        return AnalyzeResponse(
            run_id=run_id,
            status="awaiting_approval",
            route=route,
            match_report=raw_result.get("match_report"),
            coach_output=raw_result.get("coach_output"),
            review_report=raw_result.get("review_report"),
            resume_profile=raw_result.get("resume_profile"),
            job_profile=raw_result.get("job_profile"),
            pending_bullets=pending,
            saved_bullets=[],
            security_flags=raw_result.get("security_flags", []),
            step_logs=step_logs,
            total_duration_ms=total_ms,
            total_cost_usd=total_cost,
            review_retries=int(raw_result.get("review_retries", 0)),
            warnings=raw_result.get("warnings", []),
            error=raw_result.get("error"),
        )

    status = "error" if raw_result.get("error") else "completed"
    return AnalyzeResponse(
        run_id=run_id,
        status=status,  # type: ignore[arg-type]
        route=route,
        match_report=raw_result.get("match_report"),
        coach_output=raw_result.get("coach_output"),
        review_report=raw_result.get("review_report"),
        resume_profile=raw_result.get("resume_profile"),
        job_profile=raw_result.get("job_profile"),
        pending_bullets=[],
        saved_bullets=raw_result.get("saved_bullets", []),
        security_flags=raw_result.get("security_flags", []),
        step_logs=step_logs,
        total_duration_ms=total_ms,
        total_cost_usd=total_cost,
        review_retries=int(raw_result.get("review_retries", 0)),
        warnings=raw_result.get("warnings", []),
        error=raw_result.get("error"),
    )


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Report API status and active LLM / RAG configuration (no secrets)."""
    from app.rag import detect_vector_backend_capability

    settings = get_settings()
    provider, model = active_model_name(settings)
    vec_backend, vec_reason = detect_vector_backend_capability()
    return {
        "status": "ok",
        "version": __version__,
        "llm_provider": provider,
        "llm_model": model,
        "vector_backend": vec_backend,
        "vector_backend_note": vec_reason,
        "embedding_backend": settings.embedding_backend,
        "max_review_retries": settings.max_review_retries,
    }


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_resume(
    resume_pdf: UploadFile = File(..., description="Resume file in PDF format."),
    job_description: str = Form(..., description="Pasted internship description text."),
    requested_task: str = Form("full_analysis"),
    mode: str = Form("llm"),
) -> AnalyzeResponse:
    """Parse resume PDF + job description and run the multi-agent workflow.

    Pauses at `awaiting_approval` when suggested bullets are ready so a human
    must approve edits before anything is saved.
    """
    settings = get_settings()
    if mode not in {"llm", "deterministic"}:
        raise HTTPException(status_code=400, detail="mode must be 'llm' or 'deterministic'.")

    pdf_bytes = await resume_pdf.read()
    try:
        extracted = extract_text_from_pdf(pdf_bytes, max_size_bytes=settings.max_pdf_size_bytes)
    except PDFValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    jd_text = (job_description or "").strip()
    if len(jd_text) < 25:
        raise HTTPException(
            status_code=400,
            detail="Job description is too short (minimum 25 characters).",
        )

    run_id = uuid.uuid4().hex[:12]
    config = {"configurable": {"thread_id": run_id}}
    initial_state = {
        "run_id": run_id,
        "mode": mode,
        "requested_task": requested_task,
        "max_review_retries": settings.max_review_retries,
        "review_retries": 0,
        "auto_skip_approval": False,
        "resume_text": extracted.text,
        "job_text": jd_text,
        "security_flags": [],
        "step_logs": [],
        "warnings": [],
        "error": None,
        "status": "running",
    }

    graph = get_graph()
    result = graph.invoke(initial_state, config=config)
    resp = _format_response(run_id, result)
    resp.metadata = {
        "pdf_filename": resume_pdf.filename or "resume.pdf",
        "pdf_pages": extracted.page_count,
        "pdf_chars": extracted.char_count,
    }
    append_run_log(
        run_id=run_id,
        step_logs=resp.step_logs,
        total_duration_ms=resp.total_duration_ms,
        total_cost_usd=resp.total_cost_usd,
        route=resp.route,
        status=resp.status,
    )
    return resp


@app.post("/analyze/{run_id}/approve", response_model=AnalyzeResponse)
def approve_bullets(run_id: str, body: ApprovalRequest) -> AnalyzeResponse:
    """Resume a paused LangGraph run with human approve/edit/reject decisions."""
    graph = get_graph()
    config = {"configurable": {"thread_id": run_id}}

    # Verify the run exists and is currently interrupted waiting for approval
    snapshot = graph.get_state(config)
    if snapshot is None or not snapshot.values:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' was not found.")
    if not snapshot.next:
        raise HTTPException(
            status_code=409,
            detail=f"Run '{run_id}' is not awaiting approval (already completed).",
        )

    decisions_payload = [d.model_dump() for d in body.decisions]
    result = graph.invoke(Command(resume=decisions_payload), config=config)
    resp = _format_response(run_id, result)
    append_run_log(
        run_id=run_id,
        step_logs=resp.step_logs,
        total_duration_ms=resp.total_duration_ms,
        total_cost_usd=resp.total_cost_usd,
        route=resp.route,
        status=resp.status,
    )
    return resp


@app.get("/approved-bullets")
def list_approved_bullets() -> dict[str, Any]:
    """Return all resume bullets explicitly approved and saved by humans."""
    records = load_approved_bullets()
    return {"count": len(records), "items": [r.model_dump() for r in records]}


@app.get("/logs")
def get_recent_logs(limit: int = 20) -> dict[str, Any]:
    """Return recent run telemetry and cost logs."""
    safe_limit = max(1, min(100, limit))
    items = read_run_logs(limit=safe_limit)
    return {"count": len(items), "items": items}
