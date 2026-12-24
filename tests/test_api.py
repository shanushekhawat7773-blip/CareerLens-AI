"""Integration tests for FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

import app.api as api_module
from app.graph import build_axiomforge_graph
from app.rag import CareerRAGStore


def test_api_health_and_bad_pdf_rejection(sample_jd_text: str) -> None:
    client = TestClient(api_module.app)
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    bad_resp = client.post(
        "/analyze",
        files={"resume_pdf": ("fake.pdf", b"not a pdf", "application/pdf")},
        data={"job_description": sample_jd_text, "mode": "deterministic"},
    )
    assert bad_resp.status_code == 400
    assert "PDF header" in bad_resp.json()["detail"]


def test_api_full_analyze_and_approve_flow(
    tmp_path: Path,
    monkeypatch,
    sample_resume_pdf_bytes: bytes,
    sample_jd_text: str,
) -> None:
    bullets_file = tmp_path / "api_approved.json"
    test_graph = build_axiomforge_graph(
        rag_store=CareerRAGStore(in_memory=True, embedding_backend="local_hash"),
        bullets_path=str(bullets_file),
    )
    monkeypatch.setattr(api_module, "get_graph", lambda: test_graph)

    client = TestClient(api_module.app)
    resp = client.post(
        "/analyze",
        files={"resume_pdf": ("sample_resume.pdf", sample_resume_pdf_bytes, "application/pdf")},
        data={"job_description": sample_jd_text, "mode": "deterministic"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "awaiting_approval"
    assert 0.0 <= data["match_report"]["score_breakdown"]["match_score"] <= 100.0
    assert len(data["coach_output"]["learning_plan"]) == 4
    assert len(data["coach_output"]["interview_questions"]) == 10
    assert len(data["pending_bullets"]) >= 1
    assert not bullets_file.exists()

    run_id = data["run_id"]
    first_id = data["pending_bullets"][0]["id"]
    approve_resp = client.post(
        f"/analyze/{run_id}/approve",
        json={"decisions": [{"bullet_id": first_id, "action": "approve"}]},
    )
    assert approve_resp.status_code == 200
    done = approve_resp.json()
    assert done["status"] == "completed"
    assert len(done["saved_bullets"]) == 1
    assert bullets_file.exists()

    # Second approve on already completed run must return 409 Conflict
    dup = client.post(
        f"/analyze/{run_id}/approve",
        json={"decisions": [{"bullet_id": first_id, "action": "approve"}]},
    )
    assert dup.status_code == 409
