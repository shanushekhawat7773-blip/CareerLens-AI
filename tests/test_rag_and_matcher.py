"""Unit tests for ChromaDB dual-document RAG and Matcher evidence verification."""

from __future__ import annotations

from app.agents.matcher import make_matcher_node, verify_quote_in_resume
from app.agents.parser import parse_job_deterministic, parse_resume_deterministic
from app.rag import CareerRAGStore


def test_matcher_rag_grounds_every_quote(
    sample_resume_text: str,
    sample_jd_text: str,
    memory_rag: CareerRAGStore,
) -> None:
    resume_prof = parse_resume_deterministic(sample_resume_text)
    job_prof = parse_job_deterministic(sample_jd_text)

    matcher = make_matcher_node(rag_store=memory_rag)
    out = matcher(
        {
            "run_id": "test_rag_1",
            "resume_profile": resume_prof,
            "job_profile": job_prof,
            "step_logs": [],
            "warnings": [],
        }
    )
    report = out["match_report"]
    assert 0.0 <= report.score_breakdown.match_score <= 100.0
    assert "Python" in report.matched_skills
    assert "FastAPI" in report.matched_skills
    assert "PostgreSQL" in report.matched_skills
    assert "RAG" in report.matched_skills
    # Docker gives partial (related-cluster) credit for Kubernetes; Redis & AWS have no match
    assert "Kubernetes" in report.partial_skills
    assert "Redis" in report.missing_preferred_skills
    assert "AWS" in report.missing_preferred_skills
    assert report.evidence_count > 0

    # Every single returned evidence quote MUST exist verbatim in the resume text
    for sm in report.skill_matches:
        for ev in sm.evidence:
            assert verify_quote_in_resume(ev.quote, sample_resume_text), (
                f"Ungrounded quote for {sm.skill}: {ev.quote}"
            )

    # Confirm job lines were also indexed in ChromaDB (dual-doc RAG)
    job_hits = memory_rag.query_job("test_rag_1", "Kubernetes AWS Redis", top_k=2)
    assert len(job_hits) >= 1
    assert any("Kubernetes" in h["text"] or "Redis" in h["text"] for h in job_hits)
