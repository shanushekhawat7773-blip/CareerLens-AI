"""Matcher agent: dual-document Chroma RAG + exact quote verification + Python scoring."""

from __future__ import annotations

import re
import time
from typing import Any

from app.agents.state import AxiomForgeState
from app.rag import CareerRAGStore
from app.schemas import (
    EvidenceQuote,
    JobProfile,
    MatchReport,
    ResumeLine,
    ResumeProfile,
    SkillMatchResult,
    StepLog,
)
from app.scoring import CREDIT_BY_STATUS, compute_score_breakdown
from app.skills_catalog import (
    extract_skills_from_text,
    find_skill_match_in_line,
    get_all_known_aliases,
    get_related_skills,
)

# Minimum cosine similarity from ChromaDB local_hash / dense embeddings for semantic hints.
SEMANTIC_PARTIAL_THRESHOLD = 0.42


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def verify_quote_in_resume(quote: str, resume_text: str) -> bool:
    """Confirm that a cited quote literally appears in the source resume text."""
    nq = _norm(quote)
    if not nq:
        return False
    return nq in _norm(resume_text)


def _match_single_skill(
    skill: str,
    category: str,
    run_id: str,
    rag: CareerRAGStore,
    resume_lines: list[ResumeLine],
    resume_text: str,
) -> SkillMatchResult:
    aliases = get_all_known_aliases(skill)
    query_str = " ".join(aliases[:6])

    # 1. Retrieve semantically relevant resume lines via ChromaDB RAG
    rag_hits = rag.query_resume(run_id, query_str, top_k=6)
    sim_by_line = {h["line_number"]: float(h["similarity"]) for h in rag_hits}

    # 2. Direct exact / alias verification across resume lines (prefer RAG-ranked hits)
    evidence: list[EvidenceQuote] = []
    seen_lines: set[int] = set()
    best_method: str | None = None

    # Check RAG hits first to retain Chroma similarity scores
    for hit in rag_hits:
        line_no = hit["line_number"]
        text = hit["text"]
        method = find_skill_match_in_line(skill, text)
        if method and verify_quote_in_resume(text, resume_text):
            evidence.append(
                EvidenceQuote(
                    line_number=line_no,
                    quote=text,
                    similarity=max(0.0, min(1.0, float(hit["similarity"]))),
                    match_method=method,  # type: ignore[arg-type]
                )
            )
            seen_lines.add(line_no)
            if method == "exact" or best_method is None:
                best_method = method

    # Also scan all resume lines so Chroma top_k never misses a literal skill line
    for rline in resume_lines:
        if rline.line_number in seen_lines:
            continue
        method = find_skill_match_in_line(skill, rline.text)
        if method and verify_quote_in_resume(rline.text, resume_text):
            evidence.append(
                EvidenceQuote(
                    line_number=rline.line_number,
                    quote=rline.text,
                    similarity=round(sim_by_line.get(rline.line_number, 0.85), 4),
                    match_method=method,  # type: ignore[arg-type]
                )
            )
            seen_lines.add(rline.line_number)
            if method == "exact" or best_method is None:
                best_method = method

    if evidence:
        return SkillMatchResult(
            skill=skill,
            category=category,  # type: ignore[arg-type]
            status="matched",
            credit=CREDIT_BY_STATUS["matched"],
            evidence=evidence[:3],
        )

    # 3. Partial credit: conservative related skill cluster OR strong semantic RAG hit
    related = get_related_skills(skill)
    partial_evidence: list[EvidenceQuote] = []
    for hit in rag_hits:
        text = hit["text"]
        line_no = hit["line_number"]
        if not verify_quote_in_resume(text, resume_text):
            continue
        line_skills = set(extract_skills_from_text(text))
        if related and (line_skills & related):
            partial_evidence.append(
                EvidenceQuote(
                    line_number=line_no,
                    quote=text,
                    similarity=max(0.0, min(1.0, float(hit["similarity"]))),
                    match_method="semantic",
                )
            )
            seen_lines.add(line_no)
        elif hit["similarity"] >= SEMANTIC_PARTIAL_THRESHOLD and len(text.split()) >= 3:
            # Verify meaningful token overlap (not pure hash collision)
            skill_tokens = {
                t for t in re.findall(r"[a-z0-9+#]{3,}", skill.lower())
            }
            line_tokens = set(re.findall(r"[a-z0-9+#]{3,}", text.lower()))
            if skill_tokens and (skill_tokens & line_tokens):
                partial_evidence.append(
                    EvidenceQuote(
                        line_number=line_no,
                        quote=text,
                        similarity=max(0.0, min(1.0, float(hit["similarity"]))),
                        match_method="semantic",
                    )
                )
                seen_lines.add(line_no)

    if not partial_evidence and related:
        for rline in resume_lines:
            if rline.line_number in seen_lines:
                continue
            line_skills = set(extract_skills_from_text(rline.text))
            if (line_skills & related) and verify_quote_in_resume(rline.text, resume_text):
                partial_evidence.append(
                    EvidenceQuote(
                        line_number=rline.line_number,
                        quote=rline.text,
                        similarity=round(sim_by_line.get(rline.line_number, 0.45), 4),
                        match_method="semantic",
                    )
                )
                break

    if partial_evidence:
        return SkillMatchResult(
            skill=skill,
            category=category,  # type: ignore[arg-type]
            status="partial",
            credit=CREDIT_BY_STATUS["partial"],
            evidence=partial_evidence[:2],
        )

    return SkillMatchResult(
        skill=skill,
        category=category,  # type: ignore[arg-type]
        status="missing",
        credit=CREDIT_BY_STATUS["missing"],
        evidence=[],
    )


def make_matcher_node(rag_store: CareerRAGStore | None = None):
    """Create the LangGraph Matcher node powered by ChromaDB + deterministic Python scoring."""

    def matcher_node(state: AxiomForgeState) -> dict[str, Any]:
        t0 = time.perf_counter()
        run_id = state.get("run_id", "default")
        resume_profile: ResumeProfile = state["resume_profile"]
        job_profile: JobProfile = state["job_profile"]
        logs = list(state.get("step_logs", []))
        warnings = list(state.get("warnings", []))

        rag = rag_store if rag_store is not None else CareerRAGStore()
        job_lines = [l.strip() for l in job_profile.raw_text.splitlines() if l.strip()]

        # Index both documents into ChromaDB
        col_name = rag.index_documents(
            run_id=run_id,
            resume_lines=resume_profile.raw_lines,
            job_lines=job_lines,
        )

        # Cross-document check: match every required and preferred skill
        skill_matches: list[SkillMatchResult] = []
        for skill in job_profile.required_skills:
            skill_matches.append(
                _match_single_skill(
                    skill=skill,
                    category="required",
                    run_id=run_id,
                    rag=rag,
                    resume_lines=resume_profile.raw_lines,
                    resume_text=resume_profile.raw_text,
                )
            )
        for skill in job_profile.preferred_skills:
            skill_matches.append(
                _match_single_skill(
                    skill=skill,
                    category="preferred",
                    run_id=run_id,
                    rag=rag,
                    resume_lines=resume_profile.raw_lines,
                    resume_text=resume_profile.raw_text,
                )
            )

        # Pure Python scoring — never LLM-guessed
        breakdown = compute_score_breakdown(skill_matches)
        missing_req = [
            m.skill for m in skill_matches if m.category == "required" and m.status == "missing"
        ]
        missing_pref = [
            m.skill for m in skill_matches if m.category == "preferred" and m.status == "missing"
        ]
        matched = [m.skill for m in skill_matches if m.status == "matched"]
        partial = [m.skill for m in skill_matches if m.status == "partial"]
        total_evidence = sum(len(m.evidence) for m in skill_matches)

        match_warnings: list[str] = []
        if not job_profile.required_skills and not job_profile.preferred_skills:
            msg = "No technical skills were detected in the job description; match score set to 0.0."
            match_warnings.append(msg)
            warnings.append(msg)

        report = MatchReport(
            score_breakdown=breakdown,
            skill_matches=skill_matches,
            missing_required_skills=missing_req,
            missing_preferred_skills=missing_pref,
            matched_skills=matched,
            partial_skills=partial,
            evidence_count=total_evidence,
            warnings=match_warnings,
        )

        logs.append(
            StepLog(
                step_name="matcher",
                status="ok",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                provider=f"{rag.backend_name}+python",
                model=rag.embedding_backend,
                cost_usd=0.0,
                detail=(
                    f"backend={rag.backend_name}, collection={col_name}, "
                    f"score={breakdown.match_score}, "
                    f"matched={len(matched)}, partial={len(partial)}, "
                    f"missing_req={len(missing_req)}, evidence={total_evidence}"
                ),
            )
        )
        return {
            "match_report": report,
            "step_logs": logs,
            "warnings": warnings,
        }

    return matcher_node
