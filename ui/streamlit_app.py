"""Streamlit web interface for AxiomForge: Multi-Agent Career Intelligence Platform."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

API_URL = os.getenv("AXIOMFORGE_API_URL", "http://127.0.0.1:8000").rstrip("/")
ROOT_DIR = Path(__file__).resolve().parent.parent

st.set_page_config(
    page_title="AxiomForge — Career Intelligence",
    page_icon="⚒️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean styling
st.markdown(
    """
    <style>
    .score-card {
        padding: 1.2rem 1.4rem;
        border-radius: 12px;
        background: linear-gradient(135deg, #101828 0%, #1d2939 100%);
        color: #ffffff;
        margin-bottom: 1rem;
    }
    .score-num { font-size: 2.8rem; font-weight: 800; line-height: 1.05; }
    .score-sub { color: #cbd5e1; font-size: 0.92rem; }
    .pill {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        margin: 0.18rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .pill-match { background: #dcfce7; color: #166534; }
    .pill-partial { background: #fef9c3; color: #854d0e; }
    .pill-miss { background: #fee2e2; color: #991b1b; }
    .pill-pref { background: #e0e7ff; color: #3730a3; }
    .quote-box {
        border-left: 3px solid #2563eb;
        padding: 0.45rem 0.75rem;
        background: #f8fafc;
        color: #0f172a;
        border-radius: 4px;
        margin: 0.25rem 0;
        font-size: 0.88rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _api_client(timeout: float = 30.0) -> httpx.Client:
    """Create an HTTPX client; bypass HTTP proxy env vars for local loopback APIs."""
    is_local = any(h in API_URL for h in ("127.0.0.1", "localhost", "::1"))
    return httpx.Client(timeout=timeout, trust_env=not is_local)


def _check_backend() -> dict[str, Any] | None:
    try:
        with _api_client(timeout=3.0) as client:
            r = client.get(f"{API_URL}/health")
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


def _render_pills(items: list[str], css_class: str, empty_msg: str = "None") -> None:
    if not items:
        st.caption(empty_msg)
        return
    html = "".join(f'<span class="pill {css_class}">{item}</span>' for item in items)
    st.markdown(html, unsafe_allow_html=True)


def main() -> None:
    st.title("⚒️ AxiomForge")
    st.caption("Multi-Agent Career Intelligence Platform · LangGraph + ChromaDB + FastAPI + HITL")

    health = _check_backend()
    with st.sidebar:
        st.header("Configuration")
        if health:
            st.success(f"API Connected · v{health.get('version', '?')}")
            st.caption(
                f"Provider: **{health.get('llm_provider')}** (`{health.get('llm_model')}`)\n\n"
                f"Embeddings: `{health.get('embedding_backend')}`\n\n"
                f"Max Reviewer Retries: `{health.get('max_review_retries')}`"
            )
        else:
            st.error(f"FastAPI backend unreachable at `{API_URL}`.")
            st.code("uvicorn app.api:app --reload --port 8000", language="bash")

        st.divider()
        mode = st.selectbox(
            "Execution Mode",
            options=["llm", "deterministic"],
            index=0,
            help=(
                "'llm' uses the provider configured in .env (Ollama by default). "
                "'deterministic' runs fast rule-based + Chroma RAG extraction offline."
            ),
        )
        route_choice = st.selectbox(
            "Workflow",
            options=["full_analysis", "quick_match", "interview_prep", "bullet_rewrite"],
            index=0,
        )
        st.divider()
        if st.button("View Saved Approved Bullets", use_container_width=True):
            try:
                with _api_client(timeout=5.0) as client:
                    resp = client.get(f"{API_URL}/approved-bullets")
                if resp.status_code == 200:
                    st.session_state["show_saved"] = resp.json().get("items", [])
            except Exception as exc:
                st.error(f"Could not fetch saved bullets: {exc}")

    # Input form
    col_up, col_jd = st.columns([1, 1.4])
    with col_up:
        st.subheader("1. Upload Resume (PDF)")
        uploaded = st.file_uploader(
            "Text-selectable PDF resume (max 5 MB)",
            type=["pdf"],
            help="Scanned/image-only PDFs are rejected with an actionable message.",
        )
        use_sample = st.checkbox(
            "Use fictional sample resume & internship description",
            value=False,
        )

    with col_jd:
        st.subheader("2. Paste Internship Description")
        default_jd = ""
        sample_jd_path = ROOT_DIR / "samples" / "sample_internship.txt"
        if use_sample and sample_jd_path.exists():
            default_jd = sample_jd_path.read_text(encoding="utf-8")
        jd_text = st.text_area(
            "Internship / job description text",
            value=default_jd,
            height=195,
            placeholder="Paste required skills, preferred skills, and responsibilities here...",
        )

    run_clicked = st.button("🚀 Analyze Match", type="primary", use_container_width=True)

    if run_clicked:
        pdf_bytes: bytes | None = None
        filename = "resume.pdf"
        if use_sample:
            sample_pdf = ROOT_DIR / "samples" / "sample_resume.pdf"
            if sample_pdf.exists():
                pdf_bytes = sample_pdf.read_bytes()
                filename = sample_pdf.name
            else:
                st.error("Sample PDF not found. Run `python scripts/generate_samples.py`.")
        elif uploaded is not None:
            pdf_bytes = uploaded.getvalue()
            filename = uploaded.name

        if not pdf_bytes:
            st.warning("Please upload a PDF resume or check the sample option.")
        elif len(jd_text.strip()) < 25:
            st.warning("Please paste an internship description (at least 25 characters).")
        else:
            with st.spinner("Running LangGraph agents (Router → Parser → Matcher → Coach ↔ Reviewer)..."):
                try:
                    with _api_client(timeout=180.0) as client:
                        resp = client.post(
                            f"{API_URL}/analyze",
                            files={"resume_pdf": (filename, pdf_bytes, "application/pdf")},
                            data={
                                "job_description": jd_text,
                                "requested_task": route_choice,
                                "mode": mode,
                            },
                        )
                    if resp.status_code != 200:
                        detail = resp.json().get("detail", resp.text) if resp.text else resp.reason_phrase
                        st.error(f"Analysis failed ({resp.status_code}): {detail}")
                    else:
                        st.session_state["result"] = resp.json()
                        st.session_state["saved_confirmation"] = None
                except httpx.TimeoutException:
                    st.error("Request timed out waiting for the backend/LLM. Try again or use a faster model.")
                except Exception as exc:
                    st.error(f"Failed to contact AxiomForge API: {exc}")

    # Display saved bullets drawer if requested
    if st.session_state.get("show_saved") is not None:
        with st.expander("Saved Human-Approved Bullets", expanded=True):
            items = st.session_state["show_saved"]
            if not items:
                st.info("No bullets have been approved and saved yet.")
            for item in items:
                st.markdown(
                    f"**{item.get('job_title', 'Role')}** (`{item.get('run_id')}` · {item.get('saved_at', '')[:19]})\n"
                    f"- {item.get('approved_bullet')}"
                )
            if st.button("Close Saved List"):
                st.session_state["show_saved"] = None
                st.rerun()

    # Render analysis result
    result: dict[str, Any] | None = st.session_state.get("result")
    if not result:
        return

    st.divider()
    if result.get("error"):
        st.error(result["error"])
        return

    for warn in result.get("warnings", []):
        st.warning(warn)

    sec_flags = result.get("security_flags", [])
    if sec_flags:
        with st.expander(f"🛡️ Security Guard: {len(sec_flags)} prompt-injection attempt(s) blocked", expanded=True):
            for flag in sec_flags:
                st.markdown(
                    f"- **{flag['source']}** (`{flag['pattern']}`): `{flag['excerpt']}`"
                )

    match_report = result.get("match_report") or {}
    sb = match_report.get("score_breakdown") or {}
    score = sb.get("match_score", 0.0)

    c1, c2, c3, c4 = st.columns([1.4, 1, 1, 1])
    with c1:
        st.markdown(
            f'<div class="score-card">'
            f'<div class="score-sub">DETERMINISTIC PYTHON MATCH SCORE</div>'
            f'<div class="score-num">{score:.1f}<span style="font-size:1.3rem"> / 100</span></div>'
            f'<div class="score-sub">Required {sb.get("required_score_pct", 0)}% (w={sb.get("required_weight", 0):.2f}) · '
            f'Preferred {sb.get("preferred_score_pct", 0)}% (w={sb.get("preferred_weight", 0):.2f})</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.metric("Matched Skills", len(match_report.get("matched_skills", [])))
        st.metric("Partial Skills", len(match_report.get("partial_skills", [])))
    with c3:
        st.metric("Missing Required", len(match_report.get("missing_required_skills", [])))
        st.metric("Missing Preferred", len(match_report.get("missing_preferred_skills", [])))
    with c4:
        st.metric("Latency", f"{result.get('total_duration_ms', 0):.0f} ms")
        st.metric("Est. Cost", f"${result.get('total_cost_usd', 0):.4f}")

    if sb.get("formula_description"):
        st.caption(f"Scoring formula: {sb['formula_description']}")

    tab_match, tab_bullets, tab_plan, tab_interview, tab_logs = st.tabs(
        [
            "🎯 Match & Evidence",
            "✍️ Resume Bullets (Approve)",
            "📅 4-Week Learning Plan",
            "🎤 10 Interview Questions",
            "🧾 Reviewer & Cost Logs",
        ]
    )

    with tab_match:
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Matched Skills (Verified)**")
            _render_pills(match_report.get("matched_skills", []), "pill-match")
            st.markdown("**Partial Matches (Related Evidence)**")
            _render_pills(match_report.get("partial_skills", []), "pill-partial")
        with col_b:
            st.markdown("**Missing Required Skills**")
            _render_pills(match_report.get("missing_required_skills", []), "pill-miss")
            st.markdown("**Missing Preferred Skills**")
            _render_pills(match_report.get("missing_preferred_skills", []), "pill-pref")

        st.markdown("### Supporting Resume Lines (RAG Verified)")
        for sm in match_report.get("skill_matches", []):
            icon = "✅" if sm["status"] == "matched" else ("🟡" if sm["status"] == "partial" else "❌")
            with st.expander(
                f"{icon} {sm['skill']} ({sm['category']} · {sm['status']} · credit={sm['credit']})",
                expanded=sm["status"] != "missing",
            ):
                evs = sm.get("evidence", [])
                if not evs:
                    st.caption("No supporting line found in the resume.")
                for ev in evs:
                    st.markdown(
                        f'<div class="quote-box"><strong>Line {ev["line_number"]}</strong> '
                        f'(method: <code>{ev["match_method"]}</code>, sim: {ev["similarity"]:.3f}):<br/>'
                        f'"{ev["quote"]}"</div>',
                        unsafe_allow_html=True,
                    )

    with tab_bullets:
        status = result.get("status")
        pending = result.get("pending_bullets", [])
        saved = result.get("saved_bullets", [])

        if status == "awaiting_approval" and pending:
            st.info(
                "Human-in-the-Loop Gate: Review every suggested bullet below. "
                "**Nothing is saved until you click Approve & Save Selected.**"
            )
            decisions: list[dict[str, Any]] = []
            for b in pending:
                bid = b["id"]
                st.markdown(f"#### Bullet `{bid}`")
                st.caption(f"Original (line {b.get('source_line_numbers', [])}): {b['original_bullet']}")
                edited = st.text_area(
                    f"Suggested rewrite ({bid})",
                    value=b["suggested_bullet"],
                    key=f"edit_{result['run_id']}_{bid}",
                    height=85,
                )
                st.caption(f"Rationale: {b.get('rationale', '')}")
                action = st.radio(
                    f"Decision for {bid}",
                    options=["approve", "reject"],
                    horizontal=True,
                    key=f"act_{result['run_id']}_{bid}",
                )
                decisions.append({"bullet_id": bid, "action": action, "edited_text": edited})
                st.divider()

            if st.button("💾 Approve & Save Selected Bullets", type="primary"):
                with st.spinner("Resuming LangGraph workflow and saving approved bullets..."):
                    try:
                        with _api_client(timeout=30.0) as client:
                            r = client.post(
                                f"{API_URL}/analyze/{result['run_id']}/approve",
                                json={"decisions": decisions},
                            )
                        if r.status_code == 200:
                            st.session_state["result"] = r.json()
                            st.success("Approval recorded! Only approved bullets were saved.")
                            st.rerun()
                        else:
                            st.error(f"Approval failed ({r.status_code}): {r.text}")
                    except Exception as exc:
                        st.error(f"Error resuming workflow: {exc}")
        elif saved:
            st.success(f"Saved {len(saved)} human-approved bullet(s):")
            for rec in saved:
                st.markdown(f"- **{rec['bullet_id']}**: {rec['approved_bullet']}")
        else:
            coach = result.get("coach_output") or {}
            bullets = coach.get("bullet_suggestions", [])
            if bullets:
                st.caption("Suggested bullets (none saved):")
                for b in bullets:
                    st.markdown(f"- {b['suggested_bullet']}")
            else:
                st.info("No bullet edits generated for this workflow.")

    with tab_plan:
        coach = result.get("coach_output") or {}
        plan = coach.get("learning_plan", [])
        if not plan:
            st.info("Run `full_analysis` to generate a 4-week learning plan.")
        for wk in plan:
            with st.expander(
                f"Week {wk['week']}: {', '.join(wk.get('focus_skills', []))}",
                expanded=wk["week"] == 1,
            ):
                st.markdown("**Goals**")
                for g in wk.get("goals", []):
                    st.markdown(f"- {g}")
                st.markdown(f"**Hands-on Project:** {wk.get('hands_on_project', '')}")
                st.markdown("**Resources**")
                for res in wk.get("resources", []):
                    st.markdown(f"- {res}")

    with tab_interview:
        coach = result.get("coach_output") or {}
        qs = coach.get("interview_questions", [])
        if not qs:
            st.info("Run `full_analysis` or `interview_prep` to generate 10 interview questions.")
        for q in qs:
            with st.expander(f"Q{q['index']} [{q['category']}]: {q['question']}"):
                st.markdown(f"**What interviewer checks:** {q.get('what_interviewer_checks', '')}")
                st.markdown(f"**Prep tip:** {q.get('prep_tip', '')}")

    with tab_logs:
        rev = result.get("review_report") or {}
        st.markdown("### Reviewer Audit")
        if rev:
            if rev.get("approved"):
                st.success(rev.get("summary", "Approved"))
            else:
                st.warning(rev.get("summary", "Issues detected"))
            for iss in rev.get("issues", []):
                st.markdown(
                    f"- `{iss['item_id']}` [{iss['issue_type']}]: `{iss['flagged_value']}` — {iss['explanation']}"
                )
        st.caption(f"Review retries used: **{result.get('review_retries', 0)}** (max 2)")

        st.markdown("### Agent Step & Cost Logs")
        logs = result.get("step_logs", [])
        if logs:
            st.dataframe(
                [
                    {
                        "Step": s["step_name"],
                        "Status": s["status"],
                        "Provider": s["provider"],
                        "Model": s["model"],
                        "Duration (ms)": s["duration_ms"],
                        "In Tokens": s["input_tokens"],
                        "Out Tokens": s["output_tokens"],
                        "Cost ($)": s["cost_usd"],
                        "Retries": s["retry_count"],
                        "Detail": s["detail"],
                    }
                    for s in logs
                ],
                use_container_width=True,
                hide_index=True,
            )


if __name__ == "__main__":
    main()
