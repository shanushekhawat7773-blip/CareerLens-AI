"""Parser agent: extracts structured ResumeProfile and JobProfile strictly as data."""

from __future__ import annotations

import re
import time
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field

from app.agents.state import AxiomForgeState
from app.llm import LLMCallError, invoke_structured
from app.pdf_parser import extract_lines
from app.schemas import JobProfile, ResumeProfile, StepLog
from app.security import (
    DATA_SAFETY_SYSTEM_RULES,
    detect_prompt_injection,
    fence_untrusted_text,
    strip_injection_lines,
)
from app.skills_catalog import canonicalize_skill, extract_skills_from_text

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_BULLET_PREFIX_RE = re.compile(r"^(?:[-*•▪◦‣–—]|\d+[.)])\s+")

_REQUIRED_HEADINGS = re.compile(
    r"^(?:#+\s*)?(?:required|minimum\s+qualifications?|basic\s+qualifications?|"
    r"must[- ]have|qualifications?|requirements?|what\s+you(?:'ll|\s+will)\s+bring|"
    r"who\s+you\s+are|skills\s+required|core\s+skills)\b",
    re.IGNORECASE,
)
_PREFERRED_HEADINGS = re.compile(
    r"^(?:#+\s*)?(?:preferred|nice[- ]to[- ]have|bonus|plus|desired|"
    r"preferred\s+qualifications?|good\s+to\s+have|standout|extra\s+credit)\b",
    re.IGNORECASE,
)
_RESPONSIBILITY_HEADINGS = re.compile(
    r"^(?:#+\s*)?(?:responsibilities|what\s+you(?:'ll|\s+will)\s+do|"
    r"about\s+the\s+role|role\s+overview|day[- ]to[- ]day|your\s+impact|overview)\b",
    re.IGNORECASE,
)
_NON_SKILL_HEADINGS = re.compile(
    r"^(?:#+\s*)?(?:about\s+us|benefits|perks|compensation|salary|equal\s+opportunity|"
    r"eeo|how\s+to\s+apply|location|duration|stipend|why\s+join)\b",
    re.IGNORECASE,
)
_RESUME_EDU_RE = re.compile(
    r"\b(?:b\.?s\.?|b\.?a\.?|b\.?tech|b\.?e\.?|m\.?s\.?|m\.?tech|ph\.?d|bachelor|master|"
    r"university|college|institute\s+of\s+technology|gpa|computer\s+science)\b",
    re.IGNORECASE,
)
_RESUME_SECTION_HEADER = re.compile(
    r"^(?:summary|objective|education|experience|work\s+experience|internships?|"
    r"projects?|technical\s+skills|skills|certifications?|awards?|publications?|"
    r"leadership|extracurriculars?)\s*:?$",
    re.IGNORECASE,
)
_ACTION_VERB_START = re.compile(
    r"^(?:built|developed|designed|created|implemented|engineered|led|reduced|"
    r"improved|optimized|automated|deployed|analyzed|trained|integrated|wrote|"
    r"migrated|collaborated|launched|maintained|architected|tested|streamlined|"
    r"researched|authored|delivered|configured|monitored|refactored|scaled)\b",
    re.IGNORECASE,
)


class _LLMJobExtraction(BaseModel):
    title: str = Field(default="")
    company: str = Field(default="")
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)


class _LLMResumeExtraction(BaseModel):
    candidate_name: str = Field(default="")
    education: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    experience_bullets: list[str] = Field(default_factory=list)


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(item.strip())
    return out


def parse_resume_deterministic(resume_text: str) -> ResumeProfile:
    """Parse resume structure deterministically while keeping exact 1-based line numbers."""
    raw_lines = extract_lines(resume_text)
    safe_lines = [l.text for l in raw_lines]

    # Candidate name heuristic: first short non-email, non-header line
    candidate_name = ""
    for line in safe_lines[:5]:
        if "@" in line or "http" in line or _RESUME_SECTION_HEADER.match(line):
            continue
        if len(line.split()) <= 5 and not re.search(r"\d{3}", line):
            candidate_name = line.strip()
            break

    email_match = _EMAIL_RE.search(resume_text)
    email = email_match.group(0) if email_match else ""

    education: list[str] = []
    bullets: list[str] = []
    projects: list[str] = []
    current_section = ""

    for line in safe_lines:
        stripped = line.strip()
        if _RESUME_SECTION_HEADER.match(stripped):
            current_section = stripped.lower().rstrip(":")
            continue

        is_bullet = bool(_BULLET_PREFIX_RE.match(stripped))
        clean_line = _BULLET_PREFIX_RE.sub("", stripped).strip()

        if current_section == "education" or (
            not current_section and _RESUME_EDU_RE.search(stripped) and len(stripped) < 180
        ):
            education.append(clean_line)
            continue

        if current_section.startswith("project"):
            if is_bullet or _ACTION_VERB_START.match(clean_line):
                if len(clean_line) >= 20:
                    bullets.append(clean_line)
            elif len(clean_line) >= 4:
                projects.append(clean_line)
            continue

        if is_bullet and len(clean_line) >= 18:
            bullets.append(clean_line)
        elif (
            current_section in {"experience", "work experience", "internships", "internship"}
            and _ACTION_VERB_START.match(clean_line)
            and len(clean_line) >= 20
        ):
            bullets.append(clean_line)

    # Also ensure action-verb lines even without section headers are captured as bullets
    if not bullets:
        for line in safe_lines:
            clean_line = _BULLET_PREFIX_RE.sub("", line.strip()).strip()
            if _ACTION_VERB_START.match(clean_line) and len(clean_line) >= 20:
                bullets.append(clean_line)

    # Extract skills ONLY from sanitized text (injection directives removed)
    skills = extract_skills_from_text(resume_text)

    return ResumeProfile(
        candidate_name=candidate_name,
        email=email,
        education=_dedupe_preserve_order(education)[:8],
        skills=_dedupe_preserve_order(skills),
        experience_bullets=_dedupe_preserve_order(bullets)[:15],
        projects=_dedupe_preserve_order(projects)[:10],
        raw_lines=raw_lines,
        raw_text="\n".join(l.text for l in raw_lines),
    )


def parse_job_deterministic(job_text: str) -> JobProfile:
    """Split a job description into required vs preferred skills and responsibilities."""
    lines = [l.strip() for l in job_text.splitlines() if l.strip()]
    title = ""
    company = ""
    if lines:
        first = _BULLET_PREFIX_RE.sub("", lines[0]).strip()
        if ":" in first and first.lower().startswith(("role", "position", "title", "job")):
            title = first.split(":", 1)[1].strip()
        else:
            title = first[:120]
    for line in lines[:6]:
        if line.lower().startswith(("company:", "organization:", "employer:")):
            company = line.split(":", 1)[1].strip()
            break
        at_match = re.search(r"\bat\s+([A-Z][A-Za-z0-9&.\- ]{1,45})$", line)
        if at_match and not company:
            company = at_match.group(1).strip()

    section = "general"
    required_chunks: list[str] = []
    preferred_chunks: list[str] = []
    general_chunks: list[str] = []
    responsibilities: list[str] = []

    for line in lines:
        clean = _BULLET_PREFIX_RE.sub("", line).strip()

        # Inline label like "Required skills: Python, SQL, FastAPI"
        if re.match(r"^(?:required(?:\s+skills)?|must[- ]have(?:\s+skills)?|requirements)\s*:", clean, re.IGNORECASE):
            after = clean.split(":", 1)[1].strip()
            if after:
                required_chunks.append(after)
            section = "required"
            continue
        if re.match(r"^(?:preferred(?:\s+skills)?|nice[- ]to[- ]have(?:\s+skills)?|bonus(?:\s+skills)?|plus)\s*:", clean, re.IGNORECASE):
            after = clean.split(":", 1)[1].strip()
            if after:
                preferred_chunks.append(after)
            section = "preferred"
            continue
        if re.match(r"^(?:responsibilities|what you(?:'ll| will) do)\s*:", clean, re.IGNORECASE):
            after = clean.split(":", 1)[1].strip()
            if after:
                responsibilities.append(after)
            section = "responsibilities"
            continue

        # Standalone heading detection (short lines)
        if len(clean.split()) <= 6:
            if _PREFERRED_HEADINGS.match(clean):
                section = "preferred"
                continue
            if _REQUIRED_HEADINGS.match(clean):
                section = "required"
                continue
            if _RESPONSIBILITY_HEADINGS.match(clean):
                section = "responsibilities"
                continue
            if _NON_SKILL_HEADINGS.match(clean):
                section = "other"
                continue

        # Inline parenthetical cue e.g. "(preferred)" or "(nice to have)"
        if re.search(r"\b(?:is a plus|preferred|nice to have|bonus points|good to have)\b", clean, re.IGNORECASE):
            preferred_chunks.append(clean)
            continue

        if section == "required":
            required_chunks.append(clean)
        elif section == "preferred":
            preferred_chunks.append(clean)
        elif section == "responsibilities":
            responsibilities.append(clean)
            general_chunks.append(clean)
        elif section == "general":
            general_chunks.append(clean)

    req_skills = extract_skills_from_text("\n".join(required_chunks))
    pref_skills = extract_skills_from_text("\n".join(preferred_chunks))

    # If the JD had no explicit "Required" header, pull skills from general/responsibilities
    if not req_skills and general_chunks:
        req_skills = extract_skills_from_text("\n".join(general_chunks))

    # Never list the same canonical skill as both required and preferred
    req_set = {s.lower() for s in req_skills}
    pref_skills = [s for s in pref_skills if s.lower() not in req_set]

    return JobProfile(
        title=title,
        company=company,
        required_skills=_dedupe_preserve_order(req_skills),
        preferred_skills=_dedupe_preserve_order(pref_skills),
        responsibilities=_dedupe_preserve_order(responsibilities)[:10],
        raw_text=job_text.strip(),
    )


def _skill_grounded_in_text(skill: str, source_text: str) -> bool:
    """Only accept an LLM-extracted job skill if it actually appears in the JD text."""
    s = skill.strip().lower()
    if not s or len(s) < 2:
        return False
    src_low = source_text.lower()
    if s in src_low:
        return True
    canon = canonicalize_skill(skill).lower()
    return bool(canon and canon in src_low)


def make_parser_node(llm: BaseChatModel | None = None):
    """Create the LangGraph Parser node with prompt-injection defenses."""

    def parser_node(state: AxiomForgeState) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_resume = state.get("resume_text", "")
        raw_job = state.get("job_text", "")
        mode = state.get("mode", "llm")
        logs = list(state.get("step_logs", []))
        warnings = list(state.get("warnings", []))

        # Step 1: Detect and audit prompt-injection attempts in both documents
        flags = list(state.get("security_flags", []))
        resume_flags = detect_prompt_injection(raw_resume, "resume")
        job_flags = detect_prompt_injection(raw_job, "job_description")
        flags.extend(resume_flags)
        flags.extend(job_flags)
        if resume_flags or job_flags:
            warnings.append(
                f"Detected {len(resume_flags) + len(job_flags)} potential prompt-injection "
                "directive(s). They were quarantined as untrusted data and ignored."
            )

        # Strip explicit hijack directives before skill/profile parsing
        clean_resume = strip_injection_lines(raw_resume) if resume_flags else raw_resume
        clean_job = strip_injection_lines(raw_job) if job_flags else raw_job

        # Step 2: Deterministic structured baseline (fast, auditable, exact line refs)
        resume_profile = parse_resume_deterministic(clean_resume)
        job_profile = parse_job_deterministic(clean_job)

        provider = "deterministic"
        model = "catalog_parser"
        in_tok = 0
        out_tok = 0
        cost = 0.0
        retries = 0
        status = "ok"
        detail = (
            f"resume_skills={len(resume_profile.skills)}, "
            f"job_req={len(job_profile.required_skills)}, "
            f"job_pref={len(job_profile.preferred_skills)}"
        )

        # Step 3: Optional LLM enrichment (strictly bounded by source text grounding)
        if mode == "llm":
            try:
                sys_prompt = (
                    f"{DATA_SAFETY_SYSTEM_RULES}\n"
                    "Extract job title, company, required skills, preferred skills, and "
                    "responsibilities strictly from <job_description_data>. "
                    "Do not invent skills not written in the text."
                )
                usr_prompt = fence_untrusted_text(clean_job, "job_description_data")
                jres = invoke_structured(_LLMJobExtraction, sys_prompt, usr_prompt, llm=llm)
                jdata: _LLMJobExtraction = jres.parsed
                in_tok += jres.input_tokens
                out_tok += jres.output_tokens
                cost += jres.cost_usd
                retries += jres.retries_used
                provider, model = jres.provider, jres.model

                if jdata.title and not job_profile.title:
                    job_profile.title = jdata.title.strip()
                if jdata.company and not job_profile.company:
                    job_profile.company = jdata.company.strip()
                # Merge only grounded LLM-found skills (canonicalized)
                merged_req = list(job_profile.required_skills)
                req_low = {s.lower() for s in merged_req}
                for raw_s in jdata.required_skills:
                    canon = canonicalize_skill(raw_s)
                    if (
                        canon
                        and canon.lower() not in req_low
                        and _skill_grounded_in_text(raw_s, clean_job)
                        and len(canon.split()) <= 3
                    ):
                        merged_req.append(canon)
                        req_low.add(canon.lower())
                merged_pref = list(job_profile.preferred_skills)
                pref_low = {s.lower() for s in merged_pref}
                for raw_s in jdata.preferred_skills:
                    canon = canonicalize_skill(raw_s)
                    if (
                        canon
                        and canon.lower() not in req_low
                        and canon.lower() not in pref_low
                        and _skill_grounded_in_text(raw_s, clean_job)
                        and len(canon.split()) <= 3
                    ):
                        merged_pref.append(canon)
                        pref_low.add(canon.lower())
                job_profile.required_skills = merged_req
                job_profile.preferred_skills = merged_pref
                if jdata.responsibilities and not job_profile.responsibilities:
                    job_profile.responsibilities = jdata.responsibilities[:10]

                # Enrich resume name/bullets/projects safely
                rsys = (
                    f"{DATA_SAFETY_SYSTEM_RULES}\n"
                    "Extract candidate_name, education, projects, and experience_bullets "
                    "verbatim from <resume_data>. Never paraphrase or invent facts."
                )
                rusr = fence_untrusted_text(clean_resume, "resume_data")
                rres = invoke_structured(_LLMResumeExtraction, rsys, rusr, llm=llm)
                rdata: _LLMResumeExtraction = rres.parsed
                in_tok += rres.input_tokens
                out_tok += rres.output_tokens
                cost += rres.cost_usd
                retries += rres.retries_used
                if rdata.candidate_name and not resume_profile.candidate_name:
                    resume_profile.candidate_name = rdata.candidate_name.strip()
                if rdata.education and not resume_profile.education:
                    resume_profile.education = rdata.education[:8]
                if rdata.projects and not resume_profile.projects:
                    resume_profile.projects = rdata.projects[:10]
                detail = (
                    f"LLM-enriched: resume_skills={len(resume_profile.skills)}, "
                    f"job_req={len(job_profile.required_skills)}, "
                    f"job_pref={len(job_profile.preferred_skills)}"
                )
            except LLMCallError as exc:
                status = "warning"
                warnings.append(
                    f"Parser LLM enrichment failed ({exc}); continued with deterministic parser."
                )
                detail = f"deterministic_fallback: {detail}; llm_error={exc}"

        logs.append(
            StepLog(
                step_name="parser",
                status=status,  # type: ignore[arg-type]
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                provider=provider,
                model=model,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cost_usd=round(cost, 6),
                retry_count=retries,
                detail=detail,
            )
        )
        return {
            "resume_profile": resume_profile,
            "job_profile": job_profile,
            "security_flags": flags,
            "step_logs": logs,
            "warnings": warnings,
        }

    return parser_node
