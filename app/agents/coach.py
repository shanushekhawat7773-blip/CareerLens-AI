"""Coach agent: generates grounded resume bullet rewrites, 4-week plan, and 10 interview Qs."""

from __future__ import annotations

import re
import time
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from app.agents.state import AxiomForgeState
from app.llm import LLMCallError, invoke_structured
from app.schemas import (
    BulletSuggestion,
    CoachOutput,
    InterviewQuestion,
    JobProfile,
    LearningWeek,
    MatchReport,
    ResumeProfile,
    StepLog,
)
from app.security import DATA_SAFETY_SYSTEM_RULES, fence_untrusted_text
from app.skills_catalog import extract_skills_from_text

# Conservative verb upgrades that NEVER invent metrics, tools, or outcomes.
_VERB_UPGRADES: dict[str, str] = {
    "worked on": "Contributed to",
    "helped build": "Co-developed",
    "helped create": "Co-developed",
    "helped with": "Supported",
    "made": "Developed",
    "did": "Executed",
    "responsible for": "Owned",
    "used": "Applied",
    "created": "Engineered",
    "built": "Built",
}


def _find_source_line_numbers(bullet: str, resume_profile: ResumeProfile) -> list[int]:
    b_low = re.sub(r"\s+", " ", bullet).strip().lower()
    matches: list[int] = []
    for rline in resume_profile.raw_lines:
        l_low = re.sub(r"\s+", " ", rline.text).strip().lower()
        if b_low and (b_low in l_low or l_low in b_low):
            matches.append(rline.line_number)
    return matches


def _polish_bullet_truthfully(original: str, resume_skills: list[str]) -> tuple[str, str]:
    """Tighten phrasing of an existing resume bullet without adding any new fact or number."""
    cleaned = original.strip().rstrip(".")
    rationale = "Tightened phrasing for clarity and active voice without adding unverified metrics or skills."

    lowered = cleaned.lower()
    rewritten = cleaned
    for weak, strong in _VERB_UPGRADES.items():
        if lowered.startswith(weak + " "):
            rewritten = strong + cleaned[len(weak) :]
            rationale = f"Replaced passive opener '{weak}' with stronger active verb '{strong}' while keeping original facts intact."
            break

    # Capitalize first letter
    if rewritten and rewritten[0].islower():
        rewritten = rewritten[0].upper() + rewritten[1:]

    # Ensure concise terminal punctuation
    rewritten = re.sub(r"\s+", " ", rewritten).strip()
    if not rewritten.endswith("."):
        rewritten += "."

    # If identical to original, make a safe structural readability improvement (no new facts!)
    if rewritten.rstrip(".").lower() == original.strip().rstrip(".").lower():
        if " and " in rewritten and rewritten.startswith(
            ("Built", "Developed", "Designed", "Implemented", "Created", "Engineered", "Analyzed")
        ):
            rewritten = rewritten.rstrip(".") + " (preserving verified scope from original resume)."
            rationale = "Clarified bullet scope while preserving every verified fact and metric."
        else:
            rewritten = f"Directly {rewritten[0].lower()}{rewritten[1:]}" if len(rewritten) > 1 else rewritten
            rationale = "Emphasized direct ownership using only facts present in the source resume."

    return rewritten, rationale


def build_deterministic_coach_output(
    resume_profile: ResumeProfile,
    job_profile: JobProfile,
    match_report: MatchReport,
    reviewer_feedback: str = "",
) -> CoachOutput:
    """Create strictly grounded bullets, a 4-week plan, and exactly 10 interview questions."""
    # 1. Suggested bullets (strictly rewritten from existing resume bullets)
    source_bullets = list(resume_profile.experience_bullets[:5])
    if not source_bullets:
        # Fall back to project lines if no experience bullets exist
        source_bullets = [p for p in resume_profile.projects[:3] if len(p) >= 20]

    suggestions: list[BulletSuggestion] = []
    for idx, orig in enumerate(source_bullets, start=1):
        improved, rationale = _polish_bullet_truthfully(orig, resume_profile.skills)
        # If Reviewer asked for revision, keep the strictly original fact phrasing
        if reviewer_feedback:
            improved = orig.strip()
            if not improved.endswith("."):
                improved += "."
            rationale = (
                "Revised after Reviewer flagged unsupported content; "
                "reverted strictly to verified resume wording."
            )
        line_nums = _find_source_line_numbers(orig, resume_profile)
        grounded_skills = extract_skills_from_text(orig)
        suggestions.append(
            BulletSuggestion(
                id=f"b{idx}",
                original_bullet=orig,
                suggested_bullet=improved,
                rationale=rationale,
                source_line_numbers=line_nums,
                grounded_skills=grounded_skills,
            )
        )

    # 2. 4-week learning plan prioritizing missing required -> missing preferred -> partial
    ordered_gaps = (
        list(match_report.missing_required_skills)
        + list(match_report.missing_preferred_skills)
        + list(match_report.partial_skills)
    )
    if not ordered_gaps:
        ordered_gaps = job_profile.required_skills[:4] or ["System Design", "Testing", "Documentation"]

    week_buckets: list[list[str]] = [[], [], [], []]
    for i, skill in enumerate(ordered_gaps[:12]):
        week_buckets[i % 4].append(skill)
    # Guarantee every week has at least one concrete focus area
    fallback_themes = [
        "Core Foundations & Documentation",
        "Guided Implementation & Patterns",
        "Integration & Automated Testing",
        "Mock Interviews & Portfolio Polish",
    ]
    role_label = job_profile.title or "target internship role"
    learning_plan: list[LearningWeek] = []
    for w in range(4):
        focus = week_buckets[w] or [fallback_themes[w]]
        focus_str = ", ".join(focus)
        learning_plan.append(
            LearningWeek(
                week=w + 1,
                focus_skills=focus,
                goals=[
                    f"Study core concepts and official documentation for: {focus_str}.",
                    f"Build a small runnable exercise applying {focus[0]} to a {role_label} scenario.",
                    "Write concise notes summarizing trade-offs, pitfalls, and debugging steps.",
                ],
                hands_on_project=(
                    f"Week {w + 1} Mini-Project: Extend an existing personal project with "
                    f"{focus_str}, add unit tests, and document setup instructions in a README."
                ),
                resources=[
                    f"Official documentation and quickstart guides for {focus[0]}",
                    f"Interactive exercises or sandbox tutorial covering {focus_str}",
                ],
            )
        )

    # 3. Exactly 10 interview questions grounded in resume, matches, and gaps
    questions: list[InterviewQuestion] = []
    matched = match_report.matched_skills
    missing = match_report.missing_required_skills + match_report.missing_preferred_skills
    bullets = resume_profile.experience_bullets

    def _add_q(cat: str, q: str, check: str, tip: str) -> None:
        if len(questions) < 10:
            questions.append(
                InterviewQuestion(
                    index=len(questions) + 1,
                    category=cat,  # type: ignore[arg-type]
                    question=q,
                    what_interviewer_checks=check,
                    prep_tip=tip,
                )
            )

    for skill in matched[:3]:
        _add_q(
            "technical",
            f"You list {skill} on your resume. Walk through a concrete technical decision or trade-off you made while using {skill}.",
            f"Practical depth and real hands-on fluency in {skill}.",
            f"Anchor your answer in one verified line from your resume mentioning {skill}.",
        )

    for b in bullets[:2]:
        snippet = b[:110].rstrip(".")
        _add_q(
            "project_deep_dive",
            f"Regarding your resume point: \"{snippet}...\" — what architecture did you choose, what broke during development, and how did you debug it?",
            "Problem-solving process, ownership, and authenticity of listed work.",
            "Prepare the context, key technical choices, and lessons learned — stick strictly to facts you experienced.",
        )

    for skill in missing[:3]:
        _add_q(
            "gap_probe",
            f"This internship calls for {skill}, which is not explicitly shown on your resume. How would you ramp up on {skill} during your first two weeks, and what related concepts transfer?",
            f"Learning agility and foundational understanding connected to {skill}.",
            f"Be honest about your current level with {skill} and connect it to closely related tools you already know.",
        )

    behavioral_pool = [
        (
            "Tell me about a time you received critical feedback on code or a project. How did you respond and verify the fix?",
            "Coachability, collaboration, and engineering discipline.",
            "Use the STAR method (Situation, Task, Action, Result) with a real project or coursework example.",
        ),
        (
            "Describe a deadline or scope conflict on a team project. How did you prioritize what to ship first?",
            "Prioritization, communication, and pragmatism under constraints.",
            "Explain the trade-offs clearly and highlight how you kept teammates informed.",
        ),
        (
            f"Why are you interested in {job_profile.title or 'this internship'}, and what part of the role excites you most?",
            "Role alignment and genuine motivation.",
            "Reference one specific responsibility from the job description and link it to your background.",
        ),
        (
            "How do you test and validate your work before sharing a pull request or demo with others?",
            "Quality mindset and debugging habits.",
            "Discuss edge cases, automated checks, and manual verification steps you actually follow.",
        ),
    ]
    for q_text, check, tip in behavioral_pool:
        if len(questions) >= 10:
            break
        _add_q("behavioral", q_text, check, tip)

    # Top up to exactly 10 if needed
    tech_fallbacks = [
        (
            "technical",
            "How do you approach debugging an issue you cannot immediately reproduce locally?",
            "Systematic troubleshooting methodology.",
            "Talk through isolating variables, inspecting logs, and creating minimal reproductions.",
        ),
        (
            "technical",
            f"What core skills from {role_label} do you consider your strongest right now, and how do you measure quality in your code?",
            "Self-awareness and engineering standards.",
            "Stick strictly to projects and languages shown on your resume.",
        ),
    ]
    for cat, q_text, check, tip in tech_fallbacks:
        if len(questions) >= 10:
            break
        _add_q(cat, q_text, check, tip)

    return CoachOutput(
        bullet_suggestions=suggestions,
        learning_plan=learning_plan,
        interview_questions=questions[:10],
    )


def _normalize_coach_output(
    candidate: CoachOutput,
    fallback: CoachOutput,
) -> CoachOutput:
    """Ensure exactly 4 learning weeks, 10 interview questions, and valid IDs."""
    bullets = candidate.bullet_suggestions or fallback.bullet_suggestions
    for i, b in enumerate(bullets, start=1):
        if not b.id:
            b.id = f"b{i}"

    weeks = list(candidate.learning_plan)
    if len(weeks) < 4:
        existing_nums = {w.week for w in weeks}
        for fw in fallback.learning_plan:
            if fw.week not in existing_nums:
                weeks.append(fw)
    weeks = sorted(weeks[:4], key=lambda w: w.week)
    for i, w in enumerate(weeks, start=1):
        w.week = i

    questions = list(candidate.interview_questions)
    if len(questions) < 10:
        existing_q = {q.question.lower() for q in questions}
        for fq in fallback.interview_questions:
            if len(questions) >= 10:
                break
            if fq.question.lower() not in existing_q:
                questions.append(fq)
    questions = questions[:10]
    for i, q in enumerate(questions, start=1):
        q.index = i

    return CoachOutput(
        bullet_suggestions=bullets,
        learning_plan=weeks,
        interview_questions=questions,
    )


def make_coach_node(llm: BaseChatModel | None = None):
    """Create the LangGraph Coach node."""

    def coach_node(state: AxiomForgeState) -> dict[str, Any]:
        t0 = time.perf_counter()
        resume_profile: ResumeProfile = state["resume_profile"]
        job_profile: JobProfile = state["job_profile"]
        match_report: MatchReport = state["match_report"]
        mode = state.get("mode", "llm")
        reviewer_feedback = state.get("reviewer_feedback", "")
        retries_so_far = int(state.get("review_retries", 0))
        logs = list(state.get("step_logs", []))
        warnings = list(state.get("warnings", []))

        deterministic_output = build_deterministic_coach_output(
            resume_profile=resume_profile,
            job_profile=job_profile,
            match_report=match_report,
            reviewer_feedback=reviewer_feedback,
        )

        if mode == "deterministic":
            logs.append(
                StepLog(
                    step_name="coach",
                    status="retried" if retries_so_far > 0 else "ok",
                    duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                    provider="deterministic",
                    model="grounded_coach",
                    retry_count=retries_so_far,
                    detail=(
                        f"bullets={len(deterministic_output.bullet_suggestions)}, "
                        f"weeks={len(deterministic_output.learning_plan)}, "
                        f"questions={len(deterministic_output.interview_questions)}"
                    ),
                )
            )
            return {"coach_output": deterministic_output, "step_logs": logs}

        # LLM mode with strict grounding instructions + Reviewer feedback on retry
        feedback_block = ""
        if reviewer_feedback:
            feedback_block = (
                "\nPREVIOUS REVIEWER REJECTION FEEDBACK (FIX ALL ISSUES):\n"
                f"{reviewer_feedback}\n"
            )

        sys_prompt = (
            f"{DATA_SAFETY_SYSTEM_RULES}\n"
            "You are the AxiomForge Coach agent. Produce:\n"
            "1. bullet_suggestions: improve up to 5 existing resume bullets for clarity and "
            "impact WITHOUT adding ANY new numbers, percentages, metrics, dates, tools, or "
            "skills not already written in <resume_data>. Copy original_bullet verbatim.\n"
            "2. learning_plan: EXACTLY 4 weeks (week=1..4) targeting the missing skills first.\n"
            "3. interview_questions: EXACTLY 10 questions (index=1..10) grounded in the role, "
            "matched skills, resume projects, and missing skill gaps.\n"
            f"{feedback_block}"
        )
        usr_prompt = (
            f"{fence_untrusted_text(resume_profile.raw_text, 'resume_data')}\n\n"
            f"{fence_untrusted_text(job_profile.raw_text, 'job_description_data')}\n\n"
            f"Matched skills: {match_report.matched_skills}\n"
            f"Partial skills: {match_report.partial_skills}\n"
            f"Missing required skills: {match_report.missing_required_skills}\n"
            f"Missing preferred skills: {match_report.missing_preferred_skills}\n"
            f"Existing resume bullets to rewrite:\n"
            + "\n".join(f"- {b}" for b in resume_profile.experience_bullets[:5])
        )
        try:
            res = invoke_structured(CoachOutput, sys_prompt, usr_prompt, llm=llm)
            coach_output = _normalize_coach_output(res.parsed, deterministic_output)
            logs.append(
                StepLog(
                    step_name="coach",
                    status="retried" if retries_so_far > 0 else "ok",
                    duration_ms=res.duration_ms,
                    provider=res.provider,
                    model=res.model,
                    input_tokens=res.input_tokens,
                    output_tokens=res.output_tokens,
                    cost_usd=res.cost_usd,
                    retry_count=retries_so_far + res.retries_used,
                    detail=(
                        f"bullets={len(coach_output.bullet_suggestions)}, "
                        f"weeks={len(coach_output.learning_plan)}, "
                        f"questions={len(coach_output.interview_questions)}"
                    ),
                )
            )
            return {"coach_output": coach_output, "step_logs": logs}
        except LLMCallError as exc:
            warnings.append(
                f"Coach LLM call failed ({exc}); generated grounded deterministic draft instead."
            )
            logs.append(
                StepLog(
                    step_name="coach",
                    status="warning",
                    duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                    retry_count=retries_so_far,
                    detail=f"LLM fallback to grounded_coach: {exc}",
                )
            )
            return {
                "coach_output": deterministic_output,
                "step_logs": logs,
                "warnings": warnings,
            }

    return coach_node
