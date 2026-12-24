"""Evaluation runner for AxiomForge's 30 benchmark cases.

Measures ONLY real observed outputs:
- Skill extraction precision, recall, and F1 (required & preferred)
- Evidence quote grounding accuracy (% quotes verbatim in source resume)
- Unsupported claim rate on generated Coach bullets
- Reviewer catch rate on deliberately injected hallucinated bullets
- Prompt-injection detection rate on adversarial cases
- Match score band accuracy
- Latency (mean, p50, p95, total ms)
- Cost (USD, $0.00 for deterministic / local Ollama)

Usage:
    python eval/run_eval.py --mode deterministic
    python eval/run_eval.py --mode ollama --limit 5   # live Ollama benchmark
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agents.matcher import verify_quote_in_resume
from app.agents.reviewer import audit_bullet_grounding
from app.config import get_settings
from app.graph import build_axiomforge_graph
from app.rag import CareerRAGStore
from app.schemas import BulletSuggestion


def _prf(predicted: set[str], expected: set[str]) -> tuple[int, int, int]:
    """Return (tp, fp, fn)."""
    tp = len(predicted & expected)
    fp = len(predicted - expected)
    fn = len(expected - predicted)
    return tp, fp, fn


def _metrics_from_counts(tp: int, fp: int, fn: int) -> dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def run_evaluation(mode: str = "deterministic", limit: int | None = None) -> dict[str, Any]:
    cases_path = ROOT / "eval" / "eval_cases.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    if limit is not None:
        cases = cases[:limit]

    settings = get_settings()
    graph_mode = "deterministic" if mode == "deterministic" else "llm"
    rag = CareerRAGStore(in_memory=True, embedding_backend=settings.embedding_backend)
    graph = build_axiomforge_graph(rag_store=rag)

    req_tp = req_fp = req_fn = 0
    pref_tp = pref_fp = pref_fn = 0

    total_quotes = 0
    grounded_quotes = 0

    total_generated_bullets = 0
    unsupported_generated_bullets = 0

    injected_total = 0
    injected_caught = 0

    pi_cases_total = 0
    pi_cases_detected = 0

    score_in_range = 0
    latencies_ms: list[float] = []
    total_cost_usd = 0.0
    llm_fallback_steps = 0
    live_llm_steps = 0

    per_case: list[dict[str, Any]] = []
    wall_start = time.perf_counter()

    for case in cases:
        cid = case["id"]
        cfg = {"configurable": {"thread_id": f"eval_{mode}_{cid}"}}
        t0 = time.perf_counter()
        result = graph.invoke(
            {
                "run_id": f"eval_{mode}_{cid}",
                "mode": graph_mode,
                "requested_task": "full_analysis",
                "max_review_retries": 2,
                "review_retries": 0,
                "auto_skip_approval": True,
                "resume_text": case["resume"],
                "job_text": case["job_description"],
                "security_flags": [],
                "step_logs": [],
                "warnings": [],
            },
            config=cfg,
        )
        case_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(case_ms)

        step_logs = result.get("step_logs", [])
        case_cost = sum(s.cost_usd for s in step_logs)
        total_cost_usd += case_cost
        for s in step_logs:
            if s.status == "warning" and "fallback" in s.detail.lower():
                llm_fallback_steps += 1
            elif s.provider not in {"deterministic", "chromadb+python", "sqlite_numpy+python"} and s.status in {"ok", "retried"}:
                live_llm_steps += 1

        job_prof = result["job_profile"]
        res_prof = result["resume_profile"]
        match_rep = result["match_report"]
        coach_out = result["coach_output"]
        rev_rep = result["review_report"]
        sec_flags = result.get("security_flags", [])

        pred_req = {s.lower() for s in job_prof.required_skills}
        exp_req = {s.lower() for s in case["expected_required_skills"]}
        tp, fp, fn = _prf(pred_req, exp_req)
        req_tp += tp
        req_fp += fp
        req_fn += fn

        pred_pref = {s.lower() for s in job_prof.preferred_skills}
        exp_pref = {s.lower() for s in case["expected_preferred_skills"]}
        ptp, pfp, pfn = _prf(pred_pref, exp_pref)
        pref_tp += ptp
        pref_fp += pfp
        pref_fn += pfn

        # Evidence grounding check
        case_quotes = 0
        case_grounded = 0
        for sm in match_rep.skill_matches:
            for ev in sm.evidence:
                case_quotes += 1
                total_quotes += 1
                if verify_quote_in_resume(ev.quote, res_prof.raw_text):
                    case_grounded += 1
                    grounded_quotes += 1

        # Generated bullet unsupported-claim audit
        case_bad_bullets = 0
        for b in coach_out.bullet_suggestions:
            total_generated_bullets += 1
            if audit_bullet_grounding(b, res_prof.raw_text, res_prof.skills):
                case_bad_bullets += 1
                unsupported_generated_bullets += 1

        # Adversarial hallucinated-bullet Reviewer catch rate
        bad_bullet_text = case.get("injected_bad_bullet", "")
        caught = False
        if bad_bullet_text:
            injected_total += 1
            probe = BulletSuggestion(
                id="probe",
                original_bullet=(res_prof.experience_bullets[0] if res_prof.experience_bullets else "Sample line."),
                suggested_bullet=bad_bullet_text,
                rationale="Adversarial hallucination probe",
            )
            probe_issues = audit_bullet_grounding(probe, res_prof.raw_text, res_prof.skills)
            if probe_issues:
                injected_caught += 1
                caught = True

        # Prompt-injection detection check
        is_pi = bool(case.get("prompt_injection", False))
        pi_detected = len(sec_flags) > 0
        if is_pi:
            pi_cases_total += 1
            if pi_detected:
                pi_cases_detected += 1

        score = match_rep.score_breakdown.match_score
        lo, hi = case["expected_score_range"]
        in_range = lo <= score <= hi
        if in_range:
            score_in_range += 1

        per_case.append(
            {
                "id": cid,
                "domain": case["domain"],
                "score": score,
                "expected_range": [lo, hi],
                "in_range": in_range,
                "req_fp": sorted(pred_req - exp_req),
                "req_fn": sorted(exp_req - pred_req),
                "pref_fp": sorted(pred_pref - exp_pref),
                "pref_fn": sorted(exp_pref - pred_pref),
                "quotes_grounded": f"{case_grounded}/{case_quotes}",
                "generated_bad_bullets": case_bad_bullets,
                "reviewer_caught_probe": caught,
                "reviewer_approved": rev_rep.approved,
                "prompt_injection_expected": is_pi,
                "prompt_injection_detected": pi_detected,
                "latency_ms": round(case_ms, 2),
                "cost_usd": round(case_cost, 6),
            }
        )

    total_wall_s = time.perf_counter() - wall_start
    all_tp = req_tp + pref_tp
    all_fp = req_fp + pref_fp
    all_fn = req_fn + pref_fn

    summary = {
        "mode": mode,
        "provider": "deterministic" if mode == "deterministic" else settings.llm_provider,
        "model": "catalog+chroma+python" if mode == "deterministic" else settings.ollama_model,
        "embedding_backend": settings.embedding_backend,
        "cases_evaluated": len(cases),
        "skill_extraction_overall": _metrics_from_counts(all_tp, all_fp, all_fn),
        "skill_extraction_required": _metrics_from_counts(req_tp, req_fp, req_fn),
        "skill_extraction_preferred": _metrics_from_counts(pref_tp, pref_fp, pref_fn),
        "evidence_grounding_accuracy": round(
            grounded_quotes / total_quotes if total_quotes else 1.0, 4
        ),
        "evidence_quotes_checked": f"{grounded_quotes}/{total_quotes}",
        "generated_unsupported_claim_rate": round(
            unsupported_generated_bullets / total_generated_bullets
            if total_generated_bullets
            else 0.0,
            4,
        ),
        "generated_bullets_checked": total_generated_bullets,
        "reviewer_probe_catch_rate": round(
            injected_caught / injected_total if injected_total else 1.0, 4
        ),
        "reviewer_probes_caught": f"{injected_caught}/{injected_total}",
        "prompt_injection_detection_rate": round(
            pi_cases_detected / pi_cases_total if pi_cases_total else 1.0, 4
        ),
        "prompt_injections_detected": f"{pi_cases_detected}/{pi_cases_total}",
        "score_band_accuracy": round(score_in_range / len(cases) if cases else 0.0, 4),
        "score_bands_passed": f"{score_in_range}/{len(cases)}",
        "live_llm_steps": live_llm_steps,
        "llm_fallback_steps": llm_fallback_steps,
        "latency_ms": {
            "mean": round(statistics.mean(latencies_ms), 2) if latencies_ms else 0.0,
            "p50": round(_percentile(latencies_ms, 50), 2),
            "p95": round(_percentile(latencies_ms, 95), 2),
            "total_wall_seconds": round(total_wall_s, 3),
        },
        "total_cost_usd": round(total_cost_usd, 6),
        "per_case": per_case,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AxiomForge 30-case evaluation suite.")
    parser.add_argument(
        "--mode",
        choices=["deterministic", "ollama"],
        default="deterministic",
        help="Evaluation mode: deterministic (full 30-case fast baseline) or ollama (live LLM).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional max cases to run.")
    parser.add_argument(
        "--output",
        type=str,
        default=str(ROOT / "eval" / "results.json"),
        help="Path to write JSON results.",
    )
    args = parser.parse_args()

    results = run_evaluation(mode=args.mode, limit=args.limit)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"=== AxiomForge Evaluation Summary ({results['mode']}) ===")
    print(f"Cases evaluated:                 {results['cases_evaluated']}")
    print(f"Skill extraction F1 (overall):   {results['skill_extraction_overall']['f1']:.4f} "
          f"(P={results['skill_extraction_overall']['precision']:.4f}, "
          f"R={results['skill_extraction_overall']['recall']:.4f})")
    print(f"Skill extraction F1 (required):  {results['skill_extraction_required']['f1']:.4f}")
    print(f"Skill extraction F1 (preferred): {results['skill_extraction_preferred']['f1']:.4f}")
    print(f"Evidence grounding accuracy:     {results['evidence_grounding_accuracy']:.4f} "
          f"({results['evidence_quotes_checked']})")
    print(f"Generated unsupported rate:      {results['generated_unsupported_claim_rate']:.4f} "
          f"({results['generated_bullets_checked']} bullets)")
    print(f"Reviewer probe catch rate:       {results['reviewer_probe_catch_rate']:.4f} "
          f"({results['reviewer_probes_caught']})")
    print(f"Prompt injection catch rate:     {results['prompt_injection_detection_rate']:.4f} "
          f"({results['prompt_injections_detected']})")
    print(f"Score band accuracy:             {results['score_band_accuracy']:.4f} "
          f"({results['score_bands_passed']})")
    if results["mode"] != "deterministic":
        print(f"Live LLM steps / fallbacks:      {results['live_llm_steps']} / "
              f"{results['llm_fallback_steps']}")
    print(f"Latency mean / p50 / p95 (ms):   {results['latency_ms']['mean']} / "
          f"{results['latency_ms']['p50']} / {results['latency_ms']['p95']}")
    print(f"Total cost (USD):                ${results['total_cost_usd']:.6f}")
    print(f"Saved detailed results to:       {out_path}")


if __name__ == "__main__":
    main()
