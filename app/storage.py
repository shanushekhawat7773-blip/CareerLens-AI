"""Persistent storage for human-approved resume bullets and JSONL telemetry logs."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from app.config import get_settings
from app.schemas import ApprovedBulletRecord, StepLog

_LOCK = threading.Lock()


def _resolve_path(custom_path: str | Path | None, default_attr: str) -> Path:
    if custom_path is not None:
        return Path(custom_path)
    return Path(getattr(get_settings(), default_attr))


def load_approved_bullets(path: str | Path | None = None) -> list[ApprovedBulletRecord]:
    """Load all persisted human-approved resume bullets."""
    target = _resolve_path(path, "approved_bullets_path")
    if not target.exists():
        return []
    with _LOCK:
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []
    if not isinstance(raw, list):
        return []
    return [ApprovedBulletRecord.model_validate(item) for item in raw]


def save_approved_bullets(
    records: list[ApprovedBulletRecord],
    path: str | Path | None = None,
) -> list[ApprovedBulletRecord]:
    """Atomically append approved bullets to disk (idempotent by run_id + bullet_id)."""
    if not records:
        return []
    target = _resolve_path(path, "approved_bullets_path")
    target.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        existing: list[dict] = []
        if target.exists():
            try:
                loaded = json.loads(target.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    existing = loaded
            except (json.JSONDecodeError, OSError):
                existing = []
        seen_keys = {(item.get("run_id"), item.get("bullet_id")) for item in existing}
        for rec in records:
            key = (rec.run_id, rec.bullet_id)
            if key not in seen_keys:
                existing.append(rec.model_dump())
                seen_keys.add(key)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(target)
    return records


def append_run_log(
    run_id: str,
    step_logs: list[StepLog],
    total_duration_ms: float,
    total_cost_usd: float,
    route: str,
    status: str,
    path: str | Path | None = None,
) -> None:
    """Append a structured run summary entry to the JSONL audit log."""
    target = _resolve_path(path, "run_log_path")
    target.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "run_id": run_id,
        "status": status,
        "route": route,
        "total_duration_ms": round(total_duration_ms, 2),
        "total_cost_usd": round(total_cost_usd, 6),
        "steps": [s.model_dump() for s in step_logs],
    }
    with _LOCK:
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_run_logs(limit: int = 50, path: str | Path | None = None) -> list[dict]:
    """Read the most recent run telemetry records."""
    target = _resolve_path(path, "run_log_path")
    if not target.exists():
        return []
    with _LOCK:
        lines = target.read_text(encoding="utf-8").splitlines()
    records: list[dict] = []
    for line in reversed(lines[-limit:]):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records
