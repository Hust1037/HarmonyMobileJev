"""Safe trace discovery, replay loading, and image path resolution for the Web Workbench."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_SAFE_TRACE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_ALLOWED_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})


def _is_valid_trace_name(name: str) -> bool:
    return bool(name and name not in {".", ".."} and _SAFE_TRACE_NAME_RE.match(name))


def to_trace_file_url(trace_dir: Path, trace_name: str, raw_path: str | None) -> str | None:
    """Rewrite a local screenshot path inside `trace_dir` to `/api/traces/<name>/file/<rel>`."""
    if not raw_path or not _is_valid_trace_name(trace_name):
        return None
    p = Path(raw_path)
    base = trace_dir.resolve()
    candidates = [p] if p.is_absolute() else [trace_dir / p, Path.cwd() / p, trace_dir / "screenshots" / p.name]
    for cand in candidates:
        try:
            resolved = cand.resolve()
            if resolved.is_file() and resolved.is_relative_to(base):
                rel = resolved.relative_to(base).as_posix()
                return f"/api/traces/{trace_name}/file/{rel}"
        except Exception:
            continue
    return None


def resolve_trace_file(traces_root: Path, trace_name: str, rel_path: str) -> Path | None:
    """Strictly resolve an image file inside `<traces_root>/<trace_name>/`."""
    if not _is_valid_trace_name(trace_name) or not rel_path:
        return None
    clean_rel = rel_path.lstrip("/")
    if ".." in Path(clean_rel).parts:
        return None
    base = (traces_root / trace_name).resolve()
    if not base.is_dir() or not base.is_relative_to(traces_root.resolve()):
        return None
    try:
        target = (base / clean_rel).resolve()
        if not target.is_relative_to(base) or not target.is_file():
            return None
        if target.suffix.lower() not in _ALLOWED_IMAGE_EXTS:
            return None
        return target
    except Exception:
        return None


def list_traces(traces_root: Path, limit: int = 40) -> list[dict[str, Any]]:
    """List trace directories newest-first with lightweight metadata."""
    if not traces_root.is_dir():
        return []
    dirs = sorted(
        (p for p in traces_root.iterdir() if p.is_dir() and _is_valid_trace_name(p.name)),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    items: list[dict[str, Any]] = []
    for d in dirs[:limit]:
        summary_path = d / "summary.json"
        trace_path = d / "trace.jsonl"
        if not summary_path.is_file() and not trace_path.is_file():
            continue
        shots_dir = d / "screenshots"
        has_shots = shots_dir.is_dir() and any(
            f.suffix.lower() in _ALLOWED_IMAGE_EXTS for f in shots_dir.iterdir() if f.is_file()
        )
        if summary_path.is_file():
            try:
                data = json.loads(summary_path.read_text(encoding="utf-8"))
                metrics = data.get("metrics") or {}
                raw_steps = data.get("steps")
                steps_n = len(raw_steps) if isinstance(raw_steps, list) else int(data.get("total_steps") or 0)
                items.append(
                    {
                        "name": d.name,
                        "mode": str(data.get("mode") or ""),
                        "brain": str(data.get("brain") or ""),
                        "scenario": str(metrics.get("scenario") or ""),
                        "goal": str(data.get("goal") or "")[:90],
                        "steps": steps_n,
                        "duration_sec": round(float(data.get("total_duration_ms") or 0.0) / 1000.0, 1),
                        "findings_count": len(data.get("findings") or []),
                        "stop_reason": str(data.get("stop_reason") or ""),
                        "has_screenshots": has_shots,
                        "has_report": (d / "report.html").is_file(),
                    }
                )
                continue
            except Exception:
                pass
        # Fallback for partial/interrupted traces with only trace.jsonl
        line_count = 0
        try:
            with trace_path.open("r", encoding="utf-8") as fh:
                line_count = sum(1 for ln in fh if ln.strip())
        except Exception:
            pass
        items.append(
            {
                "name": d.name,
                "mode": "audit" if d.name.startswith("audit_") else "goal",
                "brain": "",
                "scenario": "",
                "goal": d.name,
                "steps": line_count,
                "duration_sec": 0.0,
                "findings_count": 0,
                "stop_reason": "partial",
                "has_screenshots": has_shots,
                "has_report": (d / "report.html").is_file(),
            }
        )
    return items


def rewrite_step_media_urls(trace_dir: Path, trace_name: str, step: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a serialized step dict with browser-accessible screenshot URLs."""
    out = dict(step)
    shot = out.get("screenshot_path")
    out["screenshot_url"] = to_trace_file_url(trace_dir, trace_name, str(shot)) if shot else None
    inspector = out.get("inspector")
    if isinstance(inspector, dict):
        ins_copy = dict(inspector)
        llm_info = ins_copy.get("llm")
        if isinstance(llm_info, dict):
            llm_copy = dict(llm_info)
            som_p = llm_copy.get("som_screenshot_path")
            llm_copy["som_screenshot_url"] = to_trace_file_url(trace_dir, trace_name, str(som_p)) if som_p else None
            ins_copy["llm"] = llm_copy
        out["inspector"] = ins_copy
    return out


def load_trace_detail(traces_root: Path, trace_name: str) -> dict[str, Any] | None:
    """Load `summary.json` + all `trace.jsonl` steps for replay, rewriting image URLs."""
    if not _is_valid_trace_name(trace_name):
        return None
    root_resolved = traces_root.resolve()
    trace_dir = (traces_root / trace_name).resolve()
    if not trace_dir.is_dir() or not trace_dir.is_relative_to(root_resolved):
        return None
    summary: dict[str, Any] = {}
    summary_path = trace_dir / "summary.json"
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}
    steps: list[dict[str, Any]] = []
    trace_path = trace_dir / "trace.jsonl"
    if trace_path.is_file():
        try:
            for ln in trace_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    steps.append(rewrite_step_media_urls(trace_dir, trace_name, json.loads(ln)))
        except Exception:
            pass
    if not steps and isinstance(summary.get("steps"), list):
        steps = [rewrite_step_media_urls(trace_dir, trace_name, s) for s in summary["steps"] if isinstance(s, dict)]

    findings: list[dict[str, Any]] = []
    for f in summary.get("findings") or []:
        if isinstance(f, dict):
            fc = dict(f)
            fc["screenshot_url"] = to_trace_file_url(trace_dir, trace_name, fc.get("screenshot_path"))
            findings.append(fc)

    return {
        "name": trace_name,
        "summary": {k: v for k, v in summary.items() if k != "steps"},
        "steps": steps,
        "findings": findings,
        "has_report": (trace_dir / "report.html").is_file(),
    }


__all__ = [
    "list_traces",
    "load_trace_detail",
    "resolve_trace_file",
    "rewrite_step_media_urls",
    "to_trace_file_url",
]
