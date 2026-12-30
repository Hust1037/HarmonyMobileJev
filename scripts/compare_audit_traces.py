#!/usr/bin/env python3
"""Summarize `traces/audit_*` runs into a Markdown Hybrid-vs-LLM benchmark table."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _load_row(summary_path: Path) -> dict[str, object] | None:
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if data.get("mode") != "audit":
        return None
    metrics = data.get("metrics") or {}
    goal = str(data.get("goal") or "")
    bundle = goal.split("：", 1)[-1].split("（", 1)[0].strip() if "：" in goal else goal[:32]
    raw_steps = data.get("steps")
    steps = len(raw_steps) if isinstance(raw_steps, list) else int(raw_steps or 0)
    dur_s = round(float(data.get("total_duration_ms") or 0.0) / 1000.0, 1)
    avg_d = round(float(data.get("avg_decide_ms") or 0.0))
    return {
        "dir": summary_path.parent.name,
        "bundle": bundle,
        "scenario": str(metrics.get("scenario") or "general"),
        "brain": str(data.get("brain") or ""),
        "steps": steps,
        "dur_s": dur_s,
        "avg_ms": avg_d,
        "jev_hit": f"{round(float(metrics.get('jev_hit_rate') or 0.0) * 100)}%",
        "llm_calls": int(metrics.get("llm_calls") or 0),
        "llm_tok": int(data.get("total_llm_tokens") or 0),
        "pages": int(metrics.get("unique_page_sigs") or data.get("visited_screens") or 0),
        "findings": len(data.get("findings") or []),
        "stop": str(data.get("stop_reason") or ""),
    }


def main(argv: list[str]) -> int:
    root = Path(argv[1]) if len(argv) > 1 else Path("traces")
    limit = int(argv[2]) if len(argv) > 2 else 12
    summaries = sorted(root.glob("audit_*/summary.json"), reverse=True)[:limit]
    rows = [r for p in summaries if (r := _load_row(p)) is not None]
    if not rows:
        print(f"No audit summary.json found under {root}")
        return 1
    print("| Trace | Bundle | Scenario | Brain | Steps | Time(s) | AvgDecide(ms) | JevHit | LLM Calls | LLM Tok | Pages | Findings | Stop |")
    print("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in rows:
        print(
            f"| {r['dir']} | {r['bundle']} | {r['scenario']} | {r['brain']} | {r['steps']} | "
            f"{r['dur_s']} | {r['avg_ms']} | {r['jev_hit']} | {r['llm_calls']} | "
            f"{r['llm_tok']} | {r['pages']} | {r['findings']} | {r['stop']} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
