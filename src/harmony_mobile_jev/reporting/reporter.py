"""Execution trace persistence (JSONL) and standalone HTML visual report."""

from __future__ import annotations

import html
import json
import shutil
from pathlib import Path

from ..core.models import RunResult

_RUN_ARTIFACT_FILES = ("trace.jsonl", "summary.json", "report.html", "jev_records.jsonl")
_RUN_ARTIFACT_DIRS = ("screenshots",)


def format_duration_ms(ms: float) -> str:
    """Format elapsed milliseconds into concise human-readable duration (`850ms` / `12.4s` / `4m00.7s`)."""
    val = max(0.0, float(ms or 0.0))
    if val < 1000.0:
        return f"{val:.0f}ms"
    sec = val / 1000.0
    if sec < 60.0:
        return f"{sec:.2f}s" if sec < 10.0 else f"{sec:.1f}s"
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins}m{rem:04.1f}s ({sec:.1f}s)"


def reset_run_artifacts(trace_dir: Path) -> None:
    """Drop artifacts left by a previous run so a reused `--trace-dir` cannot mix two runs.

    `summary.json` / `report.html` / `jev_records.jsonl` / `screenshots/` are only written when
    a run finishes, so a run that dies mid-way leaves the previous run's summary sitting next
    to its own `trace.jsonl`.
    """
    trace_dir.mkdir(parents=True, exist_ok=True)
    for name in _RUN_ARTIFACT_FILES:
        path = trace_dir / name
        if path.is_file():
            path.unlink()
    for name in _RUN_ARTIFACT_DIRS:
        path = trace_dir / name
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)


def write_run_artifacts(result: RunResult, trace_dir: Path) -> None:
    trace_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = trace_dir / "trace.jsonl"
    html_path = trace_dir / "report.html"

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for step in result.steps:
            fh.write(json.dumps(step.to_dict(), ensure_ascii=False) + "\n")

    result.trace_jsonl_path = str(jsonl_path)
    result.report_html_path = str(html_path)

    summary_path = trace_dir / "summary.json"
    summary_path.write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    html_path.write_text(_render_html_report(result), encoding="utf-8")


def _render_html_report(result: RunResult) -> str:
    findings_rows = []
    for f in result.findings:
        sev_cls = f.severity.lower()
        findings_rows.append(
            f"<tr>"
            f"<td>#{f.step}</td>"
            f"<td><span class='badge {sev_cls}'>{html.escape(f.severity)}</span></td>"
            f"<td><code>{html.escape(f.category)}</code></td>"
            f"<td>{f.probability:.2f}</td>"
            f"<td>{html.escape(f.evidence)}</td>"
            f"<td>{html.escape(f.rule_ref)}</td>"
            f"</tr>"
        )
    findings_html = (
        "\n".join(findings_rows)
        if findings_rows
        else "<tr><td colspan='6' class='muted'>未检出异常合规风险</td></tr>"
    )

    step_rows = []
    for s in result.steps:
        act = s.action
        target_str = (
            f"idx={act.target_index}"
            + (f" ({s.target_label})" if s.target_label else "")
            if act.target_index is not None
            else (act.bundle_name or "-")
        )
        dump_html = ""
        if s.screen_dump:
            dump_body = html.escape("\n".join(s.screen_dump))
            dump_html = (
                f"<details style='margin-top:4px'><summary class='muted' style='cursor:pointer'>"
                f"查看本步 dump ({len(s.screen_dump)} 项)</summary>"
                f"<pre style='margin:4px 0 0;font-size:11px;max-height:220px;overflow:auto;"
                f"background:#f8fafc;padding:6px;border-radius:4px'>{dump_body}</pre></details>"
            )
        nouls_str = ", ".join(f"{k}={v:.2f}" for k, v in s.jev_nouls.items()) or "-"
        alerts_str = ", ".join(a.rule_id for a in s.sanitizer_alerts) or "-"
        srv_part = f" / srv {s.server_decide_ms:.0f}ms" if s.server_decide_ms is not None else ""
        step_rows.append(
            f"<tr>"
            f"<td>#{s.step}</td>"
            f"<td><code>{html.escape(s.foreground_bundle or '-')}</code><br>"
            f"<span class='muted'>fp:{s.screen_fingerprint} ({s.element_count} els)</span>{dump_html}</td>"
            f"<td><strong>{html.escape(act.action.value)}</strong> ({html.escape(target_str)})"
            f"<br><span class='muted'>{html.escape(act.source)} · conf={act.confidence:.2f}"
            f"{(' · ' + html.escape(act.note)) if act.note else ''}</span></td>"
            f"<td>obs {s.observe_ms:.0f}ms / decide {s.decide_ms:.0f}ms{srv_part} / exec {s.execute_ms:.0f}ms</td>"
            f"<td><code>{html.escape(nouls_str)}</code></td>"
            f"<td><code>{html.escape(alerts_str)}</code></td>"
            f"</tr>"
        )

    avg_srv_str = f"{result.avg_server_decide_ms:.0f}ms" if result.avg_server_decide_ms is not None else "-"
    dur_str = format_duration_ms(result.total_duration_ms)
    tb = result.timing_breakdown or {}
    dur_parts: list[str] = []
    if tb:
        if float(tb.get("init_ms", 0.0) or 0.0) > 0:
            dur_parts.append(f"初始化 {format_duration_ms(float(tb['init_ms']))}")
        dur_parts.append(f"观测 {format_duration_ms(float(tb.get('observe_ms', 0.0) or 0.0))}")
        if float(tb.get("jev_ms", 0.0) or 0.0) > 0:
            dur_parts.append(f"Jev {format_duration_ms(float(tb['jev_ms']))}")
        if float(tb.get("llm_ms", 0.0) or 0.0) > 0:
            dur_parts.append(f"LLM {format_duration_ms(float(tb['llm_ms']))}")
        dur_parts.append(f"执行 {format_duration_ms(float(tb.get('execute_ms', 0.0) or 0.0))}")
        if float(tb.get("sleep_ms", 0.0) or 0.0) > 0:
            dur_parts.append(f"等待 {format_duration_ms(float(tb['sleep_ms']))}")
    dur_sub = f"（{' · '.join(dur_parts)}）" if dur_parts else ""
    completed_reasons = {"audit_completed", "clipboard_bait_observed"}
    is_completed = (not result.stop_reason) or (result.stop_reason in completed_reasons)
    status_cls = "completed" if is_completed else "stopped"
    status_lbl = "已完成" if is_completed else "未完整结束"
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>Harmony MobileJev Report</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 28px; }}
    .wrap {{ max-width: 1180px; margin: 0 auto; }}
    h1 {{ margin: 0 0 6px; font-size: 24px; }}
    .sub {{ color: #64748b; margin-bottom: 20px; font-size: 14px; }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr)); gap: 14px; margin-bottom: 22px; }}
    .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px; }}
    .kpi-v {{ font-size: 26px; font-weight: 700; color: #2563eb; }}
    .kpi-l {{ font-size: 12px; color: #64748b; margin-top: 4px; }}
    h2 {{ font-size: 16px; margin: 22px 0 10px; }}
    table {{ width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; overflow: hidden; font-size: 13px; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #f1f5f9; text-align: left; vertical-align: top; }}
    th {{ background: #0f172a; color: #fff; font-weight: 600; }}
    code {{ background: #f1f5f9; padding: 2px 5px; border-radius: 4px; font-size: 12px; }}
    .muted {{ color: #64748b; font-size: 12px; }}
    .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: 11px; }}
    .badge.high {{ background: #fef2f2; color: #dc2626; border: 1px solid #fecaca; }}
    .badge.medium {{ background: #fffbeb; color: #d97706; border: 1px solid #fde68a; }}
    .badge.low {{ background: #eff6ff; color: #2563eb; border: 1px solid #bfdbfe; }}
    .badge.completed {{ background: #ecfdf5; color: #059669; border: 1px solid #a7f3d0; }}
    .badge.stopped {{ background: #fffbeb; color: #d97706; border: 1px solid #fde68a; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Harmony MobileJev 执行与安全审计报告</h1>
    <div class="sub">模式：<code>{html.escape(result.mode)}</code> · 决策大脑：<code>{html.escape(result.brain)}</code> · 目标：{html.escape(result.goal)} · 终止原因：<code>{html.escape(result.stop_reason)}</code> <span class='badge {status_cls}'>{status_lbl}</span></div>
    <div class="kpis">
      <div class="card"><div class="kpi-v">{len(result.steps)}</div><div class="kpi-l">执行步数</div></div>
      <div class="card"><div class="kpi-v">{html.escape(dur_str)}</div><div class="kpi-l">端到端完成耗时{html.escape(dur_sub)}</div></div>
      <div class="card"><div class="kpi-v">{result.visited_screens}</div><div class="kpi-l">覆盖唯一页面数</div></div>
      <div class="card"><div class="kpi-v">{result.avg_decide_ms:.0f}ms / {avg_srv_str}</div><div class="kpi-l">均决策耗时 (含网 / 纯服务端)</div></div>
      <div class="card"><div class="kpi-v">{result.total_input_tokens} / {result.total_llm_tokens}</div><div class="kpi-l">Jev / LLM 累计 Tokens</div></div>
    </div>

    <h2>合规与安全风险发现</h2>
    <table>
      <thead><tr><th>步骤</th><th>级别</th><th>风险类别</th><th>置信度</th><th>证据详情</th><th>规范依据</th></tr></thead>
      <tbody>{findings_html}</tbody>
    </table>

    <h2>逐步骤执行轨迹（Trace）</h2>
    <table>
      <thead><tr><th>步</th><th>前台页面</th><th>动作与决策</th><th>各阶段耗时</th><th>Jev Noul 研判</th><th>L1 清洗告警</th></tr></thead>
      <tbody>{"".join(step_rows)}</tbody>
    </table>
  </div>
</body>
</html>
"""
