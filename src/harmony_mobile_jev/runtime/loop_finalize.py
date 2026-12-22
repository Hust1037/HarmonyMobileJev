"""Runtime telemetry emitters, completion cue matching, and result finalization."""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import TYPE_CHECKING, Any

from ..cognition.criteria import is_top_search_candidate
from ..core.intent import extract_goal_terms
from ..core.models import NormalizedScreen, RunResult, StepTrace
from ..reporting.reporter import write_run_artifacts
from .events import FinalizeEvent, JevResponseEvent, ResultEvent, StepLatencyEvent
from .jev_ranking import BackendDecision
from .loop_execution import emit_event_raw
from .run_state import RunState

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent

_GENERIC_DONE_CUE_TERMS = frozenset({
    "界面", "页面", "屏幕", "首页", "主页", "列表", "标签", "选项", "按钮",
    "选中", "勾选", "高亮", "状态", "显示", "出现", "完成", "包含",
    "page", "screen", "home", "list", "tab", "selected", "checked", "active", "visible",
})


def compute_avg_latencies(steps: list[StepTrace]) -> tuple[float, float | None]:
    decide_vals = [s.decide_ms for s in steps if s.decide_ms > 0]
    avg_d = sum(decide_vals) / len(decide_vals) if decide_vals else 0.0
    srv_vals = [s.server_decide_ms for s in steps if s.server_decide_ms is not None]
    avg_srv = (sum(srv_vals) / len(srv_vals)) if srv_vals else None
    return avg_d, avg_srv


def compute_timing_breakdown(
    steps: list[StepTrace],
    *,
    started_perf: float | None = None,
    init_ms: float = 0.0,
    metrics: dict[str, Any] | None = None,
    total_duration_ms: float | None = None,
) -> tuple[float, dict[str, Any]]:
    """Compute end-to-end wall duration and per-stage time attribution."""
    m = metrics or {}
    if total_duration_ms is not None:
        total_ms = max(0.0, float(total_duration_ms))
    elif started_perf is not None:
        total_ms = max(0.0, (time.perf_counter() - float(started_perf)) * 1000.0)
    else:
        total_ms = max(0.0, float(m.get("wall_ms", 0.0) or 0.0))

    init_val = max(float(init_ms or 0.0), float(m.get("init_ms", 0.0) or 0.0))
    step_obs = sum(float(s.observe_ms or 0.0) for s in steps)
    obs_val = max(step_obs, float(m.get("observe_ms", 0.0) or 0.0))

    step_dec = sum(float(s.decide_ms or 0.0) for s in steps)
    jev_step_ms = sum(float(s.decide_ms or 0.0) for s in steps if s.action.source == "jev")
    llm_step_ms = sum(float(s.decide_ms or 0.0) for s in steps if s.action.source == "llm")
    jev_val = max(jev_step_ms, float(m.get("jev_ms", 0.0) or 0.0))
    llm_val = max(llm_step_ms, float(m.get("llm_ms", 0.0) or 0.0))
    overlap_val = max(0.0, float(m.get("speculative_overlap_ms", 0.0) or 0.0))
    dec_val = max(step_dec, max(0.0, jev_val + llm_val - overlap_val))

    step_exe = sum(float(s.execute_ms or 0.0) for s in steps)
    exe_val = max(step_exe, float(m.get("execute_ms", 0.0) or 0.0))
    sleep_val = max(0.0, float(m.get("sleep_ms", 0.0) or 0.0))
    settle_sleep_val = max(0.0, float(m.get("settle_sleep_ms", 0.0) or 0.0))

    accounted = init_val + obs_val + dec_val + exe_val + sleep_val + settle_sleep_val
    overhead_val = max(0.0, total_ms - accounted)
    avg_step_ms = (total_ms / len(steps)) if steps else 0.0

    breakdown: dict[str, Any] = {
        "total_duration_ms": round(total_ms, 1),
        "init_ms": round(init_val, 1),
        "observe_ms": round(obs_val, 1),
        "decide_ms": round(dec_val, 1),
        "jev_ms": round(jev_val, 1),
        "llm_ms": round(llm_val, 1),
        "execute_ms": round(exe_val, 1),
        "sleep_ms": round(sleep_val, 1),
        "overhead_ms": round(overhead_val, 1),
        "avg_step_ms": round(avg_step_ms, 1),
    }
    if settle_sleep_val > 0:
        breakdown["settle_sleep_ms"] = round(settle_sleep_val, 1)
    if overlap_val > 0:
        breakdown["speculative_overlap_ms"] = round(overlap_val, 1)
    return total_ms, breakdown


def emit_jev_telemetry(
    agent: HarmonyMobileJevAgent,
    state: RunState,
    screen: NormalizedScreen,
    decision: BackendDecision,
    step_num: int,
    subgoal: str,
    input_text: str | None,
) -> None:
    selected_el = (
        screen.find_by_index(decision.action.target_index)
        if decision.action is not None and decision.action.target_index is not None
        else None
    )
    selected_label = (
        selected_el.to_jev_label(max_text_len=18) if selected_el is not None else decision.selected_label
    )
    act_str = (
        decision.raw_action.get("action", "")
        if decision.raw_action
        else (decision.action.action.value if decision.action else "")
    )
    emit_event_raw(
        agent,
        JevResponseEvent(
            step=step_num,
            action=act_str,
            target=str(decision.action.target_index)
            if decision.action is not None and decision.action.target_index is not None
            else "",
            confidence=float(decision.confidence),
            abstain=bool(decision.abstain),
            abstain_reason=decision.abstain_reason,
            selected_label=selected_label,
            latency_ms=float(decision.latency_ms),
            model="jev",
            input_tokens=int(decision.jev_tokens),
            server_latency_ms=decision.server_latency_ms,
        ),
    )
    state.jev_records.append({
        "step": step_num,
        "goal": state.goal,
        "subgoal": subgoal,
        "input_text": input_text,
        "foreground": screen.foreground_bundle,
        "request_id": uuid.uuid4().hex[:10],
        "jev_action": act_str,
        "jev_target": decision.action.target_index if decision.action else None,
        "selected_label": selected_label,
        "confidence": float(decision.confidence),
        "abstain": bool(decision.abstain),
        "abstain_reason": decision.abstain_reason,
        "error": decision.error,
        "latency_ms": decision.latency_ms,
        "jev_tokens": decision.jev_tokens,
    })


def emit_step_latency(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    step_num: int,
    obs_ms: float,
    dump_ms: float,
    normalize_ms: float,
    slept_ms: float,
    escalations_before: dict[str, Any],
) -> None:
    trace = state.steps[-1] if state.steps and state.steps[-1].step == step_num else None
    escalation = ""
    esc_after = state.metrics.get("escalations") or {}
    if isinstance(esc_after, dict):
        for reason, count in esc_after.items():
            if int(count) > int(escalations_before.get(reason, 0)):
                escalation = str(reason)
                break
    emit_event_raw(
        agent,
        StepLatencyEvent(
            step=step_num,
            observe_ms=float(obs_ms),
            dump_ms=float(dump_ms),
            normalize_ms=float(normalize_ms),
            decide_ms=float(trace.decide_ms) if trace else 0.0,
            execute_ms=float(trace.execute_ms) if trace else 0.0,
            sleep_ms=float(slept_ms),
            backend=str(trace.action.source) if trace else "",
            decision_source=state.last_decision_source,
            escalation=escalation,
        ),
    )


def screen_matches_completion_cues(
    screen: NormalizedScreen,
    *,
    done_when: str,
    goal_subject: str,
    goal: str,
) -> bool:
    """Return True when visible non-search-bar elements contain explicit completion evidence."""
    body_parts: list[str] = []
    selected_parts: list[str] = []
    for el in screen.elements:
        if el.editable or is_top_search_candidate(el, screen):
            continue
        txt = f"{el.text} {el.description}".strip()
        if txt:
            low = txt.lower()
            body_parts.append(low)
            if el.checked or el.selected:
                selected_parts.append(low)
    if not body_parts:
        return False
    blob = " ".join(body_parts)
    selected_blob = " ".join(selected_parts)
    if done_when:
        or_groups: list[list[str]] = []
        for chunk in re.split(r"[\s,，;；、。\"“”'‘’「」『』()（）\[\]]+", done_when):
            if not chunk:
                continue
            if "/" in chunk or "|" in chunk:
                alts = [
                    t.lower()
                    for part in re.split(r"[/|]+", chunk)
                    for t in extract_goal_terms(part)
                    if len(t) >= 2 and t.lower() not in _GENERIC_DONE_CUE_TERMS
                ]
                if alts:
                    or_groups.append(alts)
            else:
                for t in extract_goal_terms(chunk):
                    if len(t) >= 2 and t.lower() not in _GENERIC_DONE_CUE_TERMS:
                        or_groups.append([t.lower()])
        asks_selected = any(k in done_when.lower() for k in ("选中", "勾选", "高亮", "selected", "checked", "active"))
        if asks_selected and selected_blob and or_groups:
            if any(any(t in selected_blob for t in grp) for grp in or_groups):
                return True
        if or_groups:
            dedup_groups: list[list[str]] = []
            seen_g: set[tuple[str, ...]] = set()
            for grp in sorted(or_groups, key=lambda g: -max(len(x) for x in g)):
                key = tuple(grp)
                if key not in seen_g:
                    seen_g.add(key)
                    dedup_groups.append(grp)
            return all(any(t in blob for t in grp) for grp in dedup_groups[:4])
    subj = (goal_subject or "").strip().lower()
    if subj and len(subj) >= 2 and subj in blob:
        if any(k in goal.lower() for k in ("价格", "最低", "多少", "price", "cost")):
            if any(sym in blob for sym in ("¥", "￥", "元", "$")):
                return True
    return False


def finalize_result(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    success: bool,
    stop_reason: str,
) -> RunResult:
    avg_d, avg_srv = compute_avg_latencies(state.steps)
    total_duration_ms, timing_breakdown = compute_timing_breakdown(
        state.steps,
        started_perf=getattr(state, "started_perf", None),
        init_ms=float(getattr(state, "init_ms", 0.0) or 0.0),
        metrics=state.metrics,
    )
    final_plan = (
        [{"line": ln.strip(), "index": i + 1} for i, ln in enumerate(state.plan.splitlines()) if ln.strip()]
        if state.plan
        else []
    )
    metrics_out: dict[str, Any] = {}
    if state.metrics:
        metrics_out = dict(state.metrics)
        metrics_out["e2e_wall_ms"] = round(total_duration_ms, 1)
        metrics_out["overhead_ms"] = timing_breakdown["overhead_ms"]
        metrics_out.setdefault("init_ms", round(float(getattr(state, "init_ms", 0.0) or 0.0), 1))
        jev_lats = sorted(
            float(r["latency_ms"])
            for r in state.jev_records
            if isinstance(r, dict) and r.get("latency_ms") is not None
        )
        jev_exec_cnt = sum(
            1 for s in state.steps if s.action.source == "jev" and s.executed and not s.error
        )
        metrics_out["jev_attempts"] = len(state.jev_records)
        metrics_out["jev_executed"] = jev_exec_cnt
        metrics_out["jev_hit_rate"] = round(jev_exec_cnt / max(1, len(state.steps)), 3)
        if jev_lats:
            def _pct(vals: list[float], p: float) -> float:
                idx = min(len(vals) - 1, max(0, int(round((len(vals) - 1) * p))))
                return round(vals[idx], 1)
            metrics_out["jev_p50_ms"] = _pct(jev_lats, 0.50)
            metrics_out["jev_p95_ms"] = _pct(jev_lats, 0.95)
        if "escalations" in metrics_out and isinstance(metrics_out["escalations"], dict):
            metrics_out["escalations"] = dict(metrics_out["escalations"])
        if state.metrics.get("mode") == "manager_checklist":
            metrics_out["missed_ticks"] = sum(
                1
                for it in state.steps_plan
                if it.status != "done" and it.id not in state.item_dropped_ids
            )
            metrics_out["jev_only_success"] = bool(
                success
                and int(metrics_out.get("llm_manager_calls", 0)) == 0
                and int(metrics_out.get("llm_executor_steps", 0)) == 0
            )
    result = RunResult(
        mode="goal",
        brain=agent.brain,
        goal=state.goal,
        success=success,
        stop_reason=stop_reason,
        steps=state.steps,
        visited_screens=len(state.visited_fps),
        total_input_tokens=state.total_jev_tokens,
        total_llm_tokens=state.total_llm_tokens,
        avg_decide_ms=avg_d,
        avg_server_decide_ms=avg_srv,
        total_duration_ms=total_duration_ms,
        timing_breakdown=timing_breakdown,
        plan_events=list(state.plan_events),
        final_plan=final_plan,
        memory_snapshot=state.memory.snapshot(),
        metrics=metrics_out,
    )
    if agent.trace_dir is not None:
        write_run_artifacts(result, agent.trace_dir)
        if state.jev_records:
            try:
                with (agent.trace_dir / "jev_records.jsonl").open("w", encoding="utf-8") as fh:
                    for rec in state.jev_records:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except Exception:
                pass
    emit_event_raw(
        agent,
        FinalizeEvent(success=success, reason=stop_reason, duration_ms=round(total_duration_ms, 1)),
    )
    emit_event_raw(
        agent,
        ResultEvent(
            success=success,
            reason=stop_reason,
            steps=len(state.steps),
            duration_ms=round(total_duration_ms, 1),
        ),
    )
    return result
