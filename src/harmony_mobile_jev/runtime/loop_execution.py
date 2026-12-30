"""Guard-checked action execution, trace/ledger recording, and settle helpers."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from ..core.models import (
    ActionType,
    AgentAction,
    NormalizedScreen,
    StepTrace,
    compute_page_signature,
    format_screen_dump_lines,
)
from ..reporting.console import format_tool_output
from .events import ExecutorActionResultEvent, ToolExecutionEvent
from .jev_ranking import BackendDecision, describe_action_for_ledger, stable_element_identity
from .run_state import RunState

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent


def emit_event_raw(agent: HarmonyMobileJevAgent, event: object) -> None:
    payload = event.to_dict()  # type: ignore[attr-defined]
    etype = payload.pop("type", getattr(event, "type", "event"))
    agent._emit(str(etype), **payload)


def append_trace(agent: HarmonyMobileJevAgent, trace: StepTrace) -> None:
    if agent.trace_dir is None:
        return
    try:
        agent.trace_dir.mkdir(parents=True, exist_ok=True)
        with (agent.trace_dir / "trace.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(trace.to_dict(), ensure_ascii=False) + "\n")
    except Exception:
        pass


def record_state_outcome(
    state: RunState,
    *,
    step_num: int,
    action: AgentAction,
    executed: bool,
    error: str | None,
    screen: NormalizedScreen,
    backend: str,
    trace: StepTrace,
) -> bool:
    target_label = trace.target_label or ""
    ok = bool(executed and not error)
    el_ref = screen.find_by_index(action.target_index) if action.target_index is not None else None
    stable_id = stable_element_identity(el_ref, screen) if el_ref is not None else ""
    owner = backend if backend in {"rule", "jev", "llm", "manager", "guard"} else str(action.source or "jev")
    raw_el_label = (
        (el_ref.text or el_ref.description or "").strip() if el_ref is not None else ""
    )
    el_center = el_ref.bounds.center if el_ref is not None else None
    state.transition_ledger.record_action(
        step=step_num,
        owner=owner,
        screen=screen,
        action=action.action.value,
        target_index=action.target_index,
        stable_id=stable_id,
        executed=executed,
        error=error,
        target_label=raw_el_label,
        target_center=el_center,
    )
    state.action_history.append({
        "step": step_num,
        "src": backend if action.source in {"jev", "llm", "manager", "guard"} else action.source,
        "act": action.action.value,
        "idx": action.target_index,
        "target": target_label[:20],
        "text": action.text[:32] if action.text else None,
        "bundle": action.bundle_name,
        "ok": ok,
        "err": str(error)[:120] if error else None,
        "note": action.note[:80] if action.note else "",
        "stable_id": stable_id,
        "page_sig": compute_page_signature(screen),
    })
    if len(state.action_history) > 24:
        state.action_history = state.action_history[-24:]
    state.action_outcomes.append(ok)
    state.summary_history.append(
        f"#{step_num} {describe_action_for_ledger(action, screen)} -> "
        f"{'ok' if ok else ('fail:' + str(error or 'unknown'))}"
    )
    state.last_action = action.to_dict()
    state.last_action_description = format_tool_output(action, screen, executed, error)
    if not ok:
        reason = str(error or "action_failed")[:160]
        state.error_descriptions.append(f"step {step_num}: {reason}")
        if len(state.error_descriptions) > 10:
            state.error_descriptions = state.error_descriptions[-10:]
    if action.action == ActionType.TAP and action.target_index is not None:
        el = screen.find_by_index(action.target_index)
        if el is not None:
            state.visited_targets.append(el.to_brief_label())
    return ok


def synthetic_failure_trace(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    step_num: int,
    screen: NormalizedScreen,
    obs_ms: float,
    decision: BackendDecision,
    shot_path: str | None,
    subgoal: str,
) -> StepTrace:
    reason = decision.abstain_reason or decision.error or "executor_failed"
    action = AgentAction(
        action=ActionType.WAIT,
        confidence=decision.confidence,
        source=(
            decision.backend
            if decision.backend in {"jev", "llm", "guard", "rule", "manager"}
            else "jev"
        ),
        note=f"abstain:{reason} | {subgoal[:44]}",
    )
    err = f"abstain:{reason}" if decision.abstain else f"executor_error:{reason}"
    trace = StepTrace(
        step=step_num,
        timestamp=datetime.now(timezone.utc).isoformat(),
        screen_fingerprint=screen.fingerprint,
        foreground_bundle=screen.foreground_bundle,
        element_count=len(screen.elements),
        action=action,
        executed=False,
        observe_ms=obs_ms,
        decide_ms=decision.latency_ms,
        server_decide_ms=decision.server_latency_ms,
        execute_ms=0.0,
        jev_input_tokens=decision.jev_tokens,
        llm_input_tokens=decision.llm_input_tokens,
        llm_output_tokens=decision.llm_output_tokens,
        sanitizer_alerts=list(screen.sanitizer_alerts),
        screenshot_path=shot_path,
        error=err,
        target_label=decision.selected_label,
        owner=decision.backend or action.source,
        screen_dump=format_screen_dump_lines(screen),
    )
    state.steps.append(trace)
    append_trace(agent, trace)
    agent._emit(
        "decision",
        step=step_num,
        action=action,
        target_element=None,
        decide_ms=decision.latency_ms,
        server_decide_ms=decision.server_latency_ms,
        jev_tokens=decision.jev_tokens,
        llm_tokens=decision.llm_input_tokens + decision.llm_output_tokens,
    )
    agent._emit(
        "tool_result",
        step=step_num,
        step_trace=trace,
        target_element=None,
        output=f"Executor did not act ({err})",
    )
    emit_event_raw(
        agent,
        ExecutorActionResultEvent(
            step=step_num,
            action=action.to_dict(),
            success=False,
            error=err,
            summary=f"no action executed ({reason})",
            backend=decision.backend,
        ),
    )
    record_state_outcome(
        state,
        step_num=step_num,
        action=action,
        executed=False,
        error=err,
        screen=screen,
        backend=decision.backend,
        trace=trace,
    )
    return trace


def execute_guard_checked_action(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    screen: NormalizedScreen,
    action: AgentAction,
    backend_label: str,
    step_num: int,
    obs_ms: float,
    decide_ms: float,
    server_ms: float | None,
    jev_in_tok: int,
    llm_in_tok: int,
    llm_out_tok: int,
    shot_path: str | None,
    subgoal_hint: str,
    summary_override: str = "",
    selected_label: str = "",
    confidence: float = 1.0,
    owner: str = "",
) -> tuple[StepTrace, bool]:
    if state.nav_guard is not None and state.nav_guard.would_exit_expected_app(
        action, screen, expected_app_bundles=state.expected_app_bundles
    ):
        agent._emit(
            "guard_blocked",
            step=step_num,
            reason=f"Blocked BACK at root of {screen.foreground_bundle}",
        )
        blocked = BackendDecision(
            backend="guard" if backend_label == str(action.source) else backend_label,
            action=None,
            abstain=False,
            error=f"guard_blocked: BACK at root of {screen.foreground_bundle}",
            confidence=confidence,
            selected_label=selected_label,
            latency_ms=decide_ms,
            jev_tokens=jev_in_tok,
            llm_input_tokens=llm_in_tok,
            llm_output_tokens=llm_out_tok,
        )
        return (
            synthetic_failure_trace(
                agent,
                state=state,
                step_num=step_num,
                screen=screen,
                obs_ms=obs_ms,
                decision=blocked,
                shot_path=shot_path,
                subgoal=subgoal_hint,
            ),
            False,
        )
    trace = agent._execute_and_record_step(
        steps=state.steps,
        step_num=step_num,
        screen=screen,
        action=action,
        obs_ms=obs_ms,
        decide_ms=decide_ms,
        server_decide_ms=server_ms,
        jev_in_tok=jev_in_tok,
        llm_in_tok=llm_in_tok,
        llm_out_tok=llm_out_tok,
        shot_path=shot_path,
        owner=owner or backend_label or str(action.source),
    )
    emit_event_raw(
        agent,
        ToolExecutionEvent(
            step=step_num,
            tool_name=action.action.value.lower(),
            tool_args=action.to_dict(),
            success=bool(trace.executed and not trace.error),
            summary=format_tool_output(action, screen, trace.executed, trace.error),
        ),
    )
    emit_event_raw(
        agent,
        ExecutorActionResultEvent(
            step=step_num,
            action=action.to_dict(),
            success=bool(trace.executed and not trace.error),
            error=str(trace.error or ""),
            summary=summary_override or trace.target_label,
            backend=backend_label,
        ),
    )
    ok = record_state_outcome(
        state,
        step_num=step_num,
        action=action,
        executed=trace.executed,
        error=trace.error,
        screen=screen,
        backend=backend_label,
        trace=trace,
    )
    if state.nav_guard is not None and ok:
        state.nav_guard.record_action(action)
    return trace, ok


def execute_direct_action(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    screen: NormalizedScreen,
    action: AgentAction,
    step_num: int,
    obs_ms: float,
    decide_ms: float,
    server_ms: float | None,
    llm_in_tok: int,
    llm_out_tok: int,
    shot_path: str | None,
    owner: str = "",
) -> StepTrace:
    trace, ok = execute_guard_checked_action(
        agent,
        state=state,
        screen=screen,
        action=action,
        backend_label=str(action.source),
        step_num=step_num,
        obs_ms=obs_ms,
        decide_ms=decide_ms,
        server_ms=server_ms,
        jev_in_tok=0,
        llm_in_tok=llm_in_tok,
        llm_out_tok=llm_out_tok,
        shot_path=shot_path,
        subgoal_hint=state.current_subgoal or "direct action",
        confidence=1.0,
        owner=owner or "manager",
    )
    if ok:
        state.consecutive_abstains = 0
    return trace


def execute_backend_decision(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    screen: NormalizedScreen,
    decision: BackendDecision,
    step_num: int,
    obs_ms: float,
    shot_path: str | None,
) -> StepTrace:
    if decision.action is None:
        return synthetic_failure_trace(
            agent,
            state=state,
            step_num=step_num,
            screen=screen,
            obs_ms=obs_ms,
            decision=decision,
            shot_path=shot_path,
            subgoal=state.current_subgoal,
        )
    trace, _ok = execute_guard_checked_action(
        agent,
        state=state,
        screen=screen,
        action=decision.action,
        backend_label=decision.backend,
        step_num=step_num,
        obs_ms=obs_ms,
        decide_ms=decision.latency_ms,
        server_ms=decision.server_latency_ms,
        jev_in_tok=decision.jev_tokens,
        llm_in_tok=decision.llm_input_tokens,
        llm_out_tok=decision.llm_output_tokens,
        shot_path=shot_path,
        subgoal_hint=state.current_subgoal,
        summary_override=decision.description or "",
        selected_label=decision.selected_label,
        confidence=decision.confidence,
        owner="l2a" if decision.backend == "llm" else decision.backend,
    )
    return trace


def fingerprint_cycle(state: RunState, screen: NormalizedScreen) -> bool:
    observations = [s.screen_fingerprint for s in state.steps[-3:]] + [screen.fingerprint]
    if len(observations) < 4:
        return False
    a, b, c, d = observations[-4], observations[-3], observations[-2], observations[-1]
    return a == c and b == d and a != b


def sleep_after_execution(
    agent: HarmonyMobileJevAgent,
    screen: NormalizedScreen,
    action: AgentAction | None,
) -> float:
    if agent.step_delay_sec <= 0 or action is None:
        return 0.0
    launched = action.action == ActionType.OPEN_APP or (
        screen.foreground_bundle in agent.LAUNCHER_BUNDLES and action.action == ActionType.TAP
    )
    delay = max(agent.step_delay_sec, 1.2) if launched else agent.step_delay_sec
    t0 = time.perf_counter()
    time.sleep(delay)
    return (time.perf_counter() - t0) * 1000.0


def accumulate_sleep(metrics: dict[str, object], slept_ms: float) -> None:
    if slept_ms <= 0:
        return
    metrics["sleep_ms"] = float(metrics.get("sleep_ms", 0.0) or 0.0) + slept_ms
    metrics["sleep_count"] = int(metrics.get("sleep_count", 0) or 0) + 1
