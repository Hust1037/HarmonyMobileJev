"""Manager–Jev single-action tight feedback loop (Mobilerun-aligned).

Control model:
    Manager (LLM) -> rolling plan + ONE atomic subgoal -> Jev executor (single action,
    confidence + explicit abstain) -> execute one action -> observe + diff -> Manager ...

Key invariants (matching the design discussion):
- Manager is the ONLY controller, planner, memory owner and completion judge.
- Jev is a stateless single-action executor: it never loops, never plans, never emits DONE.
- Every Jev call receives a self-contained atomic instruction + candidate table; the
  response is one action/target or an explicit abstain (which is a normal signal).
- Jev transport failures retry once, then fall back to an LLM single-action executor;
  repeated failures/abstains lock the executor backend to LLM for the rest of the run
  (run-level circuit breaker). Control never silently moves away from the Manager.
- All stages emit typed events for tracing, console rendering and Jev dataset export.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..cognition.llm_client import LLMClientError, LLMDecision
from ..core.intent import extract_input_text_from_goal, extract_target_app_names, resolve_target_app_bundle
from ..core.models import ActionType, AgentAction, NormalizedScreen, RunResult, StepTrace
from ..execution.guard import NavigationGuard
from ..reporting.console import format_tool_output
from ..reporting.reporter import write_run_artifacts
from .events import (
    BackendFallbackEvent,
    ErrorEvent,
    ExecutorActionEvent,
    ExecutorActionResultEvent,
    ExecutorContextEvent,
    ExecutorInputEvent,
    ExecutorResultEvent,
    ExternalUserMessageAppliedEvent,
    FinalizeEvent,
    JevResponseEvent,
    ManagerContextEvent,
    ManagerInputEvent,
    ManagerPlanDetailsEvent,
    ManagerPlanEvent,
    ManagerResponseEvent,
    ResultEvent,
    RetryEvent,
    StartEvent,
    StepBudgetExhaustedEvent,
    ToolExecutionEvent,
    UIStateDiffEvent,
)
from .executor_backends import (
    BackendDecision,
    JevBackend,
    LlmBackend,
    compare_screens,
    describe_action_for_ledger,
)
from .run_state import RunState

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent


def _emit_event(agent: HarmonyMobileJevAgent, event: Any) -> None:
    payload = event.to_dict()
    etype = payload.pop("type", getattr(event, "type", "event"))
    agent._emit(str(etype), **payload)


def _observe_screen(agent: HarmonyMobileJevAgent, step_num: int) -> tuple[NormalizedScreen, str | None, float]:
    screen, obs_ms = agent._observe()
    shot_path = agent._save_step_screenshot(step_num)
    return screen, shot_path, obs_ms


def _format_previous_screen(prev: NormalizedScreen | None) -> str:
    if prev is None:
        return ""
    try:
        return prev.to_prompt_state(
            max_elements=25,
            include_bounds=bool(prev.needs_visual_fallback),
            include_id=True,
            max_text_len=40,
            deduplicate_pipe=True,
            include_zone=False,
        )
    except Exception:
        return ""


def _one_line_plan_first_line(plan: str) -> str:
    for line in (plan or "").splitlines():
        line = line.strip()
        if line:
            if line.lower().startswith("<script>"):
                inner = line[len("<script>"):].split("</script>")[0].strip()
                if inner:
                    return inner
            return line[:160]
    return ""


def _init_manager_state(
    agent: HarmonyMobileJevAgent,
    *,
    goal: str,
    start_bundle: str | None,
    initial_memory: list[str] | None,
    session_summary: str,
) -> RunState:
    installed_apps: list[str] = []
    try:
        installed_apps = list(agent.driver.list_installed_apps() or [])
    except Exception:
        installed_apps = []

    target_app_names = extract_target_app_names(goal)
    expected: set[str] = set()
    if installed_apps:
        for name in target_app_names:
            resolved = resolve_target_app_bundle(
                agent.driver, name, installed_apps, allow_device_scan=False
            )
            if resolved:
                expected.add(resolved)

    if start_bundle:
        expected.add(start_bundle)
        try:
            agent.driver.start_app(start_bundle)
            agent._emit("app_launch", bundle_name=start_bundle, app_query="")
            if agent.step_delay_sec > 0:
                time.sleep(max(agent.step_delay_sec, 1.2))
        except Exception as exc:
            expected.discard(start_bundle)
            agent._emit("app_launch_failed", bundle_name=start_bundle, error=str(exc))
    elif agent.auto_launch_app and target_app_names:
        first = target_app_names[0]
        bundle = resolve_target_app_bundle(
            agent.driver, first, installed_apps, allow_device_scan=False
        ) if installed_apps else None
        if bundle:
            expected.add(bundle)
            try:
                fg, _ = agent.driver.get_foreground_app()
                if fg != bundle:
                    agent.driver.start_app(bundle)
                    agent._emit("app_launch", bundle_name=bundle, app_query=first)
                    if agent.step_delay_sec > 0:
                        time.sleep(max(agent.step_delay_sec, 1.5))
            except Exception as exc:
                expected.discard(bundle)
                agent._emit("app_launch_failed", bundle_name=bundle, error=str(exc))

    state = RunState(
        goal=goal,
        installed_apps=installed_apps,
        expected_app_bundles=expected,
        session_summary=session_summary,
    )
    state.memory.update(initial_memory or [])
    state.nav_guard = NavigationGuard(launcher_bundles=agent.LAUNCHER_BUNDLES)
    state.active_backend = "jev" if agent.jev is not None and agent.brain != "llm" else "llm"
    return state


def _append_trace(agent: HarmonyMobileJevAgent, trace: StepTrace) -> None:
    if agent.trace_dir is None:
        return
    try:
        agent.trace_dir.mkdir(parents=True, exist_ok=True)
        with (agent.trace_dir / "trace.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(trace.to_dict(), ensure_ascii=False) + "\n")
    except Exception:
        pass


def _record_state_outcome(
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
    state.action_history.append(
        {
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
        }
    )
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


def _synthetic_failure_trace(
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
        source=decision.backend if decision.backend in {"jev", "llm"} else "jev",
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
    )
    state.steps.append(trace)
    _append_trace(agent, trace)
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
    _emit_event(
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
    _record_state_outcome(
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


def _manager_protocol_supported(agent: HarmonyMobileJevAgent) -> bool:
    return bool(agent._llm_accepts_var_kw or "manager_protocol" in agent._llm_decide_param_names)


def _run_manager_turn(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    screen: NormalizedScreen,
    step_num: int,
    shot_path: str | None,
    obs_ms: float,
) -> tuple[Any, float, float | None, str | None]:
    """Call Manager LLM; returns (decision, decide_ms, server_ms, shot_path_used)."""
    from ..cognition.llm_client import LLMDecision  # typing/local import

    pending_msgs = state.drain_external_messages()
    if pending_msgs:
        _emit_event(
            agent,
            ExternalUserMessageAppliedEvent(
                message_ids=[m["id"] for m in pending_msgs],
                consumer="manager",
                step_number=step_num,
            ),
        )
    pending_texts = [m["message"] for m in pending_msgs]
    for msg in pending_texts:
        state.memory.update([f"[user] {msg[:100]}"])

    need_vis = bool(
        agent.allow_ondemand_screenshots
        and (screen.needs_visual_fallback or state.unchanged_streak >= 2)
    )
    if need_vis and not shot_path:
        shot_path = agent._capture_ondemand_screenshot(step_num)

    if agent.brain == "llm" or agent.jev is None:
        backend_note = (
            "none (no Jev executor available): you MUST emit a direct `action` "
            "with target_index (or bundle_name/scroll/back/wait) every turn."
        )
    elif state.active_backend == "llm":
        backend_note = (
            "llm fallback executor (Jev circuit breaker open): emit `plan` with one atomic "
            "subgoal each turn; a single-action LLM executor will perform it."
        )
    else:
        backend_note = (
            "Jev single-action executor: emit `plan` whose first line is ONE atomic "
            "instruction locatable on the current screen (literal/spatial cues)."
        )

    _emit_event(agent, ManagerInputEvent(step=step_num))
    _emit_event(agent, ManagerContextEvent(step=step_num))

    prev_screen_state = _format_previous_screen(state.previous_screen)
    error_history = state.error_history()
    t0 = time.perf_counter()
    action_obj, dec = agent._decide_with_llm(
        mode="goal",
        goal=state.goal,
        screen=screen,
        steps=state.steps,
        installed_apps=state.installed_apps or None,
        shot_path=shot_path,
        hybrid_hint="",
        working_memory=state.memory,
        plan_steps=None,
        force_vision=need_vis,
        role="manager",
        expected_app_bundles=state.expected_app_bundles,
        session_summary=state.session_summary,
        manager_protocol=_manager_protocol_supported(agent),
        plan_text=state.plan,
        progress_summary=state.progress_summary,
        current_subgoal=state.current_subgoal,
        device_date=date.today().isoformat(),
        previous_screen_state=prev_screen_state,
        error_history=error_history,
        pending_user_messages=pending_texts,
        backend_note=backend_note,
    )
    decide_ms = float(getattr(dec, "latency_ms", 0.0) or (time.perf_counter() - t0) * 1000.0)
    server_ms = getattr(dec, "server_latency_ms", None)
    in_tok = int(getattr(dec, "input_tokens", 0) or 0)
    out_tok = int(getattr(dec, "output_tokens", 0) or 0)
    state.total_llm_tokens += in_tok + out_tok
    _emit_event(
        agent,
        ManagerResponseEvent(
            step=step_num,
            response=str(getattr(dec, "raw_text", "") or "")[:1200],
            usage={
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "latency_ms": decide_ms,
                "model": str(getattr(dec, "model", "") or ""),
            },
        ),
    )

    plan = str(getattr(dec, "plan", "") or "").strip()
    subgoal = str(getattr(dec, "subgoal", "") or "").strip()
    if not subgoal and plan:
        subgoal = _one_line_plan_first_line(plan)
    if plan:
        state.previous_plan = state.plan
        state.plan = plan
    elif subgoal and not state.plan:
        state.plan = subgoal

    progress = str(getattr(dec, "progress_summary", "") or "").strip()
    if progress:
        state.progress_summary = progress[:300]
    thought = str(getattr(dec, "reasoning", "") or "").strip()
    if thought:
        state.last_thought = thought[:200]
    accomplished = bool(getattr(dec, "request_accomplished", False)) or str(
        getattr(dec, "action", "") or ""
    ).strip().upper() == "DONE"
    answer = str(getattr(dec, "answer", "") or "").strip()
    if accomplished:
        state.last_answer = (answer or thought)[:500]
        state.current_subgoal = ""
    else:
        if subgoal:
            # If subgoal changed, drop stale pending input unless explicitly re-provided
            if subgoal != state.current_subgoal:
                state.pending_input_text = None
            state.current_subgoal = subgoal
        new_input = getattr(dec, "input_text", None)
        if new_input:
            state.pending_input_text = str(new_input).strip()[:300]

    _emit_event(
        agent,
        ManagerPlanDetailsEvent(
            step=step_num,
            plan=state.plan,
            subgoal=state.current_subgoal,
            thought=thought[:200],
            answer=answer[:500],
            memory_update="; ".join(getattr(dec, "memory", []) or [])[:300],
            progress_summary=state.progress_summary,
            success=True if accomplished else None,
            full_response=str(getattr(dec, "raw_text", "") or "")[:1600],
        ),
    )
    _emit_event(
        agent,
        ManagerPlanEvent(
            step=step_num,
            plan=state.plan,
            current_subgoal=state.current_subgoal,
            thought=thought[:200],
            answer=answer[:500],
            success=True if accomplished else None,
        ),
    )
    state.plan_events.append(
        {
            "type": "manager_plan",
            "step": step_num,
            "plan": state.plan,
            "subgoal": state.current_subgoal,
            "progress": state.progress_summary,
        }
    )

    # Normalize legacy mock responses into a manager decision container
    if not isinstance(dec, LLMDecision):  # pragma: no cover - defensive for custom clients
        dec = LLMDecision(action=str(getattr(dec, "action", "") or ""))
    return dec, decide_ms, server_ms, shot_path


def _execute_direct_action(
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
) -> StepTrace:
    if state.nav_guard is not None and state.nav_guard.would_exit_expected_app(
        action, screen, expected_app_bundles=state.expected_app_bundles
    ):
        agent._emit(
            "guard_blocked",
            step=step_num,
            reason=f"Blocked BACK at root of {screen.foreground_bundle}",
        )
        dec = BackendDecision(
            backend="guard",
            action=None,
            abstain=False,
            error=f"guard_blocked: BACK at root of {screen.foreground_bundle}",
            confidence=1.0,
        )
        return _synthetic_failure_trace(
            agent,
            state=state,
            step_num=step_num,
            screen=screen,
            obs_ms=obs_ms,
            decision=dec,
            shot_path=shot_path,
            subgoal=state.current_subgoal or "direct action",
        )
    if state.nav_guard is not None:
        state.nav_guard.record_action(action)
    trace = agent._execute_and_record_step(
        steps=state.steps,
        step_num=step_num,
        screen=screen,
        action=action,
        obs_ms=obs_ms,
        decide_ms=decide_ms,
        server_decide_ms=server_ms,
        jev_in_tok=0,
        llm_in_tok=llm_in_tok,
        llm_out_tok=llm_out_tok,
        shot_path=shot_path,
    )
    _emit_event(
        agent,
        ToolExecutionEvent(
            step=step_num,
            tool_name=action.action.value.lower(),
            tool_args=action.to_dict(),
            success=bool(trace.executed and not trace.error),
            summary=format_tool_output(action, screen, trace.executed, trace.error),
        ),
    )
    _emit_event(
        agent,
        ExecutorActionResultEvent(
            step=step_num,
            action=action.to_dict(),
            success=bool(trace.executed and not trace.error),
            error=str(trace.error or ""),
            summary=trace.target_label,
            backend=str(action.source),
        ),
    )
    ok = _record_state_outcome(
        state,
        step_num=step_num,
        action=action,
        executed=trace.executed,
        error=trace.error,
        screen=screen,
        backend=str(action.source),
        trace=trace,
    )
    if not ok:
        state.consecutive_abstains = 0
    return trace


def _execute_backend_decision(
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
        return _synthetic_failure_trace(
            agent,
            state=state,
            step_num=step_num,
            screen=screen,
            obs_ms=obs_ms,
            decision=decision,
            shot_path=shot_path,
            subgoal=state.current_subgoal,
        )
    action = decision.action
    if state.nav_guard is not None and state.nav_guard.would_exit_expected_app(
        action, screen, expected_app_bundles=state.expected_app_bundles
    ):
        agent._emit(
            "guard_blocked",
            step=step_num,
            reason=f"Blocked BACK at root of {screen.foreground_bundle}",
        )
        blocked = BackendDecision(
            backend=decision.backend,
            action=None,
            abstain=False,
            error=f"guard_blocked: BACK at root of {screen.foreground_bundle}",
            confidence=decision.confidence,
            selected_label=decision.selected_label,
            latency_ms=decision.latency_ms,
            jev_tokens=decision.jev_tokens,
            llm_input_tokens=decision.llm_input_tokens,
            llm_output_tokens=decision.llm_output_tokens,
        )
        return _synthetic_failure_trace(
            agent,
            state=state,
            step_num=step_num,
            screen=screen,
            obs_ms=obs_ms,
            decision=blocked,
            shot_path=shot_path,
            subgoal=state.current_subgoal,
        )
    if state.nav_guard is not None:
        state.nav_guard.record_action(action)
    trace = agent._execute_and_record_step(
        steps=state.steps,
        step_num=step_num,
        screen=screen,
        action=action,
        obs_ms=obs_ms,
        decide_ms=decision.latency_ms,
        server_decide_ms=decision.server_latency_ms,
        jev_in_tok=decision.jev_tokens,
        llm_in_tok=decision.llm_input_tokens,
        llm_out_tok=decision.llm_output_tokens,
        shot_path=shot_path,
    )
    _emit_event(
        agent,
        ToolExecutionEvent(
            step=step_num,
            tool_name=action.action.value.lower(),
            tool_args=action.to_dict(),
            success=bool(trace.executed and not trace.error),
            summary=format_tool_output(action, screen, trace.executed, trace.error),
        ),
    )
    _emit_event(
        agent,
        ExecutorActionResultEvent(
            step=step_num,
            action=action.to_dict(),
            success=bool(trace.executed and not trace.error),
            error=str(trace.error or ""),
            summary=decision.description or trace.target_label,
            backend=decision.backend,
        ),
    )
    _record_state_outcome(
        state,
        step_num=step_num,
        action=action,
        executed=trace.executed,
        error=trace.error,
        screen=screen,
        backend=decision.backend,
        trace=trace,
    )
    return trace


def _run_executor_backend(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    screen: NormalizedScreen,
    subgoal: str,
    input_text: str | None,
    step_num: int,
    shot_path: str | None,
) -> BackendDecision:
    """Run the active executor backend with retry + LLM fallback."""
    jev_backend = JevBackend()
    llm_backend = LlmBackend()

    def _try_llm(reason: str) -> BackendDecision:
        _emit_event(
            agent,
            ExecutorContextEvent(step=step_num, subgoal=subgoal, backend="llm"),
        )
        return llm_backend.decide(
            agent=agent,
            state=state,
            screen=screen,
            subgoal=subgoal,
            input_text=input_text,
            step_num=step_num,
            shot_path=shot_path,
            fallback_reason=reason,
        )

    if state.active_backend == "llm" or agent.jev is None:
        decision = _try_llm("jev_unavailable" if agent.jev is None else "circuit_breaker")
        state.consecutive_abstains = 0 if decision.action is not None else state.consecutive_abstains + 1
        return decision

    _emit_event(agent, ExecutorContextEvent(step=step_num, subgoal=subgoal, backend="jev"))
    decision = jev_backend.decide(
        agent=agent,
        state=state,
        screen=screen,
        subgoal=subgoal,
        input_text=input_text,
        step_num=step_num,
        shot_path=shot_path,
    )
    # Transport/infra failure: one runtime retry, then LLM fallback for this step
    if decision.error and not decision.abstain:
        _emit_event(
            agent,
            RetryEvent(step=step_num, scope="jev", attempt=1, reason=decision.error),
        )
        decision = jev_backend.decide(
            agent=agent,
            state=state,
            screen=screen,
            subgoal=subgoal,
            input_text=input_text,
            step_num=step_num,
            shot_path=shot_path,
        )
    if decision.error and not decision.abstain:
        state.consecutive_jev_failures += 1
        state.consecutive_abstains = 0
        _emit_event(
            agent,
            ErrorEvent(step=step_num, scope="jev", error=decision.error),
        )
        if agent.llm is not None:
            fallback = _try_llm(f"jev_error:{decision.error[:80]}")
            if not fallback.error:
                return fallback
            decision.error = f"{decision.error}; llm_fallback_failed:{fallback.error[:80]}"
        return decision

    state.consecutive_jev_failures = 0
    if decision.abstain:
        state.consecutive_abstains += 1
    else:
        state.consecutive_abstains = 0
    return decision


def _maybe_trip_circuit_breaker(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    step_num: int,
    decision: BackendDecision | None = None,
) -> None:
    if state.active_backend == "llm" or state.fallback_locked:
        return
    if agent.llm is None or agent.jev is None:
        return
    should_trip = state.consecutive_jev_failures >= 2 or (
        decision is not None
        and decision.abstain
        and state.consecutive_abstains >= 2
    )
    if not should_trip:
        return
    reason = (
        f"jev_errors={state.consecutive_jev_failures}"
        if state.consecutive_jev_failures >= 2
        else f"jev_abstains={state.consecutive_abstains}"
    )
    state.active_backend = "llm"
    state.fallback_locked = True
    state.backend_switches.append({"step": step_num, "from": "jev", "to": "llm", "reason": reason})
    _emit_event(
        agent,
        BackendFallbackEvent(
            step=step_num,
            from_backend="jev",
            to_backend="llm",
            reason=reason,
        ),
    )


def _finalize_result(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    success: bool,
    stop_reason: str,
) -> RunResult:
    decide_vals = [s.decide_ms for s in state.steps if s.decide_ms > 0]
    avg_d = sum(decide_vals) / len(decide_vals) if decide_vals else 0.0
    srv_vals = [
        s.server_decide_ms for s in state.steps if s.server_decide_ms is not None
    ]
    avg_srv = sum(srv_vals) / len(srv_vals) if srv_vals else None
    final_plan = (
        [{"line": ln.strip(), "index": i + 1} for i, ln in enumerate(state.plan.splitlines()) if ln.strip()]
        if state.plan
        else []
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
        plan_events=list(state.plan_events),
        final_plan=final_plan,
        memory_snapshot=state.memory.snapshot(),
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
    _emit_event(agent, FinalizeEvent(success=success, reason=stop_reason))
    _emit_event(
        agent,
        ResultEvent(
            success=success,
            reason=stop_reason,
            steps=len(state.steps),
        ),
    )
    return result


def run_manager_loop(
    agent: HarmonyMobileJevAgent,
    *,
    goal: str,
    start_bundle: str | None = None,
    wait_sec: float | None = None,
    initial_memory: list[str] | None = None,
    session_summary: str = "",
) -> RunResult:
    """Run goal automation via Manager–Jev single-action tight feedback loop."""
    if agent.llm is None:
        # Without an LLM Manager this loop cannot operate; let caller fall back to legacy.
        from .goal_runner import run_goal_loop

        return run_goal_loop(
            agent,
            goal=goal,
            start_bundle=start_bundle,
            wait_sec=wait_sec,
            initial_memory=initial_memory,
            session_summary=session_summary,
        )

    if agent.trace_dir is not None:
        agent.trace_dir.mkdir(parents=True, exist_ok=True)
        (agent.trace_dir / "trace.jsonl").write_text("", encoding="utf-8")

    state = _init_manager_state(
        agent,
        goal=goal,
        start_bundle=start_bundle,
        initial_memory=initial_memory,
        session_summary=session_summary,
    )
    _emit_event(
        agent,
        StartEvent(
            goal=goal,
            brain=agent.brain,
            max_steps=agent.max_steps,
            execution_arch="manager",
        ),
    )

    success = False
    stop_reason = "max_steps_reached"
    for step_num in range(1, agent.max_steps + 1):
        try:
            screen, shot_path, obs_ms = _observe_screen(agent, step_num)
        except Exception as exc:
            _emit_event(agent, ErrorEvent(step=step_num, scope="observe", error=str(exc)[:200]))
            stop_reason = "observe_error"
            break

        state.step_number = step_num
        state.visited_fps.add(screen.fingerprint)
        if state.nav_guard is not None:
            state.nav_guard.observe(screen)

        # Maintain unchanged streak based on previous StepTrace screen fingerprint
        if state.steps:
            prev_trace = state.steps[-1]
            if prev_trace.screen_fingerprint == screen.fingerprint:
                state.unchanged_streak += 1
            else:
                state.unchanged_streak = 0

        diff = compare_screens(state.current_screen, screen)
        state.previous_screen = state.current_screen
        state.current_screen = screen
        _emit_event(
            agent,
            UIStateDiffEvent(
                step=step_num,
                bundle=screen.foreground_bundle,
                fingerprint=screen.fingerprint,
                added=list(diff.get("added") or []),
                removed=list(diff.get("removed") or []),
                changed=list(diff.get("changed") or []),
            ),
        )

        agent._emit("step_start", step=step_num, max_steps=agent.max_steps, screen=screen)
        if screen.sanitizer_alerts:
            agent._emit("sanitizer_alert", step=step_num, alerts=screen.sanitizer_alerts)

        # ---------------- Manager turn ----------------
        try:
            dec, decide_ms, server_ms, shot_path = _run_manager_turn(
                agent,
                state=state,
                screen=screen,
                step_num=step_num,
                shot_path=shot_path,
                obs_ms=obs_ms,
            )
        except LLMClientError as exc:
            _emit_event(agent, ErrorEvent(step=step_num, scope="manager", error=str(exc)[:200]))
            stop_reason = "manager_error"
            break
        except Exception as exc:
            _emit_event(agent, ErrorEvent(step=step_num, scope="manager", error=str(exc)[:200]))
            stop_reason = "manager_error"
            break

        accomplished = bool(getattr(dec, "request_accomplished", False)) or str(
            getattr(dec, "action", "") or ""
        ).strip().upper() == "DONE"
        if accomplished:
            success = True
            stop_reason = "goal_completed"
            break

        manager_in_tok = int(getattr(dec, "input_tokens", 0) or 0)
        manager_out_tok = int(getattr(dec, "output_tokens", 0) or 0)
        dec_action_str = str(getattr(dec, "action", "") or "").strip().upper()
        direct_action: AgentAction | None = None
        if dec_action_str and dec_action_str in ActionType._value2member_map_:
            direct_action = AgentAction(
                action=ActionType(dec_action_str),
                target_index=getattr(dec, "target_index", None),
                tap_xy=getattr(dec, "tap_xy", None),
                text=getattr(dec, "text", None),
                bundle_name=getattr(dec, "bundle_name", None),
                submit=bool(getattr(dec, "submit", False)),
                confidence=0.90,
                source="llm",
                note=str(getattr(dec, "reasoning", "") or "")[:80],
            )

        # ---------------- Direct manager action ----------------
        if direct_action is not None:
            _emit_event(
                agent,
                ExecutorInputEvent(
                    step=step_num,
                    current_subgoal=state.current_subgoal or "(direct action)",
                    backend="manager",
                ),
            )
            trace = _execute_direct_action(
                agent,
                state=state,
                screen=screen,
                action=direct_action,
                step_num=step_num,
                obs_ms=obs_ms,
                decide_ms=decide_ms,
                server_ms=server_ms,
                llm_in_tok=manager_in_tok,
                llm_out_tok=manager_out_tok,
                shot_path=shot_path,
            )
            _emit_event(
                agent,
                ExecutorResultEvent(
                    step=step_num,
                    action=direct_action.to_dict(),
                    outcome=bool(trace.executed and not trace.error),
                    error=str(trace.error or ""),
                    summary=trace.target_label,
                    backend="manager",
                ),
            )
            if agent.step_delay_sec > 0:
                launched = direct_action.action == ActionType.OPEN_APP or (
                    screen.foreground_bundle in agent.LAUNCHER_BUNDLES
                    and direct_action.action == ActionType.TAP
                )
                time.sleep(max(agent.step_delay_sec, 1.2) if launched else agent.step_delay_sec)
            continue

        # ---------------- Delegate single action to executor ----------------
        subgoal = state.current_subgoal
        if not subgoal:
            # Manager gave neither finish, action, nor subgoal; treat as an error turn
            _emit_event(
                agent,
                ErrorEvent(step=step_num, scope="manager", error="empty manager decision (no subgoal)"),
            )
            continue

        input_text = state.pending_input_text or extract_input_text_from_goal(subgoal)
        _emit_event(
            agent,
            ExecutorInputEvent(
                step=step_num,
                current_subgoal=subgoal,
                backend=state.active_backend,
            ),
        )

        decision = _run_executor_backend(
            agent,
            state=state,
            screen=screen,
            subgoal=subgoal,
            input_text=input_text,
            step_num=step_num,
            shot_path=shot_path,
        )

        # Emit Jev telemetry + dataset record
        if decision.backend == "jev":
            selected_el = (
                screen.find_by_index(decision.action.target_index)
                if decision.action is not None and decision.action.target_index is not None
                else None
            )
            selected_label = (
                selected_el.to_jev_label(max_text_len=18) if selected_el is not None else decision.selected_label
            )
            _emit_event(
                agent,
                JevResponseEvent(
                    step=step_num,
                    action=decision.raw_action.get("action", "")
                    if decision.raw_action
                    else (decision.action.action.value if decision.action else ""),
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
            record = {
                "step": step_num,
                "goal": state.goal,
                "subgoal": subgoal,
                "input_text": input_text,
                "foreground": screen.foreground_bundle,
                "request_id": uuid.uuid4().hex[:10],
                "jev_action": decision.raw_action.get("action", "")
                if decision.raw_action
                else (decision.action.action.value if decision.action else ""),
                "jev_target": decision.action.target_index if decision.action else None,
                "selected_label": selected_label,
                "confidence": float(decision.confidence),
                "abstain": bool(decision.abstain),
                "abstain_reason": decision.abstain_reason,
                "error": decision.error,
                "latency_ms": decision.latency_ms,
                "jev_tokens": decision.jev_tokens,
            }
            state.jev_records.append(record)

        state.total_jev_tokens += int(decision.jev_tokens)
        if decision.backend == "llm":
            state.total_llm_tokens += int(decision.llm_input_tokens) + int(decision.llm_output_tokens)

        if decision.action is not None:
            _emit_event(
                agent,
                ExecutorActionEvent(
                    step=step_num,
                    action_json=decision.action.to_dict(),
                    thought=decision.thought,
                    description=decision.description or describe_action_for_ledger(decision.action, screen),
                    backend=decision.backend,
                ),
            )

        trace = _execute_backend_decision(
            agent,
            state=state,
            screen=screen,
            decision=decision,
            step_num=step_num,
            obs_ms=obs_ms,
            shot_path=shot_path,
        )
        # Augment jev_records with execution result after it happens
        if state.jev_records and state.jev_records[-1].get("step") == step_num:
            state.jev_records[-1]["executed"] = bool(trace.executed)
            state.jev_records[-1]["exec_result"] = trace.error or ("ok" if trace.executed else "failed")

        _emit_event(
            agent,
            ExecutorResultEvent(
                step=step_num,
                action=decision.action.to_dict() if decision.action is not None else {},
                outcome=bool(trace.executed and not trace.error),
                error=str(trace.error or decision.error or decision.abstain_reason or ""),
                summary=trace.target_label or decision.description,
                backend=decision.backend,
            ),
        )

        _maybe_trip_circuit_breaker(agent, state=state, step_num=step_num, decision=decision)

        if agent.step_delay_sec > 0 and decision.action is not None:
            launched = decision.action.action == ActionType.OPEN_APP or (
                screen.foreground_bundle in agent.LAUNCHER_BUNDLES
                and decision.action.action == ActionType.TAP
            )
            time.sleep(max(agent.step_delay_sec, 1.2) if launched else agent.step_delay_sec)
    else:
        _emit_event(
            agent,
            StepBudgetExhaustedEvent(step=agent.max_steps, max_steps=agent.max_steps),
        )

    return _finalize_result(
        agent,
        state=state,
        success=success,
        stop_reason=stop_reason,
    )


__all__ = ["run_manager_loop"]
