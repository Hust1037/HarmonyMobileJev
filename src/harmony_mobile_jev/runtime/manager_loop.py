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
import re
import time
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import TYPE_CHECKING, Any

from ..cognition.checklist import (
    append_observed_texts,
    apply_manager_checklist_update,
    checklist_items_payload,
    evaluate_mismatch,
    format_checklist_for_prompt,
    rule_summary,
    tick_due_items,
    try_build_simple_checklist,
)
from ..cognition.llm_client import LLMClientError, LLMDecision
from ..cognition.planner import PlanStep
from ..core.intent import (
    _NEEDS_PLAN_CUE_RE,
    _SYS2_CAPABILITY_RE,
    extract_input_text_from_goal,
    extract_target_app_names,
    extract_target_literals,
    literal_matches_text,
    resolve_target_app_bundle,
)
from ..core.models import (
    ActionType,
    AgentAction,
    NormalizedScreen,
    RunResult,
    StepTrace,
    compute_page_signature,
)
from ..execution.guard import NavigationGuard, match_dangerous_action
from ..reporting.console import format_tool_output
from ..reporting.reporter import reset_run_artifacts, write_run_artifacts
from .events import (
    BackendFallbackEvent,
    ChecklistCreatedEvent,
    ChecklistItemEscalatedEvent,
    ChecklistItemTickedEvent,
    ChecklistUpdatedEvent,
    DangerBlockedEvent,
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
    MismatchBlockedEvent,
    MismatchFallbackEvent,
    ResultEvent,
    RetryEvent,
    StartEvent,
    StepBudgetExhaustedEvent,
    StepLatencyEvent,
    TickRuleRejectedEvent,
    ToolExecutionEvent,
    UIStateDiffEvent,
)
from .executor_backends import (
    BackendDecision,
    JevBackend,
    LlmBackend,
    _excluded_targets,
    compare_screens,
    describe_action_for_ledger,
    stable_element_identity,
)
from .run_state import RunState

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent


def _emit_event(agent: HarmonyMobileJevAgent, event: Any) -> None:
    payload = event.to_dict()
    etype = payload.pop("type", getattr(event, "type", "event"))
    agent._emit(str(etype), **payload)


def _observe_screen(
    agent: HarmonyMobileJevAgent, step_num: int
) -> tuple[NormalizedScreen, str | None, float, float, float]:
    screen, obs_ms, dump_ms, normalize_ms = agent._observe_timed()
    shot_path = agent._save_step_screenshot(step_num)
    return screen, shot_path, obs_ms, dump_ms, normalize_ms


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
    state.checklist_mode = bool(getattr(agent, "checklist_mode", False))
    try:
        fg_now, _ = agent.driver.get_foreground_app()
    except Exception:
        fg_now = ""
    state.initial_bundle = str(fg_now or "")
    if state.checklist_mode:
        state.metrics = _init_checklist_metrics()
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
    el_ref = (
        screen.find_by_index(action.target_index)
        if action.target_index is not None
        else None
    )
    stable_id = stable_element_identity(el_ref, screen) if el_ref is not None else ""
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
            "stable_id": stable_id,
            "page_sig": compute_page_signature(screen),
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
    escalation_note: str = "",
    checklist_mode: bool = False,
    checklist_text: str = "",
) -> tuple[Any, float, float | None, str | None]:
    """Call Manager LLM; returns (decision, decide_ms, server_ms, shot_path_used)."""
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
        checklist_mode=checklist_mode,
        checklist_text=checklist_text,
        escalation_note=escalation_note,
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
    if state.checklist_mode:
        # Checklist mode: only transport-level failures lock the backend for the run;
        # BLOCKED/abstain escalations stay per-item and hand control back to Jev afterwards.
        should_trip = state.consecutive_jev_failures >= 3
        if not should_trip:
            return
        reason = f"jev_errors={state.consecutive_jev_failures}"
    else:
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


# ---------------------------------------------------------------------------
# Checklist mode (Manager checklist + Jev multi-step polling)
# ---------------------------------------------------------------------------
_MAX_FINAL_REVIEW_CALLS = 4
_MAX_ITEM_ESCALATIONS = 2
_MAX_ITEM_MANAGER_TURNS = 4

_CHECKLIST_MATCH_COUNT_RE = re.compile(r"match_candidates=\[([^\]]*)\]")


def _init_checklist_metrics() -> dict[str, Any]:
    return {
        "mode": "manager_checklist",
        "steps_total": 0,
        "observe_ms": 0.0,
        "observe_dump_ms": 0.0,
        "observe_normalize_ms": 0.0,
        "observe_count": 0,
        "sleep_ms": 0.0,
        "sleep_count": 0,
        "execute_ms": 0.0,
        "wall_ms": 0.0,
        "jev_ms": 0.0,
        "jev_calls": 0,
        "llm_ms": 0.0,
        "jev_steps": 0,
        "llm_manager_calls": 0,
        "llm_executor_steps": 0,
        "items_total": 0,
        "items_ticked_by_rule": 0,
        "items_dropped_by_manager": 0,
        "false_ticks": 0,
        "missed_ticks": 0,
        "tick_rule_rejected": 0,
        "escalations": {},
        "jev_only_success": False,
    }


@dataclass
class _ChecklistManagerResult:
    finished: bool = False
    success: bool = False
    stop_reason: str = ""
    acted: bool = False
    updated: bool = False


def _fingerprint_cycle(state: RunState, screen: NormalizedScreen) -> bool:
    observations = [s.screen_fingerprint for s in state.steps[-3:]] + [screen.fingerprint]
    if len(observations) < 4:
        return False
    a, b, c, d = observations[-4], observations[-3], observations[-2], observations[-1]
    return a == c and b == d and a != b


def _sleep_after_execution(
    agent: HarmonyMobileJevAgent,
    screen: NormalizedScreen,
    action: AgentAction | None,
) -> float:
    """Settle after an action; returns the milliseconds actually slept."""
    if agent.step_delay_sec <= 0 or action is None:
        return 0.0
    launched = action.action == ActionType.OPEN_APP or (
        screen.foreground_bundle in agent.LAUNCHER_BUNDLES and action.action == ActionType.TAP
    )
    delay = max(agent.step_delay_sec, 1.2) if launched else agent.step_delay_sec
    t0 = time.perf_counter()
    time.sleep(delay)
    return (time.perf_counter() - t0) * 1000.0


def _accumulate_sleep(metrics: dict[str, Any], slept_ms: float) -> None:
    if slept_ms <= 0:
        return
    metrics["sleep_ms"] = float(metrics.get("sleep_ms", 0.0)) + slept_ms
    metrics["sleep_count"] = int(metrics.get("sleep_count", 0)) + 1


def _checklist_escalation_note(reason: str, item: PlanStep | None, state: RunState) -> str:
    bits = [f"reason={reason}"]
    if item is not None:
        rule_desc = rule_summary(item.tick_rule) or "none (semantic review needed)"
        bits.append(
            f"item=#{item.id} intent={item.intent[:80]!r} "
            f"attempts={item.attempts}/{item.step_budget} rule={rule_desc}"
        )
    ledger: list[str] = []
    for trace in state.steps[-3:]:
        tgt = f"[{trace.action.target_index}]" if trace.action.target_index is not None else ""
        status = "ok" if (trace.executed and not trace.error) else f"fail:{(trace.error or 'unknown')[:28]}"
        ledger.append(f"#{trace.step} {trace.action.action.value}{tgt} {status}")
    if ledger:
        bits.append("recent=" + "; ".join(ledger))
    return " | ".join(bits)[:600]


def _direct_action_from_decision(dec: Any) -> AgentAction | None:
    dec_action_str = str(getattr(dec, "action", "") or "").strip().upper()
    if dec_action_str and dec_action_str in ActionType._value2member_map_:
        return AgentAction(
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
    return None


def _execute_manager_direct_action(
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
        action=action,
        step_num=step_num,
        obs_ms=obs_ms,
        decide_ms=decide_ms,
        server_ms=server_ms,
        llm_in_tok=llm_in_tok,
        llm_out_tok=llm_out_tok,
        shot_path=shot_path,
    )
    _emit_event(
        agent,
        ExecutorResultEvent(
            step=step_num,
            action=action.to_dict(),
            outcome=bool(trace.executed and not trace.error),
            error=str(trace.error or ""),
            summary=trace.target_label,
            backend="manager",
        ),
    )
    return trace


def _manager_turn_checklist(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    screen: NormalizedScreen,
    shot_path: str | None,
    step_num: int,
    obs_ms: float,
    reason: str,
    item: PlanStep | None,
) -> _ChecklistManagerResult:
    metrics = state.metrics
    metrics["llm_manager_calls"] = int(metrics.get("llm_manager_calls", 0)) + 1
    # The Manager may change semantics without changing the screen; drop cached rankings.
    state.jev_ranking_cache.clear()
    escalation_note = _checklist_escalation_note(reason, item, state)
    checklist_text = format_checklist_for_prompt(state.steps_plan)
    if item is not None:
        state.current_subgoal = item.intent
    try:
        dec, decide_ms, server_ms, shot_path = _run_manager_turn(
            agent,
            state=state,
            screen=screen,
            step_num=step_num,
            shot_path=shot_path,
            obs_ms=obs_ms,
            escalation_note=escalation_note,
            checklist_mode=True,
            checklist_text=checklist_text,
        )
    except Exception as exc:
        _emit_event(agent, ErrorEvent(step=step_num, scope="manager", error=str(exc)[:200]))
        return _ChecklistManagerResult(finished=True, success=False, stop_reason="manager_error")

    metrics["llm_ms"] = float(metrics.get("llm_ms", 0.0)) + float(decide_ms or 0.0)
    accomplished = bool(getattr(dec, "request_accomplished", False)) or str(
        getattr(dec, "action", "") or ""
    ).strip().upper() == "DONE"
    if accomplished:
        return _ChecklistManagerResult(finished=True, success=True, stop_reason="goal_completed")

    info = apply_manager_checklist_update(state, dec, screen=screen)
    if info.get("created"):
        _emit_event(
            agent,
            ChecklistCreatedEvent(step=step_num, items=checklist_items_payload(state.steps_plan)),
        )
    if info.get("changed"):
        _emit_event(
            agent,
            ChecklistUpdatedEvent(
                step=step_num,
                added_ids=[int(x) for x in info.get("added_ids") or []],
                kept_ids=[int(x) for x in info.get("kept_ids") or []],
                dropped_ids=[int(x) for x in info.get("dropped_ids") or []],
                reopened_ids=[int(x) for x in info.get("reopened_ids") or []],
            ),
        )
    metrics["items_total"] = int(metrics.get("items_total", 0)) + len(info.get("added_ids") or [])
    metrics["items_dropped_by_manager"] = int(metrics.get("items_dropped_by_manager", 0)) + len(
        info.get("dropped_ids") or []
    )
    metrics["false_ticks"] = int(metrics.get("false_ticks", 0)) + int(info.get("false_ticks", 0))
    for item_id, reject_reason in info.get("rejected") or []:
        metrics["tick_rule_rejected"] = int(metrics.get("tick_rule_rejected", 0)) + 1
        _emit_event(
            agent,
            TickRuleRejectedEvent(step=step_num, item_id=int(item_id), reason=str(reject_reason)),
        )

    action = _direct_action_from_decision(dec)
    if action is not None:
        _execute_manager_direct_action(
            agent,
            state=state,
            screen=screen,
            action=action,
            step_num=step_num,
            obs_ms=obs_ms,
            decide_ms=decide_ms,
            server_ms=server_ms,
            llm_in_tok=int(getattr(dec, "input_tokens", 0) or 0),
            llm_out_tok=int(getattr(dec, "output_tokens", 0) or 0),
            shot_path=shot_path,
        )
        metrics["llm_executor_steps"] = int(metrics.get("llm_executor_steps", 0)) + 1
        _accumulate_sleep(metrics, _sleep_after_execution(agent, screen, action))
        return _ChecklistManagerResult(acted=True, updated=bool(info.get("changed")))
    return _ChecklistManagerResult(updated=bool(info.get("changed")))


def _try_build_simple_checklist_for_agent(
    agent: HarmonyMobileJevAgent,
    state: RunState,
    screen: NormalizedScreen,
) -> list[PlanStep] | None:
    names = extract_target_app_names(state.goal)
    if len(names) != 1 or not state.installed_apps:
        return None
    target = resolve_target_app_bundle(
        agent.driver, names[0], state.installed_apps, allow_device_scan=False
    )
    if not target:
        return None
    return try_build_simple_checklist(
        state.goal,
        screen=screen,
        installed_apps=state.installed_apps,
        initial_bundle=state.initial_bundle,
        target_bundle=target,
    )


def _checklist_input_text(item: PlanStep, state: RunState) -> str | None:
    rule = item.tick_rule if isinstance(item.tick_rule, dict) else None
    if rule is not None and rule.get("type") == "input_filled":
        text = str(rule.get("text") or "").strip()
        if text:
            return text
    return state.pending_input_text or extract_input_text_from_goal(item.intent)


def _checklist_gate_reason(
    agent: HarmonyMobileJevAgent,
    state: RunState,
    screen: NormalizedScreen,
    item: PlanStep,
) -> str | None:
    del agent
    has_interactive = any((el.clickable or el.editable) for el in screen.elements)
    if screen.needs_visual_fallback or not has_interactive:
        return "blind_spot"
    if item.attempts >= item.step_budget:
        return "item_budget_exhausted"
    if item.id in state.item_llm_owned:
        return "item_manager_owned"
    if (
        item.attempts >= 1
        and state.steps
        and state.steps[-1].screen_fingerprint == screen.fingerprint
        and "guard_blocked:" in str(state.steps[-1].error or "")
    ):
        return "guard_blocked"
    if state.unchanged_streak >= 2 or _fingerprint_cycle(state, screen):
        return "no_progress"
    return None


def _note_item_escalation(
    state: RunState, item: PlanStep | None, reason: str
) -> tuple[int, int, bool]:
    metrics = state.metrics
    esc_map = metrics.setdefault("escalations", {})
    if isinstance(esc_map, dict):
        esc_map[reason] = int(esc_map.get(reason, 0)) + 1
    if item is None:
        return 0, 0, False
    e_cnt = int(state.item_escalations.get(item.id, 0)) + 1
    t_cnt = int(state.item_manager_turns.get(item.id, 0)) + 1
    state.item_escalations[item.id] = e_cnt
    state.item_manager_turns[item.id] = t_cnt
    owned = e_cnt >= _MAX_ITEM_ESCALATIONS or t_cnt >= _MAX_ITEM_MANAGER_TURNS
    if owned:
        state.item_llm_owned.add(item.id)
    return e_cnt, t_cnt, owned


def _free_router_reason(state: RunState, item: PlanStep) -> str | None:
    """Escalate straight to the Manager for items a choice model structurally cannot do.

    Only free, already-available signals are used. Extraction / comparison / counting and
    clipboard / long-press gestures cannot be solved by picking one click element, so the
    Jev round-trip would be wasted.
    """
    intent = item.intent or ""
    if _SYS2_CAPABILITY_RE.search(intent) or _NEEDS_PLAN_CUE_RE.search(intent):
        counts = state.metrics.setdefault("router_decisions", {})
        if isinstance(counts, dict):
            counts["needs_llm"] = int(counts.get("needs_llm", 0)) + 1
        return "router_needs_llm"
    return None


def _router_direct_action(
    *,
    state: RunState,
    screen: NormalizedScreen,
    item: PlanStep,
    input_text: str | None,
) -> AgentAction | None:
    """Tap a uniquely literal-matched element without asking Jev.

    Returns None on zero or multiple hits: ambiguity must still go through Jev.
    """
    if input_text:
        return None
    literals = extract_target_literals(item.intent or "")
    if not literals:
        return None
    excluded = _excluded_targets(state, screen)
    hits = [
        el
        for el in screen.elements
        if el.clickable
        and not el.editable
        and el.index not in excluded
        and any(
            literal_matches_text(tok, f"{el.text} {el.description} {el.element_id}")
            for tok in literals
        )
    ]
    if len(hits) != 1:
        return None
    cand = AgentAction(
        action=ActionType.TAP,
        target_index=hits[0].index,
        confidence=1.0,
        source="rule",
        note=f"router_literal:{item.id}"[:80],
    )
    if evaluate_mismatch(item, BackendDecision(action=cand), screen)[0]:
        return None
    return cand


def _pick_mismatch_fallback(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    screen: NormalizedScreen,
    item: PlanStep,
    matched_indices: list[int],
    decision: BackendDecision,
) -> AgentAction | None:
    """Re-pick the best word-matching candidate using Jev's own probability ranking.

    Costs no extra Jev call and no extra observation; the caller executes the returned
    action in the same step instead of escalating to the Manager LLM. Returns None when
    the response carried no ranking, or when no matching candidate survives the filters.
    """
    del agent
    raw_probs = decision.raw_action.get("target_probs") or {}
    probs = {int(k): float(v) for k, v in raw_probs.items() if str(k).isdigit()}
    if not probs:
        return None
    excluded = _excluded_targets(state, screen)
    for idx in sorted(
        (i for i in matched_indices if i in probs and i not in excluded),
        key=lambda i: (-probs[i], i),
    ):
        el = screen.find_by_index(idx)
        if el is None or not el.clickable or el.editable:
            continue
        cand = AgentAction(
            action=ActionType.TAP,
            target_index=idx,
            confidence=probs[idx],
            source="jev",
            note=f"mismatch_fallback:{item.id}"[:80],
        )
        if evaluate_mismatch(item, BackendDecision(action=cand), screen)[0]:
            continue
        return cand
    return None


def _emit_jev_telemetry(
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
    state.jev_records.append(
        {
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
    )


def _run_checklist_step(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    screen: NormalizedScreen,
    shot_path: str | None,
    step_num: int,
    obs_ms: float,
) -> tuple[bool, bool, str]:
    """Run one checklist-mode step. Returns `(finished, success, stop_reason)`."""
    metrics = state.metrics

    for rec in tick_due_items(state, screen):
        metrics["items_ticked_by_rule"] = int(metrics.get("items_ticked_by_rule", 0)) + 1
        _emit_event(
            agent,
            ChecklistItemTickedEvent(
                step=step_num,
                item_id=int(rec["item_id"]),
                rule_type=str(rec["rule_type"]),
                evidence=str(rec["evidence"]),
            ),
        )
    append_observed_texts(state, screen)

    manager_called = False

    # ---- 1. Ensure a checklist exists
    if not state.steps_plan:
        built = _try_build_simple_checklist_for_agent(agent, state, screen)
        if built:
            state.steps_plan = built
            metrics["items_total"] = int(metrics.get("items_total", 0)) + len(built)
            _emit_event(
                agent,
                ChecklistCreatedEvent(step=step_num, items=checklist_items_payload(built)),
            )
        else:
            manager_called = True
            res = _manager_turn_checklist(
                agent,
                state=state,
                screen=screen,
                shot_path=shot_path,
                step_num=step_num,
                obs_ms=obs_ms,
                reason="init",
                item=None,
            )
            if res.finished:
                return True, res.success, res.stop_reason
            if res.acted:
                return False, False, ""
            if not state.steps_plan:
                return True, False, "manager_init_failed"

    while True:
        unfinished = [it for it in state.steps_plan if it.status not in {"done", "skipped"}]
        if not unfinished:
            if (
                state.final_review_calls == 0
                and int(metrics.get("llm_manager_calls", 0)) == 0
                and any(it.status == "done" for it in state.steps_plan)
                and all(
                    isinstance(it.tick_rule, dict) and bool(it.tick_rule.get("type"))
                    for it in state.steps_plan
                    if it.status == "done"
                )
            ):
                # Pure simple-checklist task: every item ticked by a closed rule and the
                # Manager was never consulted -> no extra LLM call.
                return True, True, "goal_completed"
            if manager_called or state.final_review_calls >= _MAX_FINAL_REVIEW_CALLS:
                return True, False, "final_review_exhausted"
            state.final_review_calls += 1
            manager_called = True
            res = _manager_turn_checklist(
                agent,
                state=state,
                screen=screen,
                shot_path=shot_path,
                step_num=step_num,
                obs_ms=obs_ms,
                reason="final_review",
                item=None,
            )
            if res.finished:
                return True, res.success, res.stop_reason
            if res.acted:
                return False, False, ""
            if any(it.status not in {"done", "skipped"} for it in state.steps_plan):
                continue
            return True, False, "manager_review_unresolved"

        current = unfinished[0]
        if current.status == "pending":
            current.status = "in_progress"
            current.activated_at_step = step_num
            current.tick_baseline_fp = screen.fingerprint
            current.tick_baseline_sig = compute_page_signature(screen)
            # The newly activated item may already be satisfied on this screen
            # (e.g. a later "arrived at page" rule) -> tick it immediately.
            for rec in tick_due_items(state, screen):
                metrics["items_ticked_by_rule"] = int(metrics.get("items_ticked_by_rule", 0)) + 1
                _emit_event(
                    agent,
                    ChecklistItemTickedEvent(
                        step=step_num,
                        item_id=int(rec["item_id"]),
                        rule_type=str(rec["rule_type"]),
                        evidence=str(rec["evidence"]),
                    ),
                )
            if current.status == "done":
                continue
        state.current_subgoal = current.intent

        gate_reason = _checklist_gate_reason(agent, state, screen, current)
        if gate_reason is None and getattr(agent, "router_enabled", False):
            gate_reason = _free_router_reason(state, current)
        if gate_reason:
            if manager_called:
                return False, False, ""
            manager_called = True
            e_cnt, _t_cnt, owned = _note_item_escalation(state, current, gate_reason)
            _emit_event(
                agent,
                ChecklistItemEscalatedEvent(
                    step=step_num,
                    item_id=current.id,
                    reason=gate_reason,
                    attempts=current.attempts,
                    escalations=e_cnt,
                    owned=owned,
                ),
            )
            prev_id = current.id
            res = _manager_turn_checklist(
                agent,
                state=state,
                screen=screen,
                shot_path=shot_path,
                step_num=step_num,
                obs_ms=obs_ms,
                reason=gate_reason,
                item=current,
            )
            if res.finished:
                return True, res.success, res.stop_reason
            if res.acted:
                return False, False, ""
            nxt = [it for it in state.steps_plan if it.status not in {"done", "skipped"}]
            if nxt and nxt[0].id != prev_id and nxt[0].id not in state.item_llm_owned:
                continue
            return False, False, ""

        # ---- Jev single-action executor
        input_text = _checklist_input_text(current, state)
        direct_action = (
            _router_direct_action(
                state=state, screen=screen, item=current, input_text=input_text
            )
            if getattr(agent, "router_literal_direct", False)
            else None
        )
        _emit_event(
            agent,
            ExecutorInputEvent(
                step=step_num,
                current_subgoal=current.intent,
                backend="rule" if direct_action is not None else state.active_backend,
            ),
        )
        state.last_decision_source = ""
        if direct_action is not None:
            decision = BackendDecision(
                action=direct_action,
                backend="rule",
                abstain=False,
                confidence=1.0,
                latency_ms=0.0,
                description=f"router literal direct -> #{direct_action.target_index}",
                raw_action={
                    "action": ActionType.TAP.value,
                    "target_index": direct_action.target_index,
                    "confidence": 1.0,
                    "router": "literal_direct",
                },
            )
            state.last_decision_source = "router_rule"
            counts = metrics.setdefault("router_decisions", {})
            if isinstance(counts, dict):
                counts["literal_direct"] = int(counts.get("literal_direct", 0)) + 1
            metrics["router_rule_steps"] = int(metrics.get("router_rule_steps", 0)) + 1
        else:
            decision = _run_executor_backend(
                agent,
                state=state,
                screen=screen,
                subgoal=current.intent,
                input_text=input_text,
                step_num=step_num,
                shot_path=shot_path,
            )
        if decision.backend == "jev":
            _emit_jev_telemetry(agent, state, screen, decision, step_num, current.intent, input_text)
            metrics["jev_ms"] = float(metrics.get("jev_ms", 0.0)) + float(decision.latency_ms or 0.0)
        elif decision.backend == "llm":
            metrics["llm_ms"] = float(metrics.get("llm_ms", 0.0)) + float(decision.latency_ms or 0.0)
        if not state.last_decision_source:
            state.last_decision_source = decision.backend
        state.total_jev_tokens += int(decision.jev_tokens)
        if decision.backend == "llm":
            state.total_llm_tokens += int(decision.llm_input_tokens) + int(decision.llm_output_tokens)

        escalation_reason: str | None = None
        action = decision.action
        if decision.abstain or action is None:
            escalation_reason = decision.abstain_reason or (
                "jev_error" if decision.error else "no_action"
            )
        if escalation_reason is None and action is not None and decision.backend == "jev":
            mismatch, matched_indices = evaluate_mismatch(current, decision, screen)
            if mismatch:
                chosen_el = (
                    screen.find_by_index(action.target_index)
                    if action.target_index is not None
                    else None
                )
                chosen_label = chosen_el.to_jev_label(max_text_len=18) if chosen_el is not None else ""
                m_obj = _CHECKLIST_MATCH_COUNT_RE.search(mismatch)
                matched_n = (
                    len([x for x in m_obj.group(1).split(",") if x.strip()]) if m_obj else 0
                )
                _emit_event(
                    agent,
                    MismatchBlockedEvent(
                        step=step_num,
                        item_id=current.id,
                        chosen_index=action.target_index,
                        chosen_label=chosen_label,
                        matched_candidates=matched_n,
                    ),
                )
                fallback_action = (
                    _pick_mismatch_fallback(
                        agent,
                        state=state,
                        screen=screen,
                        item=current,
                        matched_indices=matched_indices,
                        decision=decision,
                    )
                    if getattr(agent, "jev_mismatch_fallback", False)
                    else None
                )
                if fallback_action is not None:
                    fb_el = screen.find_by_index(fallback_action.target_index)
                    original_index = action.target_index
                    decision.action = fallback_action
                    decision.confidence = fallback_action.confidence
                    decision.confidence_raw = fallback_action.confidence
                    decision.selected_label = (
                        fb_el.to_jev_label(max_text_len=18) if fb_el is not None else ""
                    )
                    decision.description = (
                        f"mismatch fallback -> #{fallback_action.target_index} "
                        f"(p={fallback_action.confidence:.2f})"
                    )
                    action = fallback_action
                    state.last_decision_source = "jev_fallback"
                    metrics["jev_fallback_picks"] = (
                        int(metrics.get("jev_fallback_picks", 0)) + 1
                    )
                    # `_emit_jev_telemetry` already reported Jev's original pick, so this event is
                    # what tells an event consumer which target actually gets executed.
                    _emit_event(
                        agent,
                        MismatchFallbackEvent(
                            step=step_num,
                            item_id=current.id,
                            from_index=original_index,
                            to_index=fallback_action.target_index,
                            to_label=decision.selected_label,
                            probability=fallback_action.confidence,
                        ),
                    )
                    if state.jev_records and state.jev_records[-1].get("step") == step_num:
                        state.jev_records[-1]["mismatch_fallback_target"] = (
                            fallback_action.target_index
                        )
                else:
                    escalation_reason = "mismatch_blocked"
        if escalation_reason is None and action is not None:
            matched, keyword, target_label = match_dangerous_action(
                action, screen, getattr(agent, "danger_keywords", ())
            )
            if matched:
                policy = str(getattr(agent, "danger_policy", "block") or "block")
                _emit_event(
                    agent,
                    DangerBlockedEvent(
                        step=step_num,
                        item_id=current.id,
                        policy=policy,
                        keyword=keyword,
                        target_label=target_label,
                    ),
                )
                if policy == "block" and decision.backend in {"jev", "rule"}:
                    escalation_reason = "danger_blocked"

        if escalation_reason is not None and state.last_decision_source == "jev_reused":
            # A reused pick was vetoed: stop walking this ranking and ask Jev again next step.
            state.jev_ranking_cache.pop(
                (
                    current.intent,
                    screen.fingerprint,
                    compute_page_signature(screen),
                    input_text or "",
                ),
                None,
            )

        if escalation_reason is not None:
            current.attempts += 1
            e_cnt, _t_cnt, owned = _note_item_escalation(state, current, escalation_reason)
            _emit_event(
                agent,
                ChecklistItemEscalatedEvent(
                    step=step_num,
                    item_id=current.id,
                    reason=escalation_reason,
                    attempts=current.attempts,
                    escalations=e_cnt,
                    owned=owned,
                ),
            )
            if manager_called:
                # This step already used its single Manager turn (e.g. init); the
                # escalation is recorded and the next step will route it to Manager.
                return False, False, ""
            manager_called = True
            prev_id = current.id
            res = _manager_turn_checklist(
                agent,
                state=state,
                screen=screen,
                shot_path=shot_path,
                step_num=step_num,
                obs_ms=obs_ms,
                reason=escalation_reason,
                item=current,
            )
            if res.finished:
                return True, res.success, res.stop_reason
            if res.acted:
                return False, False, ""
            nxt = [it for it in state.steps_plan if it.status not in {"done", "skipped"}]
            if nxt and nxt[0].id != prev_id and nxt[0].id not in state.item_llm_owned:
                continue
            return False, False, ""

        assert action is not None
        _emit_event(
            agent,
            ExecutorActionEvent(
                step=step_num,
                action_json=action.to_dict(),
                thought=decision.thought,
                description=decision.description or describe_action_for_ledger(action, screen),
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
        if state.jev_records and state.jev_records[-1].get("step") == step_num:
            state.jev_records[-1]["executed"] = bool(trace.executed)
            state.jev_records[-1]["exec_result"] = trace.error or (
                "ok" if trace.executed else "failed"
            )
        _emit_event(
            agent,
            ExecutorResultEvent(
                step=step_num,
                action=action.to_dict(),
                outcome=bool(trace.executed and not trace.error),
                error=str(trace.error or decision.error or decision.abstain_reason or ""),
                summary=trace.target_label or decision.description,
                backend=decision.backend,
            ),
        )
        if decision.backend == "jev":
            metrics["jev_steps"] = int(metrics.get("jev_steps", 0)) + 1
            current.attempts += 1
        elif decision.backend == "rule":
            current.attempts += 1
        else:
            metrics["llm_executor_steps"] = int(metrics.get("llm_executor_steps", 0)) + 1
        _maybe_trip_circuit_breaker(agent, state=state, step_num=step_num, decision=decision)
        _accumulate_sleep(metrics, _sleep_after_execution(agent, screen, action))
        return False, False, ""


def _run_checklist_loop(agent: HarmonyMobileJevAgent, *, state: RunState) -> RunResult:
    """Checklist-driven Manager–Jev loop with Jev multi-step execution between Manager calls."""
    success = False
    stop_reason = "max_steps_reached"
    metrics = state.metrics if state.metrics else _init_checklist_metrics()
    state.metrics = metrics
    t_loop0 = time.perf_counter()
    for step_num in range(1, agent.max_steps + 1):
        try:
            screen, shot_path, obs_ms, dump_ms, normalize_ms = _observe_screen(agent, step_num)
        except Exception as exc:
            _emit_event(agent, ErrorEvent(step=step_num, scope="observe", error=str(exc)[:200]))
            stop_reason = "observe_error"
            break

        settle_sec = float(getattr(agent, "settle_reobserve_sec", 0.0) or 0.0)
        if (
            settle_sec > 0
            and state.steps
            and state.steps[-1].screen_fingerprint == screen.fingerprint
        ):
            t_settle = time.perf_counter()
            time.sleep(settle_sec)
            try:
                screen2, shot2, obs2, dump2, norm2 = _observe_screen(agent, step_num)
            except Exception:
                screen2 = None
            metrics["settle_ms"] = (
                float(metrics.get("settle_ms", 0.0)) + (time.perf_counter() - t_settle) * 1000.0
            )
            metrics["settle_reobserves"] = int(metrics.get("settle_reobserves", 0)) + 1
            if screen2 is not None:
                obs_ms += obs2
                dump_ms += dump2
                normalize_ms += norm2
                if screen2.fingerprint != screen.fingerprint:
                    metrics["settle_recoveries"] = int(metrics.get("settle_recoveries", 0)) + 1
                    screen, shot_path = screen2, shot2

        state.step_number = step_num
        metrics["steps_total"] = int(metrics.get("steps_total", 0)) + 1
        metrics["observe_ms"] = float(metrics.get("observe_ms", 0.0)) + float(obs_ms)
        metrics["observe_dump_ms"] = float(metrics.get("observe_dump_ms", 0.0)) + float(dump_ms)
        metrics["observe_normalize_ms"] = (
            float(metrics.get("observe_normalize_ms", 0.0)) + float(normalize_ms)
        )
        metrics["observe_count"] = int(metrics.get("observe_count", 0)) + 1
        state.visited_fps.add(screen.fingerprint)
        if state.nav_guard is not None:
            state.nav_guard.observe(screen)
        if state.steps:
            state.unchanged_streak = (
                state.unchanged_streak + 1
                if state.steps[-1].screen_fingerprint == screen.fingerprint
                else 0
            )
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

        esc_before = dict(metrics.get("escalations") or {})
        sleep_before = float(metrics.get("sleep_ms", 0.0))
        finished, ok, reason = _run_checklist_step(
            agent,
            state=state,
            screen=screen,
            shot_path=shot_path,
            step_num=step_num,
            obs_ms=obs_ms,
        )
        _emit_step_latency(
            agent,
            state=state,
            step_num=step_num,
            obs_ms=obs_ms,
            dump_ms=dump_ms,
            normalize_ms=normalize_ms,
            slept_ms=float(metrics.get("sleep_ms", 0.0)) - sleep_before,
            escalations_before=esc_before,
        )
        if finished:
            success = ok
            stop_reason = reason
            break
    else:
        _emit_event(
            agent,
            StepBudgetExhaustedEvent(step=agent.max_steps, max_steps=agent.max_steps),
        )
    metrics["wall_ms"] = (time.perf_counter() - t_loop0) * 1000.0
    metrics["execute_ms"] = sum(float(s.execute_ms or 0.0) for s in state.steps)
    return _finalize_result(agent, state=state, success=success, stop_reason=stop_reason)


def _emit_step_latency(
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
    """Emit one per-step latency attribution event (measurement only, no control flow)."""
    trace = state.steps[-1] if state.steps and state.steps[-1].step == step_num else None
    escalation = ""
    esc_after = state.metrics.get("escalations") or {}
    if isinstance(esc_after, dict):
        for reason, count in esc_after.items():
            if int(count) > int(escalations_before.get(reason, 0)):
                escalation = str(reason)
                break
    _emit_event(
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
    metrics_out: dict[str, Any] = {}
    if state.metrics:
        metrics_out = dict(state.metrics)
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
        reset_run_artifacts(agent.trace_dir)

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
    if state.checklist_mode:
        return _run_checklist_loop(agent, state=state)

    success = False
    stop_reason = "max_steps_reached"
    for step_num in range(1, agent.max_steps + 1):
        try:
            screen, shot_path, obs_ms, dump_ms, normalize_ms = _observe_screen(agent, step_num)
        except Exception as exc:
            _emit_event(agent, ErrorEvent(step=step_num, scope="observe", error=str(exc)[:200]))
            stop_reason = "observe_error"
            break

        state.step_number = step_num
        state.metrics["observe_ms"] = float(state.metrics.get("observe_ms", 0.0)) + float(obs_ms)
        state.metrics["observe_dump_ms"] = (
            float(state.metrics.get("observe_dump_ms", 0.0)) + float(dump_ms)
        )
        state.metrics["observe_normalize_ms"] = (
            float(state.metrics.get("observe_normalize_ms", 0.0)) + float(normalize_ms)
        )
        state.metrics["observe_count"] = int(state.metrics.get("observe_count", 0)) + 1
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
            t_sleep = time.perf_counter()
            time.sleep(max(agent.step_delay_sec, 1.2) if launched else agent.step_delay_sec)
            _accumulate_sleep(state.metrics, (time.perf_counter() - t_sleep) * 1000.0)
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
