"""Manager–Jev single-action tight feedback loop (Mobilerun-aligned)."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from ..cognition.llm_client import LLMClientError
from ..core.intent import extract_input_text_from_goal
from ..core.models import ActionType, AgentAction, RunResult
from ..reporting.reporter import reset_run_artifacts
from .checklist_helpers import check_premature_copy_skip, sanitize_premature_copy_memory
from .checklist_loop import run_checklist_loop
from .events import (
    ErrorEvent,
    ExecutorActionEvent,
    ExecutorInputEvent,
    ExecutorResultEvent,
    StartEvent,
    StepBudgetExhaustedEvent,
    UIStateDiffEvent,
)
from .executor_backends import compare_screens, describe_action_for_ledger
from .jev_loop import run_jev_loop
from .loop_common import (
    accumulate_sleep,
    emit_event,
    emit_jev_telemetry,
    execute_backend_decision,
    execute_direct_action,
    finalize_result,
    init_run_state,
    observe_screen,
    sleep_after_execution,
)
from .manager_backend import maybe_trip_circuit_breaker, run_executor_backend, run_manager_turn

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent

_maybe_trip_circuit_breaker = maybe_trip_circuit_breaker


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
        return run_jev_loop(
            agent,
            goal=goal,
            start_bundle=start_bundle,
            wait_sec=wait_sec,
            initial_memory=initial_memory,
            session_summary=session_summary,
        )

    if agent.trace_dir is not None:
        reset_run_artifacts(agent.trace_dir)

    state = init_run_state(
        agent,
        goal=goal,
        start_bundle=start_bundle,
        initial_memory=initial_memory,
        session_summary=session_summary,
    )
    emit_event(agent, StartEvent(goal=goal, brain=agent.brain, max_steps=agent.max_steps))
    if state.checklist_mode:
        return run_checklist_loop(agent, state=state)

    success = False
    stop_reason = "max_steps_reached"
    for step_num in range(1, agent.max_steps + 1):
        if agent.stop_event is not None and agent.stop_event.is_set():
            stop_reason = "stopped_by_user"
            break
        try:
            screen, shot_path, obs_ms, dump_ms, normalize_ms = observe_screen(agent, step_num)
        except Exception as exc:
            emit_event(agent, ErrorEvent(step=step_num, scope="observe", error=str(exc)[:200]))
            stop_reason = "observe_error"
            break

        state.step_number = step_num
        state.metrics["observe_ms"] = float(state.metrics.get("observe_ms", 0.0)) + float(obs_ms)
        state.metrics["observe_dump_ms"] = float(state.metrics.get("observe_dump_ms", 0.0)) + float(dump_ms)
        state.metrics["observe_normalize_ms"] = float(state.metrics.get("observe_normalize_ms", 0.0)) + float(normalize_ms)
        state.metrics["observe_count"] = int(state.metrics.get("observe_count", 0)) + 1
        state.visited_fps.add(screen.fingerprint)
        if state.nav_guard is not None:
            state.nav_guard.observe(screen)

        if state.steps:
            prev_trace = state.steps[-1]
            state.unchanged_streak = state.unchanged_streak + 1 if prev_trace.screen_fingerprint == screen.fingerprint else 0

        diff = compare_screens(state.current_screen, screen)
        state.previous_screen = state.current_screen
        state.current_screen = screen
        emit_event(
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

        try:
            dec, decide_ms, server_ms, shot_path = run_manager_turn(
                agent,
                state=state,
                screen=screen,
                step_num=step_num,
                shot_path=shot_path,
                obs_ms=obs_ms,
            )
        except LLMClientError as exc:
            emit_event(agent, ErrorEvent(step=step_num, scope="manager", error=str(exc)[:200]))
            stop_reason = "manager_error"
            break
        except Exception as exc:
            emit_event(agent, ErrorEvent(step=step_num, scope="manager", error=str(exc)[:200]))
            stop_reason = "manager_error"
            break

        accomplished = bool(getattr(dec, "request_accomplished", False)) or str(
            getattr(dec, "action", "") or ""
        ).strip().upper() == "DONE"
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
        blocked_skip, block_reason, src_app, src_bundle = check_premature_copy_skip(
            agent, state=state, screen=screen, action=direct_action, accomplished=accomplished
        )
        if blocked_skip:
            accomplished = False
            sanitize_premature_copy_memory(state)
            state.memory.update([f"[guard] 拦截跳过{src_app}复制({block_reason})：必须先执行长按→全选→复制"])
            if src_bundle and screen.foreground_bundle != src_bundle:
                direct_action = AgentAction(
                    action=ActionType.OPEN_APP,
                    bundle_name=src_bundle,
                    confidence=0.95,
                    source="guard",
                    note=f"guard: open {src_app} to copy first",
                )
            else:
                direct_action = None
                state.current_subgoal = f"在{src_app}中进入目标笔记并长按正文全选点击复制"

        if accomplished:
            success = True
            stop_reason = "goal_completed"
            break

        if direct_action is not None:
            emit_event(
                agent,
                ExecutorInputEvent(
                    step=step_num,
                    current_subgoal=state.current_subgoal or "(direct action)",
                    backend="manager",
                ),
            )
            trace = execute_direct_action(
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
            emit_event(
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
            accumulate_sleep(state.metrics, sleep_after_execution(agent, screen, direct_action))
            continue

        subgoal = state.current_subgoal
        if not subgoal:
            emit_event(agent, ErrorEvent(step=step_num, scope="manager", error="empty manager decision (no subgoal)"))
            continue

        input_text = state.pending_input_text or extract_input_text_from_goal(subgoal)
        emit_event(
            agent,
            ExecutorInputEvent(step=step_num, current_subgoal=subgoal, backend=state.active_backend),
        )
        decision = run_executor_backend(
            agent,
            state=state,
            screen=screen,
            subgoal=subgoal,
            input_text=input_text,
            step_num=step_num,
            shot_path=shot_path,
        )
        if decision.backend == "jev":
            emit_jev_telemetry(agent, state, screen, decision, step_num, subgoal, input_text)

        state.total_jev_tokens += int(decision.jev_tokens)
        if decision.backend == "llm":
            state.total_llm_tokens += int(decision.llm_input_tokens) + int(decision.llm_output_tokens)

        if decision.action is not None:
            emit_event(
                agent,
                ExecutorActionEvent(
                    step=step_num,
                    action_json=decision.action.to_dict(),
                    thought=decision.thought,
                    description=decision.description or describe_action_for_ledger(decision.action, screen),
                    backend=decision.backend,
                ),
            )

        trace = execute_backend_decision(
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
            state.jev_records[-1]["exec_result"] = trace.error or ("ok" if trace.executed else "failed")

        emit_event(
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

        maybe_trip_circuit_breaker(agent, state=state, step_num=step_num, decision=decision)
        accumulate_sleep(state.metrics, sleep_after_execution(agent, screen, decision.action))
    else:
        emit_event(agent, StepBudgetExhaustedEvent(step=agent.max_steps, max_steps=agent.max_steps))

    return finalize_result(agent, state=state, success=success, stop_reason=stop_reason)


__all__ = ["_maybe_trip_circuit_breaker", "run_manager_loop"]
