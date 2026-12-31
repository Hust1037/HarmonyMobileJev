"""Unified pure-Jev execution loop (`brain='jev'`, no LLM dependency)."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from ..cognition.criteria import (
    build_app_criteria,
    build_interactive_criteria,
    resolve_jev_max_candidates,
    resolve_jev_max_elements,
)
from ..cognition.jev_client import JevClientError, make_choice
from ..core.intent import extract_input_text_from_goal
from ..core.models import ActionType, AgentAction, NormalizedScreen, RunResult
from ..reporting.reporter import reset_run_artifacts
from .events import ErrorEvent, JevResponseEvent, StartEvent
from .jev_ranking import _excluded_targets, datetime_ms, resolve_jev_chosen_target
from .loop_common import (
    accumulate_sleep,
    emit_event,
    finalize_result,
    init_run_state,
    observe_screen,
    record_state_outcome,
    sleep_after_execution,
)

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent
    from .run_state import RunState

_OVERLAY_KWS = ("粘贴", "历史", "建议", "猜你想搜", "清空", "取消")


def _decide_pure_jev_step(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    screen: NormalizedScreen,
    step_num: int,
    shot_path: str | None,
) -> tuple[AgentAction | None, float, float | None, int, bool, dict[str, Any]]:
    """Ask Jev System One for the next single action under pure-Jev mode."""
    assert agent.jev is not None
    excluded = _excluded_targets(state, screen)
    visited_targets = [s.target_label for s in state.steps if s.target_label]
    input_text = extract_input_text_from_goal(state.goal)
    editable_els = [e for e in screen.elements if e.editable and e.index not in excluded]
    need_input = bool(input_text and editable_els)

    max_items = resolve_jev_max_candidates(default=32)
    interactive_criteria = build_interactive_criteria(
        screen,
        max_items=max_items,
        goal=state.goal,
        visited_targets=visited_targets,
        excluded_indices=excluded,
        boost_search_ui=bool(input_text and not editable_els),
        compact=True,
        query_subject=input_text or "",
    )
    on_launcher = not screen.foreground_bundle or screen.foreground_bundle in agent.LAUNCHER_BUNDLES
    app_criteria: dict[str, str] = {}
    if on_launcher and state.installed_apps:
        app_criteria = build_app_criteria(
            state.installed_apps,
            state.goal,
            max_items=12,
            compact=True,
            require_match=True,
        ) or build_app_criteria(state.installed_apps, state.goal, max_items=12, compact=True)

    action_criteria: dict[str, str] = {}
    if app_criteria:
        action_criteria[ActionType.OPEN_APP.value] = "Open app"
    if interactive_criteria:
        action_criteria[ActionType.TAP.value] = "Tap target"
    if need_input:
        action_criteria[ActionType.TYPE_TEXT.value] = f"Type '{input_text[:16]}'"
    action_criteria[ActionType.SCROLL_DOWN.value] = "Scroll down"
    action_criteria[ActionType.SCROLL_UP.value] = "Scroll up"
    looks_like_overlay = bool(
        not need_input
        and (
            screen.ime_window_visible
            or screen.overlay_window_visible
            or (
                len(screen.elements) <= 22
                and any(
                    kw in (el.text or el.description or "")
                    for el in screen.elements
                    for kw in _OVERLAY_KWS
                )
            )
        )
    )
    if screen.ime_window_visible and not need_input:
        action_criteria[ActionType.BACK.value] = "Back (close keyboard/IME)"
    elif looks_like_overlay:
        action_criteria[ActionType.BACK.value] = "Back (close popup/keyboard)"
    else:
        action_criteria[ActionType.BACK.value] = "Back"
    action_criteria[ActionType.DONE.value] = "Goal done"

    questions: dict[str, dict[str, Any]] = {
        "action": make_choice(f"Goal: {state.goal[:180]}. Pick next action.", action_criteria),
    }
    if len(interactive_criteria) >= 2:
        questions["target"] = make_choice("Pick target element index", interactive_criteria)
    if len(app_criteria) >= 2:
        questions["app"] = make_choice("Pick bundle_name to launch", app_criteria)

    prio_indices = {int(k) for k in interactive_criteria if k.isdigit()}
    has_target_q = "target" in questions
    jev_max_elements = resolve_jev_max_elements(default=8 if has_target_q else 12)
    state_payload: dict[str, Any] = {
        "goal": state.goal[:160],
        "screen": screen.to_jev_state(
            max_elements=jev_max_elements,
            max_text_len=24,
            priority_indices=prio_indices or None,
            exclude_indices=excluded or None,
        ),
    }
    recent = agent._compact_recent_actions_for_jev(
        state.steps,
        limit=2,
        current_fingerprint=screen.fingerprint,
        current_element_count=len(screen.elements),
        current_bundle=screen.foreground_bundle,
    )
    if recent:
        state_payload["recent_actions"] = recent
    warning = agent._unchanged_screen_warning(state.steps, screen)
    if warning:
        state_payload["last_action_warning"] = warning

    t0 = datetime_ms()
    jev_resp = agent._call_jev(state_payload, questions, shot_path)
    decide_ms = jev_resp.latency_ms or max(0.0, datetime_ms() - t0)

    act_res = jev_resp.choices.get("action")
    chosen_str = act_res.choice if act_res else ""
    conf = act_res.confidence if act_res else 0.0
    chosen_act = (
        ActionType(chosen_str)
        if chosen_str in ActionType._value2member_map_
        else ActionType.WAIT
    )

    if chosen_act == ActionType.DONE:
        return (
            AgentAction(action=ActionType.DONE, confidence=conf, source="jev", note="Jev chose DONE"),
            decide_ms,
            jev_resp.server_latency_ms,
            jev_resp.input_tokens,
            True,
            {"selected_label": ""},
        )

    target_idx: int | None = None
    bundle_name: str | None = None
    selected_label = ""
    if chosen_act in {ActionType.TAP, ActionType.TYPE_TEXT}:
        t_res = jev_resp.choices.get("target")
        target_idx, conf, selected_label, abstain_reason = resolve_jev_chosen_target(
            chosen_act=chosen_act.value,
            t_res=t_res,
            interactive_criteria=interactive_criteria,
            screen=screen,
            editable_els=editable_els,
            confidence=conf,
        )
        if abstain_reason is not None or (
            target_idx is not None
            and (
                (len(interactive_criteria) >= 2 and str(target_idx) not in interactive_criteria and chosen_act == ActionType.TAP)
                or target_idx in excluded
            )
        ):
            chosen_act = ActionType.SCROLL_DOWN
            target_idx = None
            selected_label = ""
    elif chosen_act == ActionType.OPEN_APP:
        a_res = jev_resp.choices.get("app")
        if a_res is not None and a_res.choice:
            bundle_name = a_res.choice
        elif len(app_criteria) >= 1:
            bundle_name = next(iter(app_criteria))

    # Guard against frozen screens on low confidence
    if state.unchanged_streak >= 2 and conf < agent.hybrid_conf_threshold:
        guard_back = AgentAction(
            action=ActionType.BACK,
            confidence=1.0,
            source="guard",
            note=f"Low confidence ({conf:.2f}) while screen unchanged",
        )
        if state.nav_guard is None or not state.nav_guard.would_exit_expected_app(
            guard_back, screen, expected_app_bundles=state.expected_app_bundles
        ):
            return (
                guard_back,
                decide_ms,
                jev_resp.server_latency_ms,
                jev_resp.input_tokens,
                False,
                {"selected_label": ""},
            )

    action = AgentAction(
        action=chosen_act,
        target_index=target_idx,
        text=input_text if chosen_act == ActionType.TYPE_TEXT else None,
        bundle_name=bundle_name,
        confidence=conf,
        source="jev",
    )
    return (
        action,
        decide_ms,
        jev_resp.server_latency_ms,
        jev_resp.input_tokens,
        False,
        {"selected_label": selected_label},
    )


def run_jev_loop(
    agent: HarmonyMobileJevAgent,
    *,
    goal: str,
    start_bundle: str | None = None,
    wait_sec: float | None = None,
    initial_memory: list[str] | None = None,
    session_summary: str = "",
) -> RunResult:
    """Execute goal automation using pure System One (Jev) without an LLM Manager."""
    del wait_sec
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
            state.unchanged_streak = (
                state.unchanged_streak + 1
                if state.steps[-1].screen_fingerprint == screen.fingerprint
                else 0
            )
        else:
            state.unchanged_streak = 0

        state.previous_screen = state.current_screen
        state.current_screen = screen
        agent._emit("step_start", step=step_num, max_steps=agent.max_steps, screen=screen)
        if screen.sanitizer_alerts:
            agent._emit("sanitizer_alert", step=step_num, alerts=screen.sanitizer_alerts)

        try:
            action, decide_ms, server_ms, jev_tok, is_done, meta = _decide_pure_jev_step(
                agent,
                state=state,
                screen=screen,
                step_num=step_num,
                shot_path=shot_path,
            )
        except JevClientError as exc:
            emit_event(agent, ErrorEvent(step=step_num, scope="jev", error=str(exc)[:200]))
            stop_reason = "jev_error"
            break

        assert action is not None
        state.total_jev_tokens += jev_tok
        emit_event(
            agent,
            JevResponseEvent(
                step=step_num,
                action=action.action.value,
                target=str(action.target_index) if action.target_index is not None else "",
                confidence=float(action.confidence),
                abstain=False,
                selected_label=str(meta.get("selected_label") or ""),
                latency_ms=float(decide_ms),
                model="jev",
                input_tokens=int(jev_tok),
                server_latency_ms=server_ms,
            ),
        )
        state.jev_records.append({
            "step": step_num,
            "goal": state.goal,
            "subgoal": state.goal,
            "foreground": screen.foreground_bundle,
            "request_id": uuid.uuid4().hex[:10],
            "jev_action": action.action.value,
            "jev_target": action.target_index,
            "selected_label": str(meta.get("selected_label") or ""),
            "confidence": float(action.confidence),
            "latency_ms": float(decide_ms),
            "jev_tokens": int(jev_tok),
        })

        if is_done:
            trace = agent._execute_and_record_step(
                steps=state.steps,
                step_num=step_num,
                screen=screen,
                action=action,
                obs_ms=obs_ms,
                decide_ms=decide_ms,
                server_decide_ms=server_ms,
                jev_in_tok=jev_tok,
                shot_path=shot_path,
            )
            state.jev_records[-1]["executed"] = bool(trace.executed)
            state.jev_records[-1]["exec_result"] = trace.error or ("ok" if trace.executed else "failed")
            record_state_outcome(
                state,
                step_num=step_num,
                action=action,
                executed=trace.executed,
                error=trace.error,
                screen=screen,
                backend=str(action.source),
                trace=trace,
            )
            success = True
            stop_reason = "goal_completed"
            break

        if state.nav_guard is not None:
            if state.nav_guard.would_exit_expected_app(
                action, screen, expected_app_bundles=state.expected_app_bundles
            ):
                agent._emit("guard_blocked", step=step_num, reason=f"Blocked BACK at root of {screen.foreground_bundle}")
                action = AgentAction(action=ActionType.WAIT, confidence=1.0, source="guard", note="guard_blocked BACK")

        trace = agent._execute_and_record_step(
            steps=state.steps,
            step_num=step_num,
            screen=screen,
            action=action,
            obs_ms=obs_ms,
            decide_ms=decide_ms,
            server_decide_ms=server_ms,
            jev_in_tok=jev_tok,
            shot_path=shot_path,
        )
        if state.nav_guard is not None and trace.executed and not trace.error:
            state.nav_guard.record_action(action)
        state.jev_records[-1]["executed"] = bool(trace.executed)
        state.jev_records[-1]["exec_result"] = trace.error or ("ok" if trace.executed else "failed")
        record_state_outcome(
            state,
            step_num=step_num,
            action=action,
            executed=trace.executed,
            error=trace.error,
            screen=screen,
            backend=str(action.source),
            trace=trace,
        )
        accumulate_sleep(state.metrics, sleep_after_execution(agent, screen, action))

    return finalize_result(agent, state=state, success=success, stop_reason=stop_reason)
