"""Checklist-driven Manager–Jev execution loop with Jev multi-step polling."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from ..cognition.checklist import (
    append_observed_texts,
    checklist_items_payload,
    tick_due_items,
)
from ..core.intent import _SYS2_CAPABILITY_RE
from ..core.models import NormalizedScreen, RunResult, compute_page_signature
from .checklist_helpers import (
    MAX_FINAL_REVIEW_CALLS,
    SpeculativeBox,
    checklist_gate_reason,
    desktop_direct_open_app_action,
    drift_recovery_open_app_action,
    free_router_reason,
    note_item_escalation,
    try_build_simple_checklist_for_agent,
)
from .checklist_step import (
    escalate_checklist_item_turn,
    manager_turn_checklist,
    run_checklist_executor_turn,
    run_llm_rescue_for_gated_item,
)
from .events import (
    ChecklistCreatedEvent,
    ChecklistItemEscalatedEvent,
    ChecklistItemTickedEvent,
    ErrorEvent,
    ExecutorActionEvent,
    ExecutorInputEvent,
    ExecutorResultEvent,
    SpeculativeBarrierEvent,
    StepBudgetExhaustedEvent,
)
from .executor_backends import BackendDecision
from .loop_common import (
    accumulate_sleep,
    emit_event,
    emit_step_latency,
    execute_backend_decision,
    finalize_result,
    init_checklist_metrics,
    init_speculative_metrics,
    observe_checklist_screen,
    sleep_after_execution,
)
from .run_state import RunState
from .speculative import SpeculativeInitSession, extract_provisional_nav_clauses
from .speculative_runner import (
    join_speculative_init,
    launch_speculative_init,
    run_speculative_jev_step,
)

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent

_manager_turn_checklist = manager_turn_checklist
_run_checklist_executor_turn = run_checklist_executor_turn


def _finish_spec_join(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    spec_box: SpeculativeBox | None,
    sess: SpeculativeInitSession,
    screen: NormalizedScreen,
    shot_path: str | None,
    step_num: int,
    obs_ms: float,
) -> tuple[NormalizedScreen, str | None, tuple[bool, bool, str] | None]:
    jres = join_speculative_init(
        agent, state=state, session=sess, screen=screen,
        shot_path=shot_path, step_num=step_num, obs_ms=obs_ms,
    )
    if spec_box is not None:
        spec_box.session = None
    cur_screen = jres.screen if jres.screen is not None else screen
    cur_shot = jres.shot_path if jres.shot_path is not None else shot_path
    if jres.finished:
        return cur_screen, cur_shot, (True, jres.success, jres.stop_reason)
    if jres.acted:
        return cur_screen, cur_shot, (False, False, "")
    return cur_screen, cur_shot, None


def _run_checklist_step(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    screen: NormalizedScreen,
    shot_path: str | None,
    step_num: int,
    obs_ms: float,
    spec_box: SpeculativeBox | None = None,
) -> tuple[bool, bool, str]:
    """Run one checklist-mode step. Returns `(finished, success, stop_reason)`."""
    metrics = state.metrics

    top_ticks = tick_due_items(state, screen)
    for rec in top_ticks:
        metrics["items_ticked_by_rule"] = int(metrics.get("items_ticked_by_rule", 0)) + 1
        emit_event(
            agent,
            ChecklistItemTickedEvent(
                step=step_num, item_id=int(rec["item_id"]),
                rule_type=str(rec["rule_type"]), evidence=str(rec["evidence"]),
            ),
        )
    if top_ticks:
        state.pending_input_text = None
    append_observed_texts(state, screen)

    manager_called = False
    init_joined_this_step = False
    final_review_called = False

    if spec_box is not None and spec_box.session is not None:
        sess = spec_box.session
        if step_num > sess.anchor_step:
            sess.advance_clause_after_observation(screen)
            sess.observed_screens.append(screen)
        has_interactive_now = any((el.clickable or el.editable) for el in screen.elements)
        must_join = (
            sess.future.done()
            or len(sess.trail) >= sess.budget
            or step_num >= agent.max_steps
            or sess.current_clause() is None
            or screen.needs_visual_fallback
            or not has_interactive_now
            or state.unchanged_streak >= 2
        )
        if must_join:
            if not sess.future.done() and sess.current_clause() is None:
                init_speculative_metrics(metrics)
                metrics["speculative_barriers"] = int(metrics.get("speculative_barriers", 0)) + 1
                emit_event(agent, SpeculativeBarrierEvent(step=step_num, reason="clause_boundary"))
            manager_called = init_joined_this_step = True
            screen, shot_path, early_ret = _finish_spec_join(
                agent, state=state, spec_box=spec_box, sess=sess,
                screen=screen, shot_path=shot_path, step_num=step_num, obs_ms=obs_ms,
            )
            if early_ret is not None:
                return early_ret
        else:
            barrier = run_speculative_jev_step(
                agent, state=state, session=sess, screen=screen,
                shot_path=shot_path, step_num=step_num, obs_ms=obs_ms,
            )
            if barrier is None:
                return False, False, ""
            manager_called = init_joined_this_step = True
            screen, shot_path, early_ret = _finish_spec_join(
                agent, state=state, spec_box=spec_box, sess=sess,
                screen=screen, shot_path=shot_path, step_num=step_num, obs_ms=obs_ms,
            )
            if early_ret is not None:
                return early_ret

    if not state.steps_plan and init_joined_this_step:
        return True, False, "manager_init_failed"
    if not state.steps_plan:
        built = try_build_simple_checklist_for_agent(agent, state, screen)
        if built:
            state.steps_plan = built
            metrics["items_total"] = int(metrics.get("items_total", 0)) + len(built)
            emit_event(agent, ChecklistCreatedEvent(step=step_num, items=checklist_items_payload(built)))
        else:
            desk_open = desktop_direct_open_app_action(agent, state, screen)
            if desk_open is not None:
                dec_open = BackendDecision(
                    action=desk_open,
                    backend="rule",
                    abstain=False,
                    confidence=1.0,
                    latency_ms=0.0,
                    description=(
                        f"desktop open_app direct -> {desk_open.bundle_name}"
                        if desk_open.bundle_name
                        else f"desktop icon tap -> #{desk_open.target_index}"
                    ),
                    raw_action={
                        "action": desk_open.action.value,
                        "bundle_name": desk_open.bundle_name,
                        "target_index": desk_open.target_index,
                        "confidence": 1.0,
                        "router": "desktop_open_app",
                    },
                )
                state.last_decision_source = "router_rule"
                counts = metrics.setdefault("router_decisions", {})
                if isinstance(counts, dict):
                    counts["desktop_open_app"] = int(counts.get("desktop_open_app", 0)) + 1
                metrics["router_rule_steps"] = int(metrics.get("router_rule_steps", 0)) + 1
                emit_event(agent, ExecutorInputEvent(step=step_num, current_subgoal=state.goal, backend="rule"))
                emit_event(agent, ExecutorActionEvent(step=step_num, action_json=desk_open.to_dict(), thought="", description=dec_open.description, backend="rule"))
                tr = execute_backend_decision(agent, state=state, screen=screen, decision=dec_open, step_num=step_num, obs_ms=obs_ms, shot_path=shot_path)
                emit_event(agent, ExecutorResultEvent(step=step_num, action=desk_open.to_dict(), outcome=bool(tr.executed and not tr.error), error=str(tr.error or ""), summary=desk_open.bundle_name or f"idx={desk_open.target_index}", backend="rule"))
                accumulate_sleep(metrics, sleep_after_execution(agent, screen, desk_open))
                return False, False, ""
            can_speculate = bool(
                spec_box is not None
                and getattr(agent, "speculative_mode", False)
                and agent.llm is not None
                and agent.jev is not None
                and agent.brain == "hybrid"
                and step_num < agent.max_steps
                and screen.foreground_bundle not in agent.LAUNCHER_BUNDLES
                and not screen.needs_visual_fallback
                and any((el.clickable or el.editable) for el in screen.elements)
            )
            spec_clauses = (
                extract_provisional_nav_clauses(
                    state.goal, driver=agent.driver, screen=screen,
                    installed_apps=state.installed_apps, launcher_bundles=agent.LAUNCHER_BUNDLES,
                )
                if can_speculate
                else []
            )
            if spec_clauses and spec_box is not None:
                sess = launch_speculative_init(
                    agent, state=state, screen=screen, shot_path=shot_path,
                    step_num=step_num, provisional_clauses=spec_clauses,
                )
                spec_box.session = sess
                barrier = run_speculative_jev_step(
                    agent, state=state, session=sess, screen=screen,
                    shot_path=shot_path, step_num=step_num, obs_ms=obs_ms,
                )
                if barrier is None:
                    return False, False, ""
                manager_called = init_joined_this_step = True
                screen, shot_path, early_ret = _finish_spec_join(
                    agent, state=state, spec_box=spec_box, sess=sess,
                    screen=screen, shot_path=shot_path, step_num=step_num, obs_ms=obs_ms,
                )
                if early_ret is not None:
                    return early_ret
            else:
                manager_called = True
                res = _manager_turn_checklist(
                    agent, state=state, screen=screen, shot_path=shot_path,
                    step_num=step_num, obs_ms=obs_ms, reason="init", item=None,
                )
                if res.finished:
                    return True, res.success, res.stop_reason
                if res.acted:
                    return False, False, ""
                if not state.steps_plan:
                    return True, False, "manager_init_failed"

    exec_done_skipped_here = False
    while True:
        unfinished = [it for it in state.steps_plan if it.status not in {"done", "skipped"}]
        if not unfinished:
            all_closed_rules = any(it.status == "done" for it in state.steps_plan) and all(
                isinstance(it.tick_rule, dict) and bool(it.tick_rule.get("type"))
                for it in state.steps_plan
                if it.status == "done"
            )
            pure_zero_llm = (
                state.final_review_calls == 0
                and int(metrics.get("llm_manager_calls", 0)) == 0
                and all_closed_rules
            )
            pure_speculative_done = (
                bool(getattr(agent, "speculative_mode", False))
                and int(metrics.get("speculative_hits", 0)) > 0
                and state.final_review_calls == 0
                and all_closed_rules
                and not _SYS2_CAPABILITY_RE.search(state.goal or "")
            )
            if pure_zero_llm or pure_speculative_done:
                return True, True, "goal_completed"
            if (
                final_review_called
                or (manager_called and not init_joined_this_step)
                or state.final_review_calls >= MAX_FINAL_REVIEW_CALLS
            ):
                return True, False, "final_review_exhausted"
            state.final_review_calls += 1
            manager_called = True
            final_review_called = True
            init_joined_this_step = False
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
            act_ticks = tick_due_items(state, screen)
            for rec in act_ticks:
                metrics["items_ticked_by_rule"] = int(metrics.get("items_ticked_by_rule", 0)) + 1
                emit_event(
                    agent,
                    ChecklistItemTickedEvent(
                        step=step_num,
                        item_id=int(rec["item_id"]),
                        rule_type=str(rec["rule_type"]),
                        evidence=str(rec["evidence"]),
                    ),
                )
            if act_ticks:
                state.pending_input_text = None
            if current.status == "done":
                continue
        state.current_subgoal = current.intent

        is_llm_only = getattr(agent, "brain", "") == "llm" or getattr(agent, "jev", None) is None
        gate_reason = checklist_gate_reason(agent, state, screen, current)
        if gate_reason is None and not is_llm_only and getattr(agent, "router_enabled", False):
            gate_reason = free_router_reason(state, current)
        if gate_reason == "unexpected_foreground" and drift_recovery_open_app_action(
            current, agent, state, screen
        ) is not None:
            # Let L0 zero-LLM drift recovery execute OPEN_APP immediately instead of waking Manager.
            gate_reason = None
        if gate_reason:
            if manager_called:
                return False, False, ""
            manager_called = True
            e_cnt, _t_cnt, owned = note_item_escalation(
                state, current, gate_reason, allow_jev_lock=not is_llm_only
            )
            emit_event(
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
            status, ret = escalate_checklist_item_turn(
                agent,
                state=state,
                screen=screen,
                shot_path=shot_path,
                step_num=step_num,
                obs_ms=obs_ms,
                reason=gate_reason,
                item=current,
                turn_fn=_manager_turn_checklist,
            )
            if status == "continue":
                continue
            return ret

        if exec_done_skipped_here and not is_llm_only and agent.llm is not None:
            # Avoid serial Jev BLOCKED probes on the exact same screen after L2a just confirmed DONE.
            rescued_after_done = run_llm_rescue_for_gated_item(
                agent,
                state=state,
                screen=screen,
                shot_path=shot_path,
                step_num=step_num,
                obs_ms=obs_ms,
                item=current,
                reason="after_executor_done",
            )
            if current.status == "done":
                continue
            if rescued_after_done:
                return False, False, ""
            status_after, ret_after = escalate_checklist_item_turn(
                agent,
                state=state,
                screen=screen,
                shot_path=shot_path,
                step_num=step_num,
                obs_ms=obs_ms,
                reason="after_executor_done",
                item=current,
                turn_fn=_manager_turn_checklist,
            )
            if status_after == "continue":
                exec_done_skipped_here = False
                continue
            return ret_after

        exec_done_before = int(metrics.get("items_ticked_by_executor_done", 0))
        _status, ret = _run_checklist_executor_turn(
            agent,
            state=state,
            screen=screen,
            shot_path=shot_path,
            step_num=step_num,
            obs_ms=obs_ms,
            current=current,
            manager_called=manager_called,
        )
        if _status == "continue":
            if int(metrics.get("items_ticked_by_executor_done", 0)) > exec_done_before:
                exec_done_skipped_here = True
            continue
        return ret


def run_checklist_loop(agent: HarmonyMobileJevAgent, *, state: RunState) -> RunResult:
    """Checklist-driven Manager–Jev loop with Jev multi-step execution between Manager calls."""
    success = False
    stop_reason = "max_steps_reached"
    metrics = state.metrics if state.metrics else init_checklist_metrics()
    state.metrics = metrics
    t_loop0 = time.perf_counter()
    spec_box = SpeculativeBox()
    try:
        for step_num in range(1, agent.max_steps + 1):
            if agent.stop_event is not None and agent.stop_event.is_set():
                stop_reason = "stopped_by_user"
                break
            try:
                screen, shot_path, obs_ms, dump_ms, normalize_ms = observe_checklist_screen(
                    agent, state=state, step_num=step_num
                )
            except Exception as exc:
                emit_event(agent, ErrorEvent(step=step_num, scope="observe", error=str(exc)[:200]))
                stop_reason = "observe_error"
                break

            esc_before = dict(metrics.get("escalations") or {})
            sleep_before = float(metrics.get("sleep_ms", 0.0))
            finished, ok, reason = _run_checklist_step(
                agent,
                state=state,
                screen=screen,
                shot_path=shot_path,
                step_num=step_num,
                obs_ms=obs_ms,
                spec_box=spec_box,
            )
            emit_step_latency(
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
            emit_event(agent, StepBudgetExhaustedEvent(step=agent.max_steps, max_steps=agent.max_steps))
    finally:
        if spec_box.session is not None:
            spec_box.session.close()
            state.speculative_active = False
    metrics["wall_ms"] = (time.perf_counter() - t_loop0) * 1000.0
    metrics["execute_ms"] = sum(float(s.execute_ms or 0.0) for s in state.steps)
    return finalize_result(agent, state=state, success=success, stop_reason=stop_reason)


__all__ = [
    "_manager_turn_checklist",
    "_run_checklist_executor_turn",
    "_run_checklist_step",
    "run_checklist_loop",
]
