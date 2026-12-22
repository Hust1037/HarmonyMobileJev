"""Checklist-mode Manager turn and executor turn execution helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..cognition.checklist import (
    apply_manager_checklist_update,
    evaluate_mismatch,
    format_checklist_for_prompt,
)
from ..cognition.planner import PlanStep, StepKind
from ..core.models import ActionType, NormalizedScreen, compute_page_signature
from ..execution.guard import match_dangerous_action
from .checklist_helpers import (
    CHECKLIST_MATCH_COUNT_RE,
    ChecklistManagerResult,
    apply_blocked_copy_skip_state,
    build_return_to_source_app_action,
    checklist_escalation_note,
    check_premature_copy_skip,
    checklist_gate_reason,
    checklist_input_text,
    direct_action_from_decision,
    direct_open_app_action,
    emit_checklist_update_events,
    ensure_copy_prep_checklist_item,
    execute_manager_direct_action,
    free_router_reason,
    has_unfinished_copy_item,
    is_passive_audit_wait_item,
    note_item_escalation,
    passive_audit_wait_action,
    pick_mismatch_fallback,
    router_direct_action,
)
from .events import (
    ChecklistItemEscalatedEvent,
    ChecklistItemTickedEvent,
    DangerBlockedEvent,
    ErrorEvent,
    ExecutorActionEvent,
    ExecutorInputEvent,
    ExecutorResultEvent,
    MismatchBlockedEvent,
    MismatchFallbackEvent,
)
from .executor_backends import BackendDecision, LlmBackend, describe_action_for_ledger
from .loop_common import (
    accumulate_sleep,
    emit_event,
    emit_jev_telemetry,
    execute_backend_decision,
    sleep_after_execution,
)
from .manager_backend import maybe_trip_circuit_breaker, run_executor_backend, run_manager_turn
from .run_state import RunState

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent


def manager_turn_checklist(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    screen: NormalizedScreen,
    shot_path: str | None,
    step_num: int,
    obs_ms: float,
    reason: str,
    item: PlanStep | None,
) -> ChecklistManagerResult:
    metrics = state.metrics
    metrics["llm_manager_calls"] = int(metrics.get("llm_manager_calls", 0)) + 1
    state.jev_ranking_cache.clear()
    llm_only = getattr(agent, "brain", "") == "llm" or getattr(agent, "jev", None) is None
    escalation_note = checklist_escalation_note(reason, item, state, llm_only=llm_only)
    checklist_text = format_checklist_for_prompt(state.steps_plan)
    if item is not None:
        state.current_subgoal = item.intent
    try:
        dec, decide_ms, server_ms, shot_path = run_manager_turn(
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
        emit_event(agent, ErrorEvent(step=step_num, scope="manager", error=str(exc)[:200]))
        return ChecklistManagerResult(finished=True, success=False, stop_reason="manager_error")

    metrics["llm_ms"] = float(metrics.get("llm_ms", 0.0)) + float(decide_ms or 0.0)
    accomplished = bool(getattr(dec, "request_accomplished", False)) or str(
        getattr(dec, "action", "") or ""
    ).strip().upper() == "DONE"
    action = direct_action_from_decision(dec)
    blocked_skip, block_reason, src_app, src_bundle = check_premature_copy_skip(
        agent, state=state, screen=screen, action=action, accomplished=accomplished
    )
    if blocked_skip:
        accomplished = False
        action = None
        apply_blocked_copy_skip_state(state, src_app=src_app, block_reason=block_reason)

    if accomplished:
        return ChecklistManagerResult(finished=True, success=True, stop_reason="goal_completed")

    prev_front = next((it for it in state.steps_plan if it.status not in {"done", "skipped"}), None)
    prev_front_id = prev_front.id if prev_front is not None else None
    info = apply_manager_checklist_update(state, dec, screen=screen)
    if src_app and not has_unfinished_copy_item(state):
        ensure_copy_prep_checklist_item(state, src_app)
        info["changed"] = True
    new_front = next((it for it in state.steps_plan if it.status not in {"done", "skipped"}), None)
    if new_front is not None and prev_front_id is not None and new_front.id != prev_front_id and not getattr(dec, "input_text", None):
        state.pending_input_text = None
    emit_checklist_update_events(agent, state=state, info=info, step_num=step_num)

    if blocked_skip:
        if src_bundle and screen.foreground_bundle != src_bundle:
            src_action = build_return_to_source_app_action(src_app, src_bundle)
            execute_manager_direct_action(
                agent,
                state=state,
                screen=screen,
                action=src_action,
                step_num=step_num,
                obs_ms=obs_ms,
                decide_ms=decide_ms,
                server_ms=server_ms,
                llm_in_tok=int(getattr(dec, "input_tokens", 0) or 0),
                llm_out_tok=int(getattr(dec, "output_tokens", 0) or 0),
                shot_path=shot_path,
            )
            accumulate_sleep(metrics, sleep_after_execution(agent, screen, src_action))
            return ChecklistManagerResult(acted=True, updated=True)
        prep_item = ensure_copy_prep_checklist_item(state, src_app)
        state.current_subgoal = prep_item.intent
        if run_llm_rescue_for_gated_item(
            agent,
            state=state,
            screen=screen,
            shot_path=shot_path,
            step_num=step_num,
            obs_ms=obs_ms,
            item=prep_item,
            reason=block_reason,
        ):
            return ChecklistManagerResult(acted=True, updated=True)
        return ChecklistManagerResult(acted=False, updated=True)

    if action is not None:
        direct_trace = execute_manager_direct_action(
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
        accumulate_sleep(metrics, sleep_after_execution(agent, screen, action))
        if (
            action.action == ActionType.WAIT
            and direct_trace.executed
            and not direct_trace.error
        ):
            front = next((it for it in state.steps_plan if it.status not in {"done", "skipped"}), None)
            if front is not None and is_passive_audit_wait_item(front, agent, state, screen):
                front.status = "done"
                front.ticked_at_step = step_num
                front.tick_evidence = "manager_passive_wait"
                metrics["items_ticked_by_rule"] = int(metrics.get("items_ticked_by_rule", 0)) + 1
                emit_event(
                    agent,
                    ChecklistItemTickedEvent(
                        step=step_num,
                        item_id=front.id,
                        rule_type="passive_wait",
                        evidence=front.tick_evidence,
                    ),
                )
        return ChecklistManagerResult(acted=True, updated=bool(info.get("changed")))
    return ChecklistManagerResult(updated=bool(info.get("changed")))


def _commit_executor_decision(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    screen: NormalizedScreen,
    shot_path: str | None,
    step_num: int,
    obs_ms: float,
    current: PlanStep,
    decision: BackendDecision,
    count_attempt: bool = True,
) -> Any:
    metrics = state.metrics
    action = decision.action
    assert action is not None
    emit_event(
        agent,
        ExecutorActionEvent(
            step=step_num,
            action_json=action.to_dict(),
            thought=decision.thought,
            description=decision.description or describe_action_for_ledger(action, screen),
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
            action=action.to_dict(),
            outcome=bool(trace.executed and not trace.error),
            error=str(trace.error or decision.error or decision.abstain_reason or ""),
            summary=trace.target_label or decision.description,
            backend=decision.backend,
        ),
    )
    if decision.backend == "jev":
        metrics["jev_steps"] = int(metrics.get("jev_steps", 0)) + 1
        if count_attempt:
            current.attempts += 1
    elif decision.backend == "rule":
        if count_attempt:
            current.attempts += 1
    else:
        metrics["llm_executor_steps"] = int(metrics.get("llm_executor_steps", 0)) + 1
        if count_attempt:
            current.attempts += 1
    maybe_trip_circuit_breaker(agent, state=state, step_num=step_num, decision=decision)
    accumulate_sleep(metrics, sleep_after_execution(agent, screen, action))
    return trace


def run_llm_rescue_for_gated_item(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    screen: NormalizedScreen,
    shot_path: str | None,
    step_num: int,
    obs_ms: float,
    item: PlanStep,
    reason: str,
) -> bool:
    """Execute one single-action LLM step when Manager updated plan without acting on a gated item."""
    if agent.llm is None:
        return False
    subgoal = state.current_subgoal or item.intent
    input_text = checklist_input_text(item, state)
    emit_event(agent, ExecutorInputEvent(step=step_num, current_subgoal=subgoal, backend="llm"))
    decision = LlmBackend().decide(
        agent=agent,
        state=state,
        screen=screen,
        subgoal=subgoal,
        input_text=input_text,
        step_num=step_num,
        shot_path=shot_path,
        fallback_reason=f"checklist_deadlock_rescue:{reason}",
    )
    metrics = state.metrics
    metrics["llm_ms"] = float(metrics.get("llm_ms", 0.0)) + float(decision.latency_ms or 0.0)
    state.total_llm_tokens += int(decision.llm_input_tokens) + int(decision.llm_output_tokens)
    if decision.abstain or decision.action is None:
        return False
    state.last_decision_source = "llm"
    _commit_executor_decision(
        agent,
        state=state,
        screen=screen,
        shot_path=shot_path,
        step_num=step_num,
        obs_ms=obs_ms,
        current=item,
        decision=decision,
        count_attempt=False,
    )
    return True


def escalate_checklist_item_turn(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    screen: NormalizedScreen,
    shot_path: str | None,
    step_num: int,
    obs_ms: float,
    reason: str,
    item: PlanStep,
    turn_fn: Any = manager_turn_checklist,
) -> tuple[str, tuple[bool, bool, str]]:
    """Invoke Manager on an escalated checklist item and avoid empty spins when still gated."""
    prev_id = item.id
    prev_intent = item.intent
    res = turn_fn(
        agent,
        state=state,
        screen=screen,
        shot_path=shot_path,
        step_num=step_num,
        obs_ms=obs_ms,
        reason=reason,
        item=item,
    )
    if res.finished:
        return "done", (True, res.success, res.stop_reason)
    if res.acted:
        return "done", (False, False, "")
    nxt = [it for it in state.steps_plan if it.status not in {"done", "skipped"}]
    if not nxt:
        return "done", (False, False, "")
    head = nxt[0]
    is_llm_only = getattr(agent, "brain", "") == "llm" or getattr(agent, "jev", None) is None
    next_gate = checklist_gate_reason(agent, state, screen, head)
    if next_gate is None and not is_llm_only and getattr(agent, "router_enabled", False):
        next_gate = free_router_reason(state, head, count_metric=False)
    changed_front = head.id != prev_id or head.intent != prev_intent
    if changed_front and next_gate is None:
        state.current_subgoal = head.intent
        return "continue", (False, False, "")
    if next_gate is not None:
        run_llm_rescue_for_gated_item(
            agent,
            state=state,
            screen=screen,
            shot_path=shot_path,
            step_num=step_num,
            obs_ms=obs_ms,
            item=head,
            reason=next_gate,
        )
    return "done", (False, False, "")


_run_llm_rescue_for_gated_item = run_llm_rescue_for_gated_item


def run_checklist_executor_turn(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    screen: NormalizedScreen,
    shot_path: str | None,
    step_num: int,
    obs_ms: float,
    current: PlanStep,
    manager_called: bool,
) -> tuple[str, tuple[bool, bool, str]]:
    """Run one checklist item execution step. Returns `(status, result_tuple)`."""
    metrics = state.metrics
    input_text = checklist_input_text(current, state)
    passive_wait = passive_audit_wait_action(current, agent, state, screen)
    open_app_direct = (
        direct_open_app_action(current, agent, state, screen)
        if passive_wait is None
        else None
    )
    literal_direct = (
        router_direct_action(state=state, screen=screen, item=current, input_text=input_text)
        if passive_wait is None
        and open_app_direct is None
        and getattr(agent, "router_literal_direct", False)
        else None
    )
    direct_action = passive_wait or open_app_direct or literal_direct
    emit_event(
        agent,
        ExecutorInputEvent(
            step=step_num,
            current_subgoal=current.intent,
            backend="rule" if direct_action is not None else state.active_backend,
        ),
    )
    state.last_decision_source = ""
    if passive_wait is not None:
        decision = BackendDecision(
            action=passive_wait,
            backend="rule",
            abstain=False,
            confidence=1.0,
            latency_ms=0.0,
            description=f"passive audit wait (item #{current.id})",
            raw_action={
                "action": ActionType.WAIT.value,
                "confidence": 1.0,
                "router": "passive_wait",
            },
        )
        state.last_decision_source = "router_rule"
        counts = metrics.setdefault("router_decisions", {})
        if isinstance(counts, dict):
            counts["passive_wait"] = int(counts.get("passive_wait", 0)) + 1
        metrics["router_rule_steps"] = int(metrics.get("router_rule_steps", 0)) + 1
    elif open_app_direct is not None:
        decision = BackendDecision(
            action=open_app_direct,
            backend="rule",
            abstain=False,
            confidence=1.0,
            latency_ms=0.0,
            description=f"router open_app direct -> {open_app_direct.bundle_name}",
            raw_action={
                "action": ActionType.OPEN_APP.value,
                "bundle_name": open_app_direct.bundle_name,
                "confidence": 1.0,
                "router": "open_app_direct",
            },
        )
        state.last_decision_source = "router_rule"
        counts = metrics.setdefault("router_decisions", {})
        if isinstance(counts, dict):
            counts["open_app_direct"] = int(counts.get("open_app_direct", 0)) + 1
        metrics["router_rule_steps"] = int(metrics.get("router_rule_steps", 0)) + 1
    elif literal_direct is not None:
        decision = BackendDecision(
            action=literal_direct,
            backend="rule",
            abstain=False,
            confidence=1.0,
            latency_ms=0.0,
            description=f"router literal direct -> #{literal_direct.target_index}",
            raw_action={
                "action": ActionType.TAP.value,
                "target_index": literal_direct.target_index,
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
        decision = run_executor_backend(
            agent,
            state=state,
            screen=screen,
            subgoal=current.intent,
            input_text=input_text,
            step_num=step_num,
            shot_path=shot_path,
            allow_input_extract=current.kind in {StepKind.INPUT, StepKind.WRITE},
        )
    if decision.backend == "jev":
        emit_jev_telemetry(agent, state, screen, decision, step_num, current.intent, input_text)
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
        escalation_reason = decision.abstain_reason or ("jev_error" if decision.error else "no_action")
    if escalation_reason is None and action is not None and decision.backend == "jev":
        mismatch, matched_indices = evaluate_mismatch(current, decision, screen)
        if mismatch:
            chosen_el = screen.find_by_index(action.target_index) if action.target_index is not None else None
            chosen_label = chosen_el.to_jev_label(max_text_len=18) if chosen_el is not None else ""
            m_obj = CHECKLIST_MATCH_COUNT_RE.search(mismatch)
            matched_n = len([x for x in m_obj.group(1).split(",") if x.strip()]) if m_obj else 0
            emit_event(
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
                pick_mismatch_fallback(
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
                decision.selected_label = fb_el.to_jev_label(max_text_len=18) if fb_el is not None else ""
                decision.description = (
                    f"mismatch fallback -> #{fallback_action.target_index} "
                    f"(p={fallback_action.confidence:.2f})"
                )
                action = fallback_action
                state.last_decision_source = "jev_fallback"
                metrics["jev_fallback_picks"] = int(metrics.get("jev_fallback_picks", 0)) + 1
                emit_event(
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
                    state.jev_records[-1]["mismatch_fallback_target"] = fallback_action.target_index
            else:
                escalation_reason = "mismatch_blocked"

    if escalation_reason is None and action is not None:
        matched, keyword, target_label = match_dangerous_action(
            action, screen, getattr(agent, "danger_keywords", ())
        )
        if matched:
            policy = str(getattr(agent, "danger_policy", "block") or "block")
            emit_event(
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
        state.jev_ranking_cache.pop(
            (current.intent, screen.fingerprint, compute_page_signature(screen), input_text or ""),
            None,
        )

    if escalation_reason is not None:
        current.attempts += 1
        e_cnt, _t_cnt, owned = note_item_escalation(
            state,
            current,
            escalation_reason,
            allow_jev_lock=getattr(agent, "brain", "") != "llm" and getattr(agent, "jev", None) is not None,
        )
        emit_event(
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
            return "done", (False, False, "")
        return escalate_checklist_item_turn(
            agent,
            state=state,
            screen=screen,
            shot_path=shot_path,
            step_num=step_num,
            obs_ms=obs_ms,
            reason=escalation_reason,
            item=current,
            turn_fn=manager_turn_checklist,
        )

    assert action is not None
    commit_trace = _commit_executor_decision(
        agent,
        state=state,
        screen=screen,
        shot_path=shot_path,
        step_num=step_num,
        obs_ms=obs_ms,
        current=current,
        decision=decision,
        count_attempt=True,
    )
    if passive_wait is not None and commit_trace.executed and not commit_trace.error:
        current.status = "done"
        current.ticked_at_step = step_num
        current.tick_evidence = "passive_audit_wait"
        metrics["items_ticked_by_rule"] = int(metrics.get("items_ticked_by_rule", 0)) + 1
        emit_event(
            agent,
            ChecklistItemTickedEvent(
                step=step_num,
                item_id=current.id,
                rule_type="passive_wait",
                evidence=current.tick_evidence,
            ),
        )
    return "done", (False, False, "")
