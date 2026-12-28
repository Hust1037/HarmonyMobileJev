"""Checklist-mode Manager turn and executor turn execution helpers."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import TYPE_CHECKING, Any

_logger = logging.getLogger(__name__)

from ..cognition.checklist import (
    _QUOTED_ENTITY_RE,
    _norm,
    apply_manager_checklist_update,
    evaluate_mismatch,
    format_checklist_for_prompt,
)
from ..cognition.criteria import is_top_search_candidate
from ..cognition.planner import PlanStep, StepKind
from ..core.intent import resolve_target_app_bundle
from ..core.models import ActionType, NormalizedScreen, compute_page_signature
from ..core.screen_format import apply_borrowed_jev_label, infer_borrowed_text_map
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
    drift_recovery_open_app_action,
    emit_checklist_update_events,
    ensure_copy_prep_checklist_item,
    execute_manager_direct_action,
    free_router_reason,
    has_unfinished_copy_item,
    is_gesture_or_copy_item,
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

_MULTI_STEP_INTENT_RE = re.compile(
    r"(?:并点击|并输入|并选择|并切换|然后|随后|后点击|接着|再点击|再输入)"
)
_INPUT_ENTRY_CUES = (
    "输入", "搜索", "查找", "起点", "终点", "出发", "到达", "目的", "地址", "关键词",
    "search", "input", "hint:", "query", "keyword", "destination", "origin",
)


def _match_manager_direct_tap_item(
    front: PlanStep,
    screen: NormalizedScreen,
    target_index: int | None,
    fallback_label: str = "",
) -> str | None:
    """Return matched quoted label if a Manager direct TAP fulfilled a single-target rule-less navigate item."""
    if (
        front.tick_rule is not None
        or front.kind != StepKind.NAVIGATE
        or is_gesture_or_copy_item(front)
        or target_index is None
        or _MULTI_STEP_INTENT_RE.search(front.intent or "")
    ):
        return None
    quoted = [m.group(1).strip() for m in _QUOTED_ENTITY_RE.finditer(front.intent or "") if m.group(1).strip()]
    if len(quoted) != 1:
        return None
    q_raw = quoted[0]
    q_norm = _norm(q_raw.rstrip(".…"))
    if not q_norm:
        return None
    el = screen.find_by_index(target_index)
    lbl_raw = f"{el.text} {el.description}" if el is not None else fallback_label
    lbl_norm = _norm(lbl_raw.rstrip(".…"))
    if not lbl_norm and fallback_label:
        lbl_norm = _norm(fallback_label.rstrip(".…"))
    if not lbl_norm:
        return None
    matched = (
        q_norm == lbl_norm
        or (len(q_norm) >= 3 and q_norm in lbl_norm)
        or (len(lbl_norm) >= 4 and lbl_norm in q_norm)
    )
    return q_raw if matched else None


def _is_unrelated_tap_for_input(
    item: PlanStep,
    input_text: str | None,
    action: Any,
    screen: NormalizedScreen,
) -> bool:
    """Return True when Jev taps an unrelated non-input button during an explicit INPUT step."""
    if (
        item.kind != StepKind.INPUT
        or not input_text
        or action.action != ActionType.TAP
        or action.target_index is None
    ):
        return False
    selected = screen.find_by_index(action.target_index)
    if selected is None:
        return False
    if getattr(selected, "editable", False) or is_top_search_candidate(selected, screen):
        return False
    if any(getattr(el, "editable", False) for el in screen.elements):
        return True
    raw_lbl = f"{selected.text} {selected.description} {getattr(selected, 'hint', '')}".strip().lower()
    return bool(raw_lbl) and not any(cue in raw_lbl for cue in _INPUT_ENTRY_CUES)


_ICON_INTENT_EXEMPT_RE = re.compile(
    r"(?:图标|返回|关闭|更多|菜单|箭头|互换|搜索(?:图标|按钮|框)|\b(?:icon|back|close|dismiss|more|menu|arrow|swap|search\s+(?:icon|button|bar))\b)",
    re.IGNORECASE,
)


def _is_unnamed_target_for_literal(
    item: PlanStep,
    action: Any,
    screen: NormalizedScreen,
) -> bool:
    """Block Jev tapping a label-less `(icon)`/`(unnamed)`/synthetic node when intent names a quoted text target."""
    if (
        item.kind == StepKind.INPUT
        or action.action != ActionType.TAP
        or action.target_index is None
    ):
        return False
    intent = item.intent or ""
    if _ICON_INTENT_EXEMPT_RE.search(intent):
        return False
    quoted = [m.group(1).strip() for m in _QUOTED_ENTITY_RE.finditer(intent) if m.group(1).strip()]
    if not quoted:
        return False
    selected = screen.find_by_index(action.target_index)
    if selected is None or getattr(selected, "editable", False):
        return False
    borrowed_map = infer_borrowed_text_map(screen)
    label = apply_borrowed_jev_label(
        selected.to_jev_label(max_text_len=24), selected, borrowed_map
    )
    return label in {"(icon)", "(unnamed)"} or label.endswith(":(icon)")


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
    is_final_review = reason == "final_review"
    llm_only = getattr(agent, "brain", "") == "llm" or getattr(agent, "jev", None) is None
    escalation_note = checklist_escalation_note(reason, item, state, llm_only=llm_only)
    checklist_text = format_checklist_for_prompt(state.steps_plan)
    if item is not None:
        state.current_subgoal = item.intent
    t_mgr = time.perf_counter()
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
            final_review_mode=is_final_review,
        )
    except Exception as exc:
        fail_ms = (time.perf_counter() - t_mgr) * 1000.0
        metrics["llm_ms"] = float(metrics.get("llm_ms", 0.0)) + fail_ms
        metrics["manager_error_ms"] = float(metrics.get("manager_error_ms", 0.0)) + fail_ms
        if is_final_review:
            metrics["final_review_count"] = int(metrics.get("final_review_count", 0)) + 1
            metrics["final_review_ms"] = float(metrics.get("final_review_ms", 0.0)) + fail_ms
        emit_event(agent, ErrorEvent(step=step_num, scope="manager", error=str(exc)[:200]))
        return ChecklistManagerResult(finished=True, success=False, stop_reason="manager_error")

    metrics["llm_ms"] = float(metrics.get("llm_ms", 0.0)) + float(decide_ms or 0.0)
    if is_final_review:
        fr_tok = int(getattr(dec, "input_tokens", 0) or 0) + int(getattr(dec, "output_tokens", 0) or 0)
        metrics["final_review_count"] = int(metrics.get("final_review_count", 0)) + 1
        metrics["final_review_ms"] = float(metrics.get("final_review_ms", 0.0)) + float(decide_ms or 0.0)
        metrics["final_review_tokens"] = int(metrics.get("final_review_tokens", 0)) + fr_tok
    accomplished = bool(getattr(dec, "request_accomplished", False)) or str(
        getattr(dec, "action", "") or ""
    ).strip().upper() == "DONE"
    action = direct_action_from_decision(dec)
    if (
        is_final_review
        and action is not None
        and action.action == ActionType.OPEN_APP
        and state.installed_apps
        and (not action.bundle_name or action.bundle_name not in state.installed_apps)
    ):
        resolved_b = (
            resolve_target_app_bundle(
                agent.driver,
                action.bundle_name or "",
                state.installed_apps,
                allow_device_scan=False,
            )
            if action.bundle_name
            else None
        )
        if resolved_b:
            action.bundle_name = resolved_b
        else:
            metrics["llm_manager_calls"] = int(metrics.get("llm_manager_calls", 0)) + 1
            t_fb = time.perf_counter()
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
                    final_review_mode=False,
                )
            except Exception as exc:
                fail_ms = (time.perf_counter() - t_fb) * 1000.0
                metrics["llm_ms"] = float(metrics.get("llm_ms", 0.0)) + fail_ms
                metrics["manager_error_ms"] = float(metrics.get("manager_error_ms", 0.0)) + fail_ms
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
        if (
            action.action == ActionType.OPEN_APP
            and action.bundle_name
            and not action.ability_name
            and screen.foreground_bundle
            and screen.foreground_bundle.strip().lower() == str(action.bundle_name).strip().lower()
        ):
            return ChecklistManagerResult(acted=False, updated=True)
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
        elif (
            action.action == ActionType.TAP
            and direct_trace.executed
            and not direct_trace.error
        ):
            front = next((it for it in state.steps_plan if it.status not in {"done", "skipped"}), None)
            if front is not None:
                matched_q = _match_manager_direct_tap_item(
                    front, screen, action.target_index, direct_trace.target_label
                )
                if matched_q:
                    front.status = "done"
                    front.ticked_at_step = step_num
                    front.tick_evidence = f"manager_direct_tap:{matched_q[:24]}"
                    state.pending_input_text = None
                    metrics["items_ticked_by_manager_tap"] = int(
                        metrics.get("items_ticked_by_manager_tap", 0)
                    ) + 1
                    emit_event(
                        agent,
                        ChecklistItemTickedEvent(
                            step=step_num,
                            item_id=front.id,
                            rule_type="manager_direct_tap",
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


def _try_advance_on_executor_done(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    item: PlanStep,
    step_num: int,
) -> bool:
    """Advance an intermediate non-copy checklist item when L2a confirms it is already satisfied."""
    if is_gesture_or_copy_item(item):
        return False
    unfinished = [it for it in state.steps_plan if it.status not in {"done", "skipped"}]
    if len(unfinished) < 2 or unfinished[0].id != item.id:
        return False
    item.status = "done"
    item.ticked_at_step = step_num
    item.tick_evidence = "executor_verified_done"
    state.pending_input_text = None
    metrics = state.metrics
    metrics["items_ticked_by_executor_done"] = int(metrics.get("items_ticked_by_executor_done", 0)) + 1
    emit_event(
        agent,
        ChecklistItemTickedEvent(
            step=step_num,
            item_id=item.id,
            rule_type="executor_done",
            evidence=item.tick_evidence,
        ),
    )
    return True


def _prev_tap_hint_for_item(state: RunState, screen: NormalizedScreen, item: PlanStep, step_num: int) -> str:
    ledger = getattr(state, "transition_ledger", None)
    if ledger is None or not ledger.entries:
        return ""
    last = ledger.entries[-1]
    if (
        last.action != "TAP"
        or not last.executed
        or last.error
        or last.pre_bundle != screen.foreground_bundle
        or step_num - last.step > 2
        or not last.pre_label
    ):
        return ""
    intent = (item.intent or "").lower()
    lbl_low = last.pre_label.lower()
    if last.effect == "toggled" or lbl_low[:4] in intent or any(tok and tok in intent for tok in lbl_low.split()):
        return (
            f" | prev_step_tapped={last.pre_label!r}({last.effect}); "
            "verify if already active on screen and return DONE instead of toggling it again"
        )
    return ""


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
    prev_hint = _prev_tap_hint_for_item(state, screen, item, step_num)
    decision = LlmBackend().decide(
        agent=agent,
        state=state,
        screen=screen,
        subgoal=subgoal,
        input_text=input_text,
        step_num=step_num,
        shot_path=shot_path,
        fallback_reason=f"checklist_deadlock_rescue:{reason}{prev_hint}",
    )
    metrics = state.metrics
    metrics["llm_ms"] = float(metrics.get("llm_ms", 0.0)) + float(decision.latency_ms or 0.0)
    state.total_llm_tokens += int(decision.llm_input_tokens) + int(decision.llm_output_tokens)
    if decision.abstain or decision.action is None:
        if decision.abstain_reason == "executor_done_refused" and _try_advance_on_executor_done(
            agent, state=state, item=item, step_num=step_num
        ):
            metrics["executor_done_ms"] = (
                float(metrics.get("executor_done_ms", 0.0)) + float(decision.latency_ms or 0.0)
            )
            metrics["executor_done_tokens"] = (
                int(metrics.get("executor_done_tokens", 0))
                + int(decision.llm_input_tokens)
                + int(decision.llm_output_tokens)
            )
            return False
        fail_reason = str(decision.error or decision.abstain_reason or "executor_abstain")
        metrics["executor_fallback_failures"] = int(metrics.get("executor_fallback_failures", 0)) + 1
        metrics["executor_fallback_failed_ms"] = (
            float(metrics.get("executor_fallback_failed_ms", 0.0)) + float(decision.latency_ms or 0.0)
        )
        _logger.warning(
            "L2a executor fallback failed step=%d reason=%s err=%s lat=%.0fms tok=%d+%d",
            step_num,
            reason,
            fail_reason[:120],
            float(decision.latency_ms or 0.0),
            int(decision.llm_input_tokens),
            int(decision.llm_output_tokens),
        )
        emit_event(
            agent,
            ExecutorResultEvent(
                step=step_num,
                action={},
                outcome=False,
                error=fail_reason[:160],
                summary=f"L2a fallback failed ({decision.latency_ms:.0f}ms)",
                backend="llm_fallback",
            ),
        )
        if agent.trace_dir is not None:
            try:
                agent.trace_dir.mkdir(parents=True, exist_ok=True)
                rec = {
                    "step": step_num,
                    "kind": "l2a_fallback_failed",
                    "reason": reason,
                    "error": fail_reason[:200],
                    "latency_ms": round(float(decision.latency_ms or 0.0), 1),
                    "llm_input_tokens": int(decision.llm_input_tokens),
                    "llm_output_tokens": int(decision.llm_output_tokens),
                }
                with (agent.trace_dir / "fallback_probes.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except Exception:
                pass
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
    drift_recover = drift_recovery_open_app_action(current, agent, state, screen)
    passive_wait = (
        passive_audit_wait_action(current, agent, state, screen)
        if drift_recover is None
        else None
    )
    open_app_direct = (
        direct_open_app_action(current, agent, state, screen)
        if drift_recover is None and passive_wait is None
        else None
    )
    literal_direct = (
        router_direct_action(state=state, screen=screen, item=current, input_text=input_text)
        if drift_recover is None
        and passive_wait is None
        and open_app_direct is None
        and getattr(agent, "router_literal_direct", False)
        else None
    )
    direct_action = drift_recover or passive_wait or open_app_direct or literal_direct
    emit_event(
        agent,
        ExecutorInputEvent(
            step=step_num,
            current_subgoal=current.intent,
            backend="rule" if direct_action is not None else state.active_backend,
        ),
    )
    state.last_decision_source = ""
    if drift_recover is not None:
        decision = BackendDecision(
            action=drift_recover,
            backend="rule",
            abstain=False,
            confidence=1.0,
            latency_ms=0.0,
            description=f"drift recover -> {drift_recover.bundle_name}",
            raw_action={
                "action": ActionType.OPEN_APP.value,
                "bundle_name": drift_recover.bundle_name,
                "confidence": 1.0,
                "router": "drift_recover",
            },
        )
        state.last_decision_source = "router_rule"
        counts = metrics.setdefault("router_decisions", {})
        if isinstance(counts, dict):
            counts["drift_recover"] = int(counts.get("drift_recover", 0)) + 1
        metrics["router_rule_steps"] = int(metrics.get("router_rule_steps", 0)) + 1
    elif passive_wait is not None:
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
        if _is_unrelated_tap_for_input(current, input_text, action, screen):
            chosen_el = screen.find_by_index(action.target_index) if action.target_index is not None else None
            chosen_label = chosen_el.to_jev_label(max_text_len=18) if chosen_el is not None else ""
            emit_event(
                agent,
                MismatchBlockedEvent(
                    step=step_num,
                    item_id=current.id,
                    chosen_index=action.target_index,
                    chosen_label=chosen_label,
                    matched_candidates=0,
                ),
            )
            escalation_reason = "input_target_mismatch"
    if escalation_reason is None and action is not None and decision.backend == "jev":
        if _is_unnamed_target_for_literal(current, action, screen):
            chosen_el = screen.find_by_index(action.target_index) if action.target_index is not None else None
            chosen_label = chosen_el.to_jev_label(max_text_len=18) if chosen_el is not None else ""
            emit_event(
                agent,
                MismatchBlockedEvent(
                    step=step_num,
                    item_id=current.id,
                    chosen_index=action.target_index,
                    chosen_label=chosen_label,
                    matched_candidates=0,
                ),
            )
            escalation_reason = "unnamed_target_for_literal"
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

    _direct_manager_reasons = frozenset({
        "item_budget_exhausted",
        "no_progress",
        "oscillation_2",
        "executor_done_refused",
    })
    if escalation_reason is not None:
        if escalation_reason == "executor_done_refused" and _try_advance_on_executor_done(
            agent, state=state, item=current, step_num=step_num
        ):
            return "continue", (False, False, "")
        current.attempts += 1
        can_try_executor_fallback = (
            escalation_reason not in _direct_manager_reasons
            and getattr(agent, "brain", "") != "llm"
            and agent.llm is not None
        )
        if can_try_executor_fallback:
            # Fast single-step L2a Executor fallback (~4s, no checklist rewrite or permanent Jev lock).
            metrics["executor_fallbacks"] = int(metrics.get("executor_fallbacks", 0)) + 1
            rescued = run_llm_rescue_for_gated_item(
                agent,
                state=state,
                screen=screen,
                shot_path=shot_path,
                step_num=step_num,
                obs_ms=obs_ms,
                item=current,
                reason=escalation_reason,
            )
            if current.status == "done":
                return "continue", (False, False, "")
            if rescued:
                esc_map = metrics.setdefault("escalations", {})
                if isinstance(esc_map, dict):
                    esc_map[escalation_reason] = int(esc_map.get(escalation_reason, 0)) + 1
                emit_event(
                    agent,
                    ChecklistItemEscalatedEvent(
                        step=step_num,
                        item_id=current.id,
                        reason=escalation_reason,
                        attempts=current.attempts,
                        escalations=int(state.item_escalations.get(current.id, 0)),
                        owned=False,
                    ),
                )
                return "done", (False, False, "")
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
