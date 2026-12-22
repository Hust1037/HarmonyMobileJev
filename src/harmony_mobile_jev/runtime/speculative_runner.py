"""Speculative lookahead init launch, step execution, join, and rollback runner."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import TYPE_CHECKING

from ..cognition.checklist import evaluate_mismatch, format_checklist_for_prompt
from ..cognition.llm_client import LLMDecision
from ..cognition.planner import StepKind
from ..core.models import ActionType, NormalizedScreen
from .checklist_helpers import (
    checklist_escalation_note,
    direct_open_app_action,
    pick_mismatch_fallback,
    router_direct_action,
)
from .events import (
    ExecutorActionEvent,
    ExecutorInputEvent,
    ExecutorResultEvent,
    ManagerContextEvent,
    ManagerInputEvent,
    SpeculativeBarrierEvent,
    SpeculativeStartedEvent,
    SpeculativeStepEvent,
)
from .executor_backends import (
    BackendDecision,
    JevBackend,
    describe_action_for_ledger,
    stable_element_identity,
)
from .loop_common import (
    accumulate_sleep,
    emit_event,
    emit_jev_telemetry,
    execute_backend_decision,
    format_previous_screen,
    init_speculative_metrics,
    sleep_after_execution,
)
from .manager_backend import manager_protocol_supported
from .run_state import RunState
from .speculative import (
    SpeculativeInitSession,
    SpeculativeStepRecord,
    build_readonly_manager_snapshot,
    is_speculative_action_safe,
    provisional_checklist_item,
)
from .speculative_join import execute_speculative_rollback, join_speculative_init

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent


def launch_speculative_init(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    screen: NormalizedScreen,
    shot_path: str | None,
    step_num: int,
    provisional_clauses: list[str],
) -> SpeculativeInitSession:
    metrics = state.metrics
    init_speculative_metrics(metrics)
    budget = max(1, int(getattr(agent, "speculative_max_steps", 3) or 3))

    snap = build_readonly_manager_snapshot(state)
    for msg in snap.pending_messages:
        state.memory.update([f"[user] {msg[:100]}"])
        snap.memory.update([f"[user] {msg[:100]}"])

    need_vis = bool(
        agent.allow_ondemand_screenshots
        and (screen.needs_visual_fallback or state.unchanged_streak >= 2)
    )
    if need_vis and not shot_path:
        shot_path = agent._capture_ondemand_screenshot(step_num)

    backend_note = (
        "Jev single-action executor: emit `plan` whose first line is ONE atomic "
        "instruction locatable on the current screen (literal/spatial cues)."
    )
    escalation_note = checklist_escalation_note("init", None, state)
    checklist_text = format_checklist_for_prompt(state.steps_plan)
    prev_screen_state = format_previous_screen(snap.previous_screen)
    mgr_proto = manager_protocol_supported(agent)
    device_date_str = date.today().isoformat()
    anchor_observed = list(state.observed_texts)

    emit_event(agent, ManagerInputEvent(step=step_num))
    emit_event(agent, ManagerContextEvent(step=step_num))

    def _worker() -> tuple[LLMDecision, float, float | None, str | None]:
        t0 = time.perf_counter()
        _act, dec = agent._decide_with_llm(
            mode="goal",
            goal=state.goal,
            screen=screen,
            steps=snap.steps,
            installed_apps=snap.installed_apps or None,
            shot_path=shot_path,
            hybrid_hint="",
            working_memory=snap.memory,
            plan_steps=None,
            force_vision=need_vis,
            role="manager",
            expected_app_bundles=snap.expected_app_bundles,
            session_summary=state.session_summary,
            manager_protocol=mgr_proto,
            plan_text=snap.plan,
            progress_summary=snap.progress_summary,
            current_subgoal=snap.current_subgoal,
            device_date=device_date_str,
            previous_screen_state=prev_screen_state,
            error_history=snap.error_history,
            pending_user_messages=snap.pending_messages,
            backend_note=backend_note,
            checklist_mode=True,
            checklist_text=checklist_text,
            escalation_note=escalation_note,
            mutate_memory=False,
        )
        decide_ms = float(getattr(dec, "latency_ms", 0.0) or (time.perf_counter() - t0) * 1000.0)
        server_ms = getattr(dec, "server_latency_ms", None)
        if not isinstance(dec, LLMDecision):  # pragma: no cover - defensive
            dec = LLMDecision(action=str(getattr(dec, "action", "") or ""))
        return dec, decide_ms, server_ms, shot_path

    started_perf = time.perf_counter()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hmjev-spec-mgr")
    future = executor.submit(_worker)
    session = SpeculativeInitSession(
        executor=executor,
        future=future,
        anchor_step=step_num,
        anchor_screen=screen,
        anchor_shot_path=shot_path,
        anchor_observed_texts=anchor_observed,
        started_perf=started_perf,
        budget=budget,
        provisional_intent=provisional_clauses[0],
        provisional_clauses=list(provisional_clauses),
        clause_cursor=0,
    )
    state.speculative_active = True
    emit_event(
        agent,
        SpeculativeStartedEvent(
            step=step_num,
            reason="init",
            budget=budget,
            provisional_intent=provisional_clauses[0],
        ),
    )
    return session


def run_speculative_jev_step(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    session: SpeculativeInitSession,
    screen: NormalizedScreen,
    shot_path: str | None,
    step_num: int,
    obs_ms: float,
) -> str | None:
    """Try one read-only speculative navigation step; returns barrier reason if halted."""
    intent = session.current_clause()
    if not intent:
        return "clause_boundary"
    prov_item = provisional_checklist_item(intent, session.budget)
    if screen.foreground_bundle in agent.LAUNCHER_BUNDLES:
        prov_item.kind = StepKind.LAUNCH
    state.current_subgoal = intent

    open_direct = (
        direct_open_app_action(prov_item, agent, state, screen)
        if screen.foreground_bundle in agent.LAUNCHER_BUNDLES
        else None
    )
    direct_action = open_direct or (
        router_direct_action(state=state, screen=screen, item=prov_item, input_text=None)
        if getattr(agent, "router_literal_direct", False)
        else None
    )
    state.last_decision_source = ""
    if direct_action is not None:
        is_open = direct_action.action == ActionType.OPEN_APP
        decision = BackendDecision(
            action=direct_action,
            backend="rule",
            abstain=False,
            confidence=1.0,
            latency_ms=0.0,
            description=(
                f"speculative open_app direct -> {direct_action.bundle_name}"
                if is_open
                else f"speculative literal direct -> #{direct_action.target_index}"
            ),
            raw_action={
                "action": direct_action.action.value,
                **(
                    {"bundle_name": direct_action.bundle_name}
                    if is_open
                    else {"target_index": direct_action.target_index}
                ),
                "confidence": 1.0,
                "router": "open_app_direct" if is_open else "literal_direct",
            },
        )
        state.last_decision_source = "router_rule"
    else:
        decision = JevBackend().decide(
            agent=agent,
            state=state,
            screen=screen,
            subgoal=intent,
            input_text=None,
            step_num=step_num,
            shot_path=shot_path,
        )
        if decision.backend == "jev":
            emit_jev_telemetry(agent, state, screen, decision, step_num, intent, None)
            state.metrics["jev_ms"] = float(state.metrics.get("jev_ms", 0.0)) + float(decision.latency_ms or 0.0)
        state.total_jev_tokens += int(decision.jev_tokens)
        state.last_decision_source = decision.backend

    if decision.error or decision.abstain or decision.action is None:
        b_reason = decision.abstain_reason or ("jev_error" if decision.error else "no_action")
        emit_event(
            agent,
            SpeculativeBarrierEvent(
                step=step_num,
                reason=b_reason,
                action=decision.action.action.value if decision.action else "",
                target_label=decision.selected_label,
            ),
        )
        state.metrics["speculative_barriers"] = int(state.metrics.get("speculative_barriers", 0)) + 1
        return b_reason

    action = decision.action
    mismatch, matched_indices = evaluate_mismatch(prov_item, decision, screen)
    if mismatch:
        fallback = (
            pick_mismatch_fallback(
                agent,
                state=state,
                screen=screen,
                item=prov_item,
                matched_indices=matched_indices,
                decision=decision,
            )
            if getattr(agent, "jev_mismatch_fallback", False)
            else None
        )
        if fallback is not None:
            fb_el = screen.find_by_index(fallback.target_index)
            decision.action = fallback
            decision.confidence = fallback.confidence
            decision.selected_label = fb_el.to_jev_label(max_text_len=18) if fb_el is not None else ""
            action = fallback
            state.last_decision_source = "jev_fallback"
        else:
            emit_event(
                agent,
                SpeculativeBarrierEvent(
                    step=step_num,
                    reason="mismatch_blocked",
                    action=action.action.value,
                    target_label=decision.selected_label,
                ),
            )
            state.metrics["speculative_barriers"] = int(state.metrics.get("speculative_barriers", 0)) + 1
            return "mismatch_blocked"

    safe, barrier_reason = is_speculative_action_safe(
        action,
        screen,
        state=state,
        danger_keywords=getattr(agent, "danger_keywords", ()),
    )
    if not safe:
        emit_event(
            agent,
            SpeculativeBarrierEvent(
                step=step_num,
                reason=barrier_reason,
                action=action.action.value,
                target_label=decision.selected_label,
            ),
        )
        state.metrics["speculative_barriers"] = int(state.metrics.get("speculative_barriers", 0)) + 1
        return barrier_reason

    emit_event(agent, ExecutorInputEvent(step=step_num, current_subgoal=intent, backend=decision.backend))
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
        state.jev_records[-1]["speculative"] = True
        state.jev_records[-1]["exec_result"] = trace.error or ("ok" if trace.executed else "failed")
    emit_event(
        agent,
        ExecutorResultEvent(
            step=step_num,
            action=action.to_dict(),
            outcome=bool(trace.executed and not trace.error),
            error=str(trace.error or decision.error or ""),
            summary=trace.target_label or decision.description,
            backend=decision.backend,
        ),
    )

    el_ref = screen.find_by_index(action.target_index) if action.target_index is not None else None
    sid = stable_element_identity(el_ref, screen) if el_ref is not None else ""
    tgt_lbl = (
        (el_ref.text or el_ref.description or el_ref.element_id or "")
        if el_ref is not None
        else (action.bundle_name or action.action.value)
    )
    session.trail.append(
        SpeculativeStepRecord(
            step_num=step_num,
            before_screen=screen,
            action=action,
            target_label=tgt_lbl,
            stable_id=sid,
            decision_source=state.last_decision_source,
            executed=bool(trace.executed and not trace.error),
        )
    )
    state.metrics["speculative_steps"] = int(state.metrics.get("speculative_steps", 0)) + 1
    state.speculative_steps_count += 1
    if decision.backend == "jev":
        state.metrics["jev_steps"] = int(state.metrics.get("jev_steps", 0)) + 1
    emit_event(
        agent,
        SpeculativeStepEvent(
            step=step_num,
            action=action.action.value,
            target_index=action.target_index,
            target_label=tgt_lbl,
            backend=decision.backend,
        ),
    )
    accumulate_sleep(state.metrics, sleep_after_execution(agent, screen, action))
    return None
