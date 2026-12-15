"""System Two (LLM) planning, post-step reconciliation, and capability-boundary routing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..cognition.criteria import rank_installed_apps_for_llm
from ..cognition.llm_client import GenerativeLLMClient, LLMDecision
from ..cognition.planner import PlanState, PlanStep, StepKind
from ..cognition.router import DelegationContract, SystemTwoLease, WorkingMemory
from ..core.intent import extract_target_app_names, needs_llm_plan, resolve_target_app_bundle
from ..core.models import ActionType, AgentAction, NormalizedScreen, StepTrace
from .loop_state import (
    LoopState,
    _is_redundant_action_subgoal,
    _is_redundant_back_subgoal,
    _record_plan_event,
    _requires_system_two_capability,
    _screen_ready_for_write,
    detect_active_macro_loop,
    find_unvisited_expected_bundles,
)

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent


def apply_llm_plan_updates(
    *,
    agent: HarmonyMobileJevAgent,
    state: LoopState,
    step_num: int,
    plan: PlanState,
    memory: WorkingMemory,
    llm_dec: LLMDecision,
    action: AgentAction | None = None,
    screen: NormalizedScreen | None = None,
) -> None:
    """Apply structured PlanState updates returned by System Two (step_status / replan / result)."""
    step_done_handled = False
    if plan.planned_by_llm and llm_dec.step_status == "done":
        cur = plan.current_step()
        if cur is not None:
            finished_id = cur.id
            finished_intent = cur.intent
            result_txt = llm_dec.step_result or llm_dec.reasoning
            plan.advance_current(result_txt)
            _record_plan_event(
                agent,
                state,
                "plan_step_done",
                step=step_num,
                step_id=finished_id,
                intent=finished_intent,
                result=result_txt,
            )
            nxt = plan.current_step()
            if (
                cur.kind == StepKind.NAVIGATE
                and nxt is not None
                and nxt.kind in {StepKind.INPUT, StepKind.WRITE}
                and action is not None
                and screen is not None
                and action.action == ActionType.TAP
                and action.target_index is not None
            ):
                tapped_el = screen.find_by_index(action.target_index)
                tapped_label = (
                    f"{tapped_el.text} {tapped_el.description} {tapped_el.element_id}".lower()
                    if tapped_el is not None
                    else ""
                )
                is_submit_btn = any(
                    kw in tapped_label for kw in ("搜索", "提交", "发送", "search", "submit", "send")
                )
                has_filled_input = any(
                    el.editable and bool((el.text or "").strip()) for el in screen.elements
                )
                if is_submit_btn and has_filled_input:
                    plan.advance_current(f"Submitted directly via {tapped_el.text or 'submit'}")
                    agent._emit(
                        "plan_step_done",
                        step=step_num,
                        step_id=nxt.id,
                        intent=nxt.intent,
                        result=nxt.result,
                    )
            step_done_handled = True

    if llm_dec.replan:
        new_steps = [
            PlanStep.from_dict(item, default_id=idx + 1)
            for idx, item in enumerate(llm_dec.replan)
            if isinstance(item, dict)
        ]
        if new_steps:
            if state.installed_apps:
                installed_set = set(state.installed_apps)
                for st in new_steps:
                    if st.target_app and st.target_app not in installed_set:
                        resolved_tb = resolve_target_app_bundle(
                            agent.driver,
                            str(st.target_app),
                            state.installed_apps,
                            allow_device_scan=False,
                        )
                        if resolved_tb:
                            st.target_app = resolved_tb
                        elif "." not in str(st.target_app):
                            st.target_app = None
            was_planned = plan.planned_by_llm
            plan.replace_remaining(new_steps)
            plan.planned_by_llm = True
            state.expected_app_bundles.update(plan.expected_apps())
            _record_plan_event(
                agent,
                state,
                "plan_created" if not was_planned else "plan_updated",
                step=step_num,
                steps=plan.to_compact_list(),
            )
    if not plan.planned_by_llm:
        return
    if llm_dec.step_status == "done" and not step_done_handled:
        cur = plan.current_step()
        if cur is not None:
            finished_id = cur.id
            finished_intent = cur.intent
            result_txt = llm_dec.step_result or llm_dec.reasoning
            plan.advance_current(result_txt)
            _record_plan_event(
                agent,
                state,
                "plan_step_done",
                step=step_num,
                step_id=finished_id,
                intent=finished_intent,
                result=result_txt,
            )
        if action is not None and action.action == ActionType.DONE:
            for rem in plan.steps:
                if rem.status in {"in_progress", "pending"}:
                    rem.status = "done"
                    if not rem.result:
                        rem.result = (llm_dec.step_result or llm_dec.reasoning or "Satisfied on Manager DONE")[:140]
                    _record_plan_event(
                        agent,
                        state,
                        "plan_step_done",
                        step=step_num,
                        step_id=rem.id,
                        intent=rem.intent,
                        result=rem.result,
                    )
    plan.ground_input_steps(
        goal=plan.goal,
        memory_items=memory.snapshot(),
        text_bindings=memory.text_bindings,
    )


def apply_llm_post_step(
    *,
    agent: HarmonyMobileJevAgent,
    state: LoopState,
    step_num: int,
    screen: NormalizedScreen,
    action: AgentAction,
    llm_dec: LLMDecision,
    cur_plan_step: PlanStep | None,
    is_lease_step: bool = False,
    step_budget_exceeded: bool = False,
    learned_already: bool = False,
) -> tuple[int, int, float, float | None]:
    """Shared post-LLM state updates for both Path C (direct manager) and Path D (escalation)."""
    if (
        not learned_already
        and llm_dec.step_status == "done"
        and llm_dec.step_result
        and (cur_plan_step is None or cur_plan_step.kind != StepKind.EXTRACT)
    ):
        agent.context_manager.learn_from_step(screen.foreground_bundle, llm_dec.step_result)
    state.subgoal_steps = 0
    state.needs_manager_init = False
    state.needs_manager_reassess = False
    apply_llm_plan_updates(
        agent=agent,
        state=state,
        step_num=step_num,
        plan=state.plan,
        memory=state.memory,
        llm_dec=llm_dec,
        action=action,
        screen=screen,
    )
    if (
        state.dynamic_manager
        and not state.plan.planned_by_llm
        and action.action != ActionType.DONE
        and isinstance(agent.llm, GenerativeLLMClient)
    ):
        g_apps = extract_target_app_names(state.goal)
        if needs_llm_plan(state.goal, g_apps):
            try:
                ranked = rank_installed_apps_for_llm(state.installed_apps, state.goal, limit=40)
                raw_steps, p_in, p_out, _ = agent.llm.plan(goal=state.goal, installed_apps=ranked)
                state.total_llm_tokens += p_in + p_out
                if raw_steps:
                    new_steps = [
                        PlanStep.from_dict(item, default_id=idx + 1)
                        for idx, item in enumerate(raw_steps)
                        if isinstance(item, dict)
                    ]
                    if new_steps:
                        state.plan.replace_remaining(new_steps)
                        state.plan.planned_by_llm = True
                        state.expected_app_bundles.update(state.plan.expected_apps())
                        _record_plan_event(
                            agent, state, "plan_created", step=step_num, steps=state.plan.to_compact_list()
                        )
            except Exception:
                pass
    dec_bindings = getattr(llm_dec, "text_bindings", None)
    if dec_bindings:
        _record_plan_event(
            agent, state, "text_bindings", step=step_num, bindings=dict(dec_bindings)
        )
    if (
        action.action == ActionType.TAP
        and action.target_index is None
        and action.tap_xy is not None
    ):
        _record_plan_event(
            agent,
            state,
            "coord_hint",
            step=step_num,
            bundle=screen.foreground_bundle,
            label=(llm_dec.reasoning or "tap_xy")[:20],
            xy=list(action.tap_xy),
        )
    if (
        step_budget_exceeded
        and llm_dec.handoff == "jev"
        and cur_plan_step is not None
        and cur_plan_step.status == "in_progress"
    ):
        cur_plan_step.grant_budget_extension(extra=3)
    default_exec_budget = 5 if (state.dynamic_manager or not state.plan.planned_by_llm) else 2
    exec_budget = max(
        1,
        min(
            int(getattr(llm_dec, "executor_steps", None) or default_exec_budget),
            6,
        ),
    )
    if not state.manager_owned and not state.plan.planned_by_llm:
        if llm_dec.subgoal and not _is_redundant_action_subgoal(action, screen, llm_dec.subgoal):
            state.active_subgoal = llm_dec.subgoal
            state.nav_done_when = getattr(llm_dec, "done_when", "")
            state.nav_subgoal_ttl = exec_budget
            _record_plan_event(
                agent,
                state,
                "subgoal",
                step=step_num,
                subgoal=state.active_subgoal,
                done_when=state.nav_done_when,
                budget=exec_budget,
            )
        elif action.action == ActionType.OPEN_APP or _is_redundant_action_subgoal(action, screen, llm_dec.subgoal):
            state.clear_dynamic_subgoal()
    if action.action == ActionType.DONE:
        eff_handoff = "jev"
        state.lease.on_llm_decision("jev")
        state.delegation.clear()
    elif state.manager_owned:
        # Route 1 (Manager-Owned): Manager retains control by default; only explicit
        # `handoff == "jev"` with a concrete scope delegates to `DELEGATED_JEV`.
        state.lease.on_llm_decision("jev")
        eff_handoff = "llm" if action.action == ActionType.LONG_PRESS else llm_dec.handoff
        if eff_handoff != "jev":
            state.delegation.clear()
        else:
            active_after = state.plan.current_step() if state.plan.planned_by_llm else None
            has_explicit_sg = bool(
                llm_dec.subgoal and not _is_redundant_action_subgoal(action, screen, llm_dec.subgoal)
            )
            d_subgoal = llm_dec.subgoal.strip() if has_explicit_sg else ""
            if (
                not d_subgoal
                and active_after is not None
                and active_after.status == "in_progress"
                and active_after.kind in {StepKind.NAVIGATE, StepKind.LOOP}
            ):
                d_subgoal = active_after.intent
            can_open_delegation = bool(
                d_subgoal
                and (
                    active_after is None
                    or active_after.kind not in {StepKind.EXTRACT, StepKind.WRITE}
                    or has_explicit_sg
                )
            )
            if can_open_delegation:
                d_done = (
                    getattr(llm_dec, "done_when", "")
                    or (active_after.done_when if active_after is not None else "")
                )
                state.delegation.start(
                    subgoal=d_subgoal,
                    done_when=d_done,
                    step_id=active_after.id if active_after is not None else None,
                    budget=exec_budget,
                    reason=llm_dec.reasoning,
                )
                _record_plan_event(
                    agent,
                    state,
                    "subgoal",
                    step=step_num,
                    subgoal=state.delegation.subgoal,
                    done_when=state.delegation.done_when,
                    budget=state.delegation.budget,
                )
            else:
                state.delegation.clear()
        return (
            llm_dec.input_tokens,
            llm_dec.output_tokens,
            llm_dec.latency_ms,
            llm_dec.server_latency_ms,
        )
    else:
        if not is_lease_step:
            state.lease.consecutive_llm_steps = 1
        eff_handoff = (
            "llm"
            if action.action == ActionType.LONG_PRESS
            else llm_dec.handoff
        )
        eff_reason = (
            "complete selection/copy action after long_press"
            if action.action == ActionType.LONG_PRESS
            else llm_dec.reasoning
        )
        state.lease.on_llm_decision(eff_handoff, reason=eff_reason)

    delegatable_acts = {
        ActionType.SCROLL_UP,
        ActionType.SCROLL_DOWN,
        ActionType.SWIPE_LEFT,
        ActionType.SWIPE_RIGHT,
        ActionType.TAP,
        ActionType.BACK,
        ActionType.OPEN_APP,
        ActionType.TYPE_TEXT,
        ActionType.PRESS_ENTER,
    }
    scroll_delegatable_acts = {
        ActionType.SCROLL_UP,
        ActionType.SCROLL_DOWN,
        ActionType.SWIPE_LEFT,
        ActionType.SWIPE_RIGHT,
    }
    has_explicit_subgoal = bool(
        llm_dec.subgoal and not _is_redundant_action_subgoal(action, screen, llm_dec.subgoal)
    )
    can_delegate_to_jev = (
        state.plan.planned_by_llm
        and cur_plan_step is not None
        and cur_plan_step.status == "in_progress"
        and llm_dec.handoff == "jev"
        and action.action in delegatable_acts
        and (
            cur_plan_step.kind == StepKind.EXTRACT
            or (
                cur_plan_step.kind == StepKind.WRITE
                and (action.action in scroll_delegatable_acts or has_explicit_subgoal)
            )
        )
    )
    if can_delegate_to_jev and cur_plan_step is not None:
        state.plan_step_jev_delegated_id = cur_plan_step.id
        state.plan_step_jev_turns = 0
        explicit_turns = getattr(llm_dec, "executor_steps", None)
        if explicit_turns is not None:
            state.plan_step_jev_max_turns = max(1, min(int(explicit_turns), 4))
        elif action.action in scroll_delegatable_acts:
            state.plan_step_jev_max_turns = 2
        elif has_explicit_subgoal:
            state.plan_step_jev_max_turns = 3
        else:
            state.plan_step_jev_max_turns = 1
        subgoal = llm_dec.subgoal if has_explicit_subgoal else ""
        if not subgoal:
            if action.action == ActionType.SCROLL_UP:
                subgoal = f"向上滚动以{cur_plan_step.intent}"
            elif action.action == ActionType.SCROLL_DOWN:
                subgoal = f"向下滚动以{cur_plan_step.intent}"
            else:
                subgoal = cur_plan_step.intent
        state.plan_step_jev_subgoal = subgoal
        state.plan_step_jev_done_when = getattr(llm_dec, "done_when", "") or cur_plan_step.done_when
    else:
        state.clear_delegated_subgoal()

    active_after_update = state.plan.current_step() if state.plan.planned_by_llm else None
    subgoal_candidate = (
        llm_dec.subgoal
        if (llm_dec.subgoal and not _is_redundant_action_subgoal(action, screen, llm_dec.subgoal))
        else (
            active_after_update.intent
            if (
                state.dynamic_manager
                and eff_handoff == "jev"
                and active_after_update is not None
                and active_after_update.kind in {StepKind.NAVIGATE, StepKind.INPUT}
            )
            else ""
        )
    )
    if (
        state.plan.planned_by_llm
        and active_after_update is not None
        and active_after_update.status == "in_progress"
        and active_after_update.kind in {StepKind.NAVIGATE, StepKind.INPUT}
        and action.action != ActionType.DONE
        and subgoal_candidate
    ):
        state.nav_subgoal_step_id = active_after_update.id
        state.nav_subgoal_text = subgoal_candidate
        state.nav_done_when = getattr(llm_dec, "done_when", "") or active_after_update.done_when
        state.nav_subgoal_ttl = exec_budget
        if eff_handoff == "jev":
            _record_plan_event(
                agent,
                state,
                "subgoal",
                step=step_num,
                subgoal=state.nav_subgoal_text,
                done_when=state.nav_done_when,
                budget=exec_budget,
            )
    elif state.plan.planned_by_llm:
        state.clear_nav_subgoal()
    return (
        llm_dec.input_tokens,
        llm_dec.output_tokens,
        llm_dec.latency_ms,
        llm_dec.server_latency_ms,
    )


def run_direct_llm_step(
    *,
    agent: HarmonyMobileJevAgent,
    state: LoopState,
    step_num: int,
    screen: NormalizedScreen,
    shot_path: str | None,
    cur_plan_step: PlanStep | None,
    cur_dead_ends: set[int],
) -> tuple[AgentAction, int, int, float, float | None]:
    """Execute Path C: direct System Two (LLM) routing for EXTRACT/WRITE/lease steps."""
    hint_label, is_lease_step = emit_direct_llm_reason(
        agent=agent,
        step_num=step_num,
        plan=state.plan,
        cur_plan_step=cur_plan_step,
        lease=state.lease,
        active_subgoal=state.active_subgoal,
        subgoal_steps=state.subgoal_steps,
        needs_manager_init=state.needs_manager_init,
        needs_manager_reassess=state.needs_manager_reassess,
        manager_owned=state.manager_owned,
    )
    if state.manager_owned:
        if state.delegation.active:
            state.delegation.finish_with_summary("manager_reclaimed")
        exit_ledger = state.delegation.pop_exit_summary()
        if exit_ledger:
            hint_label = f"{exit_ledger}; {hint_label}"
    macro_loop_hit = detect_active_macro_loop(state, screen, cur_plan_step)
    need_vis = agent.allow_ondemand_screenshots and (
        screen.needs_visual_fallback
        or state.unchanged_streak >= 2
        or macro_loop_hit is not None
    )
    if need_vis and not shot_path:
        shot_path = agent._capture_ondemand_screenshot(step_num)
    if macro_loop_hit is not None:
        m_cnt, m_sig = macro_loop_hit
        _record_plan_event(agent, state, "macro_loop", step=step_num, count=m_cnt, signature=m_sig)
        state.lease.on_jev_step()
        hint_label = (
            f"macro_loop({m_cnt}x[{m_sig[:24]}]): same page+step revisited {m_cnt}x in 12 steps "
            "despite intermediate modals/LLM turns — check Completion-First (DONE if goal satisfied) "
            "or switch to an alternative UI path; " + hint_label
        )
    if cur_dead_ends:
        hint_label = f"{hint_label}; avoid_backtracked_indices={sorted(cur_dead_ends)}"
    unvisited_apps = find_unvisited_expected_bundles(state, screen)
    if unvisited_apps:
        hint_label = f"{hint_label}; unvisited_required_apps={unvisited_apps} (do NOT emit DONE until visited)"
    if state.dynamic_manager and not state.plan.planned_by_llm and needs_llm_plan(state.goal, extract_target_app_names(state.goal)):
        hint_label = f"{hint_label}; MUST emit non-empty `replan` steps"
    action, llm_dec = agent._decide_with_llm(
        mode="goal",
        goal=state.goal,
        screen=screen,
        steps=state.steps,
        installed_apps=state.installed_apps,
        shot_path=shot_path,
        hybrid_hint=hint_label,
        working_memory=state.memory,
        plan_steps=state.plan.to_compact_list() if state.plan.planned_by_llm else None,
        force_vision=need_vis,
        role="manager",
        expected_app_bundles=state.expected_app_bundles,
        session_summary=state.session_summary,
    )
    in_tok, out_tok, dec_ms, srv_ms = apply_llm_post_step(
        agent=agent,
        state=state,
        step_num=step_num,
        screen=screen,
        action=action,
        llm_dec=llm_dec,
        cur_plan_step=cur_plan_step,
        is_lease_step=is_lease_step,
    )
    return action, in_tok, out_tok, dec_ms, srv_ms


def advance_post_execution_plan(
    *,
    agent: HarmonyMobileJevAgent,
    state: LoopState,
    step_num: int,
    screen: NormalizedScreen,
    action: AgentAction,
    cur_plan_step: PlanStep | None,
) -> bool:
    """Advance INPUT/LOOP PlanStep deterministically after execution; return True if goal finished."""
    plan = state.plan
    if plan.planned_by_llm and cur_plan_step is not None and cur_plan_step.status == "in_progress":
        if cur_plan_step.kind == StepKind.INPUT:
            input_advance_reason: str | None = None
            if action.action == ActionType.TYPE_TEXT:
                input_advance_reason = f"Typed {action.text!r}"
            elif (
                action.action == ActionType.TAP
                and action.target_index is not None
                and cur_plan_step.input_text
            ):
                tapped_el = screen.find_by_index(action.target_index)
                needle = cur_plan_step.input_text.strip().lower()
                if (
                    tapped_el is not None
                    and not tapped_el.editable
                    and needle
                    and needle in f"{tapped_el.text} {tapped_el.description}".lower()
                ):
                    label = tapped_el.text or tapped_el.description or tapped_el.element_id
                    input_advance_reason = f"Selected matching input item {label!r}"
            if input_advance_reason is not None:
                plan.advance_current(input_advance_reason)
                agent._emit(
                    "plan_step_done",
                    step=step_num,
                    step_id=cur_plan_step.id,
                    intent=cur_plan_step.intent,
                    result=cur_plan_step.result,
                )
        elif cur_plan_step.kind == StepKind.LOOP:
            iter_done = (
                action.action == ActionType.WAIT
                if cur_plan_step.wait_sec is not None
                else action.action in {
                    ActionType.SCROLL_DOWN,
                    ActionType.SCROLL_UP,
                    ActionType.SWIPE_LEFT,
                    ActionType.SWIPE_RIGHT,
                }
            )
            if iter_done and plan.record_loop_iteration():
                agent._emit(
                    "plan_step_done",
                    step=step_num,
                    step_id=cur_plan_step.id,
                    intent=cur_plan_step.intent,
                    result=cur_plan_step.result,
                )
                if plan.all_done():
                    return True
    next_step = plan.current_step()
    if state.plan_step_jev_delegated_id is not None and (
        next_step is None
        or next_step.id != state.plan_step_jev_delegated_id
        or state.plan_step_jev_turns >= state.plan_step_jev_max_turns
    ):
        state.clear_delegated_subgoal()
    if state.nav_subgoal_step_id is not None and (
        next_step is None
        or next_step.id != state.nav_subgoal_step_id
        or state.nav_subgoal_ttl <= 0
    ):
        ttl_exhausted = state.nav_subgoal_ttl <= 0
        step_changed = next_step is None or next_step.id != state.nav_subgoal_step_id
        state.clear_nav_subgoal()
        if (
            state.dynamic_manager
            and action.action != ActionType.DONE
            and next_step is not None
            and next_step.kind != StepKind.LOOP
            and (
                ttl_exhausted
                or (step_changed and next_step.kind in {StepKind.EXTRACT, StepKind.WRITE})
            )
        ):
            state.needs_manager_reassess = True
    if (
        state.manager_owned
        and state.delegation.active
        and action.source in {"jev", "anchor", "planner"}
        and action.action != ActionType.DONE
    ):
        t_lbl = ""
        if action.target_index is not None:
            t_el = screen.find_by_index(action.target_index)
            if t_el is not None:
                t_lbl = (t_el.text or t_el.description or t_el.element_id or "").strip()
        after_fp = state.steps[-1].screen_fingerprint if state.steps else screen.fingerprint
        state.delegation.consume_step()
        state.delegation.record_step(
            step_num=step_num,
            action=action.action.value,
            target=t_lbl or (action.bundle_name or ""),
            before_fp=screen.fingerprint,
            after_fp=after_fp,
            before_el=len(screen.elements),
            after_el=len(screen.elements),
            outcome="executed" if (not state.steps or state.steps[-1].executed) else "failed",
        )
        if state.delegation.exhausted():
            summary = state.delegation.finish_with_summary("budget_exhausted")
            _record_plan_event(agent, state, "delegation_ended", step=step_num, reason="budget_exhausted", ledger=summary)
            if next_step is None or next_step.kind != StepKind.LOOP:
                state.needs_manager_reassess = True
    return action.action == ActionType.DONE


def should_route_direct_to_llm(
    *,
    plan: PlanState,
    cur_plan_step: PlanStep | None,
    lease: SystemTwoLease,
    multi_phase_legacy: bool,
    active_subgoal: str,
    subgoal_steps: int,
    step_num: int,
    steps: list[StepTrace],
    screen: NormalizedScreen,
    plan_step_jev_delegated_id: int | None = None,
    needs_manager_init: bool = False,
    needs_manager_reassess: bool = False,
    dynamic_manager: bool = False,
    nav_subgoal_ttl: int = 0,
    manager_owned: bool = False,
    delegation: DelegationContract | None = None,
) -> bool:
    """Capability-boundary routing decision for System Two (LLM)."""
    if manager_owned:
        if delegation is not None and delegation.active and not delegation.exhausted():
            return False
        return True
    if lease.is_active():
        return True
    if needs_manager_init or needs_manager_reassess:
        if cur_plan_step is not None and cur_plan_step.kind == StepKind.LOOP:
            return False
        return True
    if plan.planned_by_llm and cur_plan_step is not None:
        if cur_plan_step.kind == StepKind.EXTRACT:
            return plan_step_jev_delegated_id != cur_plan_step.id
        if cur_plan_step.kind == StepKind.WRITE:
            if not _screen_ready_for_write(screen):
                return False
            return plan_step_jev_delegated_id != cur_plan_step.id
        return _requires_system_two_capability(cur_plan_step)
    if plan.planned_by_llm and cur_plan_step is None and steps:
        if steps[-1].action.action == ActionType.LONG_PRESS:
            return True
        from .loop_state import _SYS2_CAPABILITY_RE

        if (
            _SYS2_CAPABILITY_RE.search(plan.goal)
            and steps[-1].action.action != ActionType.DONE
            and steps[-1].action.source == "llm"
        ):
            return True

    if dynamic_manager and not plan.planned_by_llm:
        if (
            bool(active_subgoal)
            and bool(steps)
            and steps[-1].action.source == "jev"
            and steps[-1].action.action in {ActionType.TAP, ActionType.OPEN_APP, ActionType.TYPE_TEXT}
            and steps[-1].screen_fingerprint != screen.fingerprint
        ):
            return True
        budget_cap = nav_subgoal_ttl if nav_subgoal_ttl > 0 else 3
        if bool(active_subgoal) and subgoal_steps >= budget_cap:
            return True

    if multi_phase_legacy and step_num == 1:
        return True
    if (
        multi_phase_legacy
        and bool(active_subgoal)
        and bool(steps)
        and steps[-1].action.source == "jev"
        and steps[-1].action.action in {ActionType.TAP, ActionType.OPEN_APP, ActionType.TYPE_TEXT}
        and steps[-1].screen_fingerprint != screen.fingerprint
    ):
        return True
    if multi_phase_legacy and bool(active_subgoal) and subgoal_steps >= 3:
        return True
    return False


def emit_direct_llm_reason(
    *,
    agent: HarmonyMobileJevAgent,
    step_num: int,
    plan: PlanState,
    cur_plan_step: PlanStep | None,
    lease: SystemTwoLease,
    active_subgoal: str,
    subgoal_steps: int,
    needs_manager_init: bool = False,
    needs_manager_reassess: bool = False,
    manager_owned: bool = False,
) -> tuple[str, bool]:
    if not manager_owned and lease.is_active():
        mgr_reason = lease.consume()
        agent._emit(
            "llm_continue",
            step=step_num,
            reason=mgr_reason,
            consecutive=lease.consecutive_llm_steps,
            remaining=lease.remaining_steps,
        )
        return f"llm_lease({mgr_reason})", True

    if needs_manager_init:
        agent._emit("manager_plan", step=step_num, reason="查看实时首屏，规划动态 Plan 与首步 current_subgoal")
        return (
            "manager_plan(init: inspect the live screen, emit grounded `replan` milestones, "
            "extract visible facts into `memory`/`text_bindings`, and set `subgoal` + `done_when` + `executor_steps` for Jev)"
        ), False

    if needs_manager_reassess:
        agent._emit("manager_plan", step=step_num, reason="子目标阶段完成/预算到期，Manager 重审画面并更新计划")
        return (
            "manager_plan(reassess: first check if Goal is already satisfied on CurrentScreen (if so return DONE); "
            "otherwise check if the current screen already reached the active step's page (mark `step_status='done'` without re-executing), "
            "update `memory`/`text_bindings`, `replan` ONLY genuinely remaining steps, and issue next `subgoal` + `done_when` for Jev)"
        ), False

    if plan.planned_by_llm and cur_plan_step is not None:
        if cur_plan_step.kind in {StepKind.EXTRACT, StepKind.WRITE} or _requires_system_two_capability(cur_plan_step):
            agent._emit(
                "manager_plan",
                step=step_num,
                reason=f"Plan step #{cur_plan_step.id} [{cur_plan_step.kind.value}]: {cur_plan_step.intent}",
            )
            return (
                f"plan_step(#{cur_plan_step.id} {cur_plan_step.kind.value}: {cur_plan_step.intent}; "
                "complete this cognitive step and set step_status='done' + step_result when satisfied)"
            ), False
        agent._emit(
            "manager_plan",
            step=step_num,
            reason=f"检查 Plan step #{cur_plan_step.id} ({cur_plan_step.intent}) 是否已到达目标页",
        )
        return (
            f"plan_checkpoint(#{cur_plan_step.id} {cur_plan_step.intent}; "
            "if arrived, mark step_status='done' and perform next step or extract visible facts)"
        ), False

    if plan.planned_by_llm and cur_plan_step is None:
        agent._emit("manager_plan", step=step_num, reason="完成最终复制/收尾动作并确认任务完成")
        return (
            "complete remaining clipboard/write action on screen (e.g. tap 复制/全选) and emit DONE when finished",
            False,
        )

    if manager_owned:
        if cur_plan_step is not None:
            agent._emit(
                "manager_plan",
                step=step_num,
                reason=f"Manager 事务推进 #{cur_plan_step.id} [{cur_plan_step.kind.value}]: {cur_plan_step.intent}",
            )
            return (
                f"manager_owned(step #{cur_plan_step.id} {cur_plan_step.kind.value}: {cur_plan_step.intent}; "
                "stay handoff='llm' until this transaction is closed, or set handoff='jev' with explicit subgoal+done_when to delegate)"
            ), False
        agent._emit("manager_plan", step=step_num, reason="Manager 主导决策，闭环当前界面事务")
        return (
            "manager_owned(keep handoff='llm' while completing forms/modals/pickers/verification; "
            "set handoff='jev' with subgoal+done_when ONLY when delegating routine navigation/scrolling)"
        ), False

    if step_num == 1:
        agent._emit("manager_plan", step=step_num, reason="分解多阶段任务并下发首步子目标")
        return (
            "manager_plan(init: decompose multi-phase goal, extract any already-visible facts into memory, "
            "and set atomic `subgoal` for Jev)"
        ), False
    if subgoal_steps >= 3:
        agent._emit("manager_plan", step=step_num, reason=f"子目标执行{subgoal_steps}步未切换，Manager 重新规划")
        return (
            f"manager_plan(replan: Jev spent {subgoal_steps} steps on subgoal={active_subgoal!r}; "
            "first check if CurrentScreen already satisfies this subgoal or the entire Goal (emit DONE if complete), "
            "else update memory and issue a clearer atomic `subgoal` without repeating already-reached pages)"
        ), False
    agent._emit("manager_plan", step=step_num, reason="已进入新页面，Manager 提取信息并下发下一子目标")
    return (
        f"manager_plan(checkpoint: Jev completed action toward subgoal={active_subgoal!r}; "
        "first check if Goal is now satisfied on CurrentScreen (emit DONE if complete), "
        "else extract visible facts into memory, mark completed step/subgoal done without re-entering already-reached pages, and set next atomic `subgoal`)"
    ), False
