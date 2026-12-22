"""Speculative lookahead join, replay, and rollback execution."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from ..cognition.checklist import apply_manager_checklist_update
from ..core.models import ActionType, AgentAction, NormalizedScreen
from .checklist_helpers import (
    SpecJoinResult,
    apply_blocked_copy_skip_state,
    build_return_to_source_app_action,
    check_premature_copy_skip,
    direct_action_from_decision,
    emit_checklist_update_events,
    ensure_copy_prep_checklist_item,
    execute_manager_direct_action,
    has_unfinished_copy_item,
    record_manager_events_for_decision,
)
from .checklist_step import run_llm_rescue_for_gated_item
from .events import (
    ChecklistItemTickedEvent,
    ErrorEvent,
    SpeculativeJoinedEvent,
    SpeculativeRollbackEvent,
)
from .loop_common import (
    accumulate_sleep,
    emit_event,
    observe_screen,
    record_state_outcome,
    sleep_after_execution,
)
from .run_state import RunState
from .speculative import (
    SpeculativeInitSession,
    apply_decision_semantic_updates,
    evaluate_speculation_alignment,
    replay_checklist_ticks_over_screens,
)

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent


def execute_speculative_rollback(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    screen: NormalizedScreen,
    shot_path: str | None,
    step_num: int,
    anchor_screen: NormalizedScreen,
    rollback_depth: int,
) -> tuple[NormalizedScreen, str | None, int]:
    cur_screen = screen
    cur_shot = shot_path
    rolled = 0
    for _ in range(max(1, rollback_depth)):
        if cur_screen.fingerprint == anchor_screen.fingerprint:
            break
        prev_fp = cur_screen.fingerprint
        prev_bundle = cur_screen.foreground_bundle
        anchor_bundle = anchor_screen.foreground_bundle or ""
        if anchor_bundle and prev_bundle and prev_bundle != anchor_bundle:
            if anchor_bundle in agent.LAUNCHER_BUNDLES:
                back_action = AgentAction(
                    action=ActionType.HOME,
                    confidence=1.0,
                    source="speculative_rollback",
                    note="rollback off-path speculative jump to launcher",
                )
            else:
                back_action = AgentAction(
                    action=ActionType.OPEN_APP,
                    bundle_name=anchor_bundle,
                    ability_name=anchor_screen.foreground_ability or "EntryAbility",
                    confidence=1.0,
                    source="speculative_rollback",
                    note="rollback off-path speculative app switch",
                )
        else:
            back_action = AgentAction(
                action=ActionType.BACK,
                confidence=1.0,
                source="speculative_rollback",
                note="rollback off-path speculative navigation",
            )
            if state.nav_guard is not None and state.nav_guard.would_exit_expected_app(
                back_action, cur_screen, expected_app_bundles=state.expected_app_bundles
            ):
                break
        trace = agent._execute_and_record_step(
            steps=state.steps,
            step_num=step_num,
            screen=cur_screen,
            action=back_action,
            obs_ms=0.0,
            decide_ms=0.0,
            shot_path=cur_shot,
        )
        ok = record_state_outcome(
            state,
            step_num=step_num,
            action=back_action,
            executed=trace.executed,
            error=trace.error,
            screen=cur_screen,
            backend="speculative_rollback",
            trace=trace,
        )
        if state.nav_guard is not None and ok:
            state.nav_guard.record_action(back_action)
        rolled += 1
        accumulate_sleep(state.metrics, sleep_after_execution(agent, cur_screen, back_action))
        try:
            cur_screen, cur_shot, obs2, dump2, norm2 = observe_screen(agent, step_num)
            state.metrics["observe_ms"] = float(state.metrics.get("observe_ms", 0.0)) + float(obs2)
            state.metrics["observe_dump_ms"] = float(state.metrics.get("observe_dump_ms", 0.0)) + float(dump2)
            state.metrics["observe_normalize_ms"] = float(state.metrics.get("observe_normalize_ms", 0.0)) + float(norm2)
            state.metrics["observe_count"] = int(state.metrics.get("observe_count", 0)) + 1
            state.visited_fps.add(cur_screen.fingerprint)
            state.current_screen = cur_screen
            if state.nav_guard is not None:
                state.nav_guard.observe(cur_screen)
            if cur_screen.fingerprint == prev_fp and cur_screen.foreground_bundle == prev_bundle:
                break
        except Exception:
            break
    if rolled > 0:
        state.metrics["speculative_rollback_steps"] = (
            int(state.metrics.get("speculative_rollback_steps", 0)) + rolled
        )
        emit_event(
            agent,
            SpeculativeRollbackEvent(
                step=step_num,
                reason="misprediction",
                rollback_steps=rolled,
                target_fingerprint=cur_screen.fingerprint,
            ),
        )
    return cur_screen, cur_shot, rolled


def join_speculative_init(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    session: SpeculativeInitSession,
    screen: NormalizedScreen,
    shot_path: str | None,
    step_num: int,
    obs_ms: float,
) -> SpecJoinResult:
    metrics = state.metrics
    metrics["llm_manager_calls"] = int(metrics.get("llm_manager_calls", 0)) + 1
    state.jev_ranking_cache.clear()

    t_wait0 = time.perf_counter()
    try:
        dec, decide_ms, server_ms, _used_shot = session.future.result()
    except Exception as exc:
        session.close()
        state.speculative_active = False
        emit_event(agent, ErrorEvent(step=step_num, scope="manager", error=str(exc)[:200]))
        emit_event(agent, SpeculativeJoinedEvent(step=step_num, outcome="error"))
        return SpecJoinResult(
            finished=True,
            success=False,
            stop_reason="manager_error",
            screen=screen,
            shot_path=shot_path,
            outcome="error",
        )
    t_wait_done = time.perf_counter()
    session.finished_perf = t_wait_done

    blocking_wait_ms = max(0.0, (t_wait_done - t_wait0) * 1000.0)
    llm_wall_ms = max(0.0, (t_wait_done - session.started_perf) * 1000.0)
    overlap_saved_ms = max(0.0, llm_wall_ms - blocking_wait_ms)
    metrics["llm_ms"] = float(metrics.get("llm_ms", 0.0)) + float(decide_ms or 0.0)
    metrics["llm_blocking_wait_ms"] = float(metrics.get("llm_blocking_wait_ms", 0.0)) + blocking_wait_ms
    metrics["speculative_overlap_ms"] = float(metrics.get("speculative_overlap_ms", 0.0)) + overlap_saved_ms

    apply_decision_semantic_updates(agent, state, dec, anchor_screen=session.anchor_screen)
    accomplished = record_manager_events_for_decision(
        agent, state=state, dec=dec, decide_ms=decide_ms, step_num=step_num
    )
    direct_action = direct_action_from_decision(dec)
    blocked_skip, block_reason, src_app, src_bundle = check_premature_copy_skip(
        agent, state=state, screen=screen, action=direct_action, accomplished=accomplished
    )
    if blocked_skip:
        accomplished = False
        direct_action = None
        apply_blocked_copy_skip_state(state, src_app=src_app, block_reason=block_reason)
    if accomplished:
        emit_event(
            agent,
            SpeculativeJoinedEvent(
                step=step_num,
                outcome="done",
                llm_wall_ms=llm_wall_ms,
                blocking_wait_ms=blocking_wait_ms,
                overlap_saved_ms=overlap_saved_ms,
                replayed_ticks=0,
            ),
        )
        session.close()
        state.speculative_active = False
        return SpecJoinResult(
            finished=True,
            success=True,
            stop_reason="goal_completed",
            screen=screen,
            shot_path=shot_path,
            outcome="done",
        )

    prev_front = next((it for it in state.steps_plan if it.status not in {"done", "skipped"}), None)
    prev_front_id = prev_front.id if prev_front is not None else None
    info = apply_manager_checklist_update(state, dec, screen=session.anchor_screen)
    if src_app and not has_unfinished_copy_item(state):
        ensure_copy_prep_checklist_item(state, src_app)
        info["changed"] = True
    new_front = next((it for it in state.steps_plan if it.status not in {"done", "skipped"}), None)
    if new_front is not None and prev_front_id is not None and new_front.id != prev_front_id and not getattr(dec, "input_text", None):
        state.pending_input_text = None
    emit_checklist_update_events(agent, state=state, info=info, step_num=step_num)

    screens_to_replay = list(session.observed_screens)
    if not screens_to_replay or screens_to_replay[-1].fingerprint != screen.fingerprint:
        screens_to_replay.append(screen)
    replayed = replay_checklist_ticks_over_screens(
        state,
        anchor_screen=session.anchor_screen,
        anchor_step=session.anchor_step,
        observed_screens=screens_to_replay,
    )
    if replayed:
        metrics["items_ticked_by_rule"] = int(metrics.get("items_ticked_by_rule", 0)) + len(replayed)
        metrics["speculative_replayed_ticks"] = int(metrics.get("speculative_replayed_ticks", 0)) + len(replayed)
        for rec in replayed:
            emit_event(
                agent,
                ChecklistItemTickedEvent(
                    step=step_num,
                    item_id=int(rec["item_id"]),
                    rule_type=str(rec["rule_type"]),
                    evidence=str(rec["evidence"]),
                ),
            )

    outcome, direct_done, rollback_depth = evaluate_speculation_alignment(
        state,
        session=session,
        current_screen=screen,
        replayed_ticks=replayed,
        direct_action=direct_action,
    )
    emit_event(
        agent,
        SpeculativeJoinedEvent(
            step=step_num,
            outcome=outcome,
            llm_wall_ms=llm_wall_ms,
            blocking_wait_ms=blocking_wait_ms,
            overlap_saved_ms=overlap_saved_ms,
            replayed_ticks=len(replayed),
        ),
    )

    cur_screen = screen
    cur_shot = shot_path
    rolled = 0
    if outcome == "miss" and rollback_depth > 0:
        metrics["speculative_rollbacks"] = int(metrics.get("speculative_rollbacks", 0)) + 1
        state.speculative_rollbacks += 1
        cur_screen, cur_shot, rolled = execute_speculative_rollback(
            agent,
            state=state,
            screen=cur_screen,
            shot_path=cur_shot,
            step_num=step_num,
            anchor_screen=session.anchor_screen,
            rollback_depth=rollback_depth,
        )
        if rolled > 0:
            state.unchanged_streak = 0
    elif session.trail:
        metrics["speculative_hits"] = int(metrics.get("speculative_hits", 0)) + 1
        state.speculative_hits += 1

    session.close()
    state.speculative_active = False

    if blocked_skip:
        if src_bundle and cur_screen.foreground_bundle != src_bundle:
            src_action = build_return_to_source_app_action(src_app, src_bundle)
            execute_manager_direct_action(
                agent,
                state=state,
                screen=cur_screen,
                action=src_action,
                step_num=step_num,
                obs_ms=obs_ms,
                decide_ms=decide_ms,
                server_ms=server_ms,
                llm_in_tok=int(getattr(dec, "input_tokens", 0) or 0),
                llm_out_tok=int(getattr(dec, "output_tokens", 0) or 0),
                shot_path=cur_shot,
            )
            accumulate_sleep(metrics, sleep_after_execution(agent, cur_screen, src_action))
            return SpecJoinResult(acted=True, screen=cur_screen, shot_path=cur_shot, outcome=outcome)
        prep_item = ensure_copy_prep_checklist_item(state, src_app)
        state.current_subgoal = prep_item.intent
        acted = run_llm_rescue_for_gated_item(
            agent,
            state=state,
            screen=cur_screen,
            shot_path=cur_shot,
            step_num=step_num,
            obs_ms=obs_ms,
            item=prep_item,
            reason=block_reason,
        )
        return SpecJoinResult(acted=acted, screen=cur_screen, shot_path=cur_shot, outcome=outcome)

    if direct_action is not None and not direct_done:
        execute_manager_direct_action(
            agent,
            state=state,
            screen=cur_screen,
            action=direct_action,
            step_num=step_num,
            obs_ms=obs_ms,
            decide_ms=decide_ms,
            server_ms=server_ms,
            llm_in_tok=int(getattr(dec, "input_tokens", 0) or 0),
            llm_out_tok=int(getattr(dec, "output_tokens", 0) or 0),
            shot_path=cur_shot,
        )
        metrics["llm_executor_steps"] = int(metrics.get("llm_executor_steps", 0)) + 1
        accumulate_sleep(metrics, sleep_after_execution(agent, cur_screen, direct_action))
        return SpecJoinResult(acted=True, screen=cur_screen, shot_path=cur_shot, outcome=outcome)

    if not state.steps_plan and direct_done:
        return SpecJoinResult(acted=True, screen=cur_screen, shot_path=cur_shot, outcome=outcome)
    if rolled > 0 and state.steps_plan:
        return SpecJoinResult(acted=True, screen=cur_screen, shot_path=cur_shot, outcome=outcome)
    return SpecJoinResult(screen=cur_screen, shot_path=cur_shot, outcome=outcome)
