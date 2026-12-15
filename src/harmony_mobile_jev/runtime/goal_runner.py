"""Goal-directed HarmonyOS NEXT GUI automation orchestration loop (threshold-free Dual-System)."""

from __future__ import annotations

import re
import time
import warnings
from typing import TYPE_CHECKING, Any

from ..cognition.anchor_memory import _is_synthetic_element_id, compute_page_signature
from ..cognition.criteria import rank_installed_apps_for_llm
from ..cognition.llm_client import GenerativeLLMClient, LLMClientError
from ..cognition.planner import PlanState, PlanStep, StepKind
from ..cognition.router import SystemTwoLease, WorkingMemory
from ..core.intent import (
    extract_input_text_from_goal,
    extract_target_app_names,
    is_multi_phase_goal,
    needs_llm_plan,
    probe_missing_system_bundles,
    resolve_target_app_bundle,
)
from ..core.models import (
    ActionType,
    AgentAction,
    NormalizedScreen,
    RunResult,
)
from ..execution.guard import NavigationGuard
from ..reporting.reporter import write_run_artifacts
from .jev_executor import run_jev_step
from .loop_state import (
    LoopState,
    _clear_nav_subgoal,
    _compute_avg_latencies,
    _is_redundant_back_subgoal,
    _record_plan_event,
    _sanitize_open_app_action,
    _screen_matches_completion_cues,
    _screen_ready_for_write,
    _should_whitelist_opened_bundle,
    find_unvisited_expected_bundles,
)
from .plan_manager import (
    advance_post_execution_plan,
    emit_direct_llm_reason,
    run_direct_llm_step,
    should_route_direct_to_llm,
)

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent

__all__ = [
    "LoopState",
    "_clear_nav_subgoal",
    "_compute_avg_latencies",
    "_is_redundant_back_subgoal",
    "_record_plan_event",
    "_sanitize_open_app_action",
    "_screen_matches_completion_cues",
    "run_goal_loop",
]


def _init_loop_state(
    agent: HarmonyMobileJevAgent,
    *,
    goal: str,
    start_bundle: str | None,
    initial_memory: list[str] | None,
    session_summary: str,
) -> LoopState:
    """Initialize Stage 0 PlanState, deterministically launch start app, and build LoopState."""
    target_app_names = extract_target_app_names(goal)
    need_app_list = (agent.brain not in {"grid_vlm", "ocr_hybrid"}) or bool(target_app_names)
    installed_apps = agent.driver.list_installed_apps() if need_app_list else []
    if installed_apps and target_app_names:
        installed_apps = probe_missing_system_bundles(agent.driver, target_app_names, installed_apps)

    expected_app_bundles: set[str] = set()
    total_llm_tokens = 0

    plan = PlanState(goal=goal, steps=[], planned_by_llm=False)
    plan_events: list[dict[str, Any]] = []
    dynamic_manager = False
    needs_manager_init = False
    has_custom_stage0_planner = (
        agent.llm is not None
        and callable(getattr(agent.llm, "plan", None))
        and not isinstance(agent.llm, GenerativeLLMClient)
    )
    wants_dynamic_manager = (
        isinstance(agent.llm, GenerativeLLMClient)
        or bool(getattr(agent.llm, "use_dynamic_manager", False))
    )
    force_cross_app_stage0 = bool(
        isinstance(agent.llm, GenerativeLLMClient)
        and callable(getattr(agent.llm, "plan", None))
        and len(target_app_names) >= 2
    )
    if (
        agent.brain == "hybrid"
        and agent.llm is not None
        and needs_llm_plan(goal, target_app_names)
    ):
        if (has_custom_stage0_planner and not wants_dynamic_manager) or force_cross_app_stage0:
            try:
                ranked_apps = rank_installed_apps_for_llm(installed_apps, goal, limit=40)
                raw_steps, p_in, p_out, _ = agent.llm.plan(goal=goal, installed_apps=ranked_apps)
                total_llm_tokens += p_in + p_out
                if raw_steps:
                    installed_set = set(installed_apps)
                    if installed_set:
                        for rs in raw_steps:
                            tb = rs.get("target_app")
                            if tb and tb not in installed_set:
                                resolved_tb = resolve_target_app_bundle(
                                    agent.driver,
                                    str(tb),
                                    installed_apps,
                                    allow_device_scan=False,
                                )
                                if resolved_tb:
                                    rs["target_app"] = resolved_tb
                                elif "." not in str(tb):
                                    rs["target_app"] = None
                    plan = PlanState.from_raw_plan(goal, raw_steps, planned_by_llm=True)
                    compact_steps = plan.to_compact_list()
                    plan_events.append({"type": "plan_created", "steps": compact_steps})
                    agent._emit("plan_created", steps=compact_steps)
                    expected_app_bundles.update(plan.expected_apps())
            except Exception as exc:
                agent._emit("plan_failed", error=str(exc))
                warnings.warn(
                    f"LLM plan() failed ({exc}); falling back to reactive orchestration.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                plan = PlanState(goal=goal, steps=[], planned_by_llm=False)
                dynamic_manager = True
                needs_manager_init = True
        elif wants_dynamic_manager:
            dynamic_manager = True
            needs_manager_init = True

    failed_init_bundles: set[str] = set()
    if start_bundle:
        expected_app_bundles.add(start_bundle)
        try:
            agent.driver.start_app(start_bundle)
        except Exception as exc:
            expected_app_bundles.discard(start_bundle)
            failed_init_bundles.add(start_bundle)
            agent._emit("app_launch_failed", bundle_name=start_bundle, error=str(exc))
        else:
            if plan.planned_by_llm:
                cur0 = plan.current_step()
                if cur0 is not None and cur0.kind == StepKind.LAUNCH and cur0.target_app == start_bundle:
                    plan.advance_current(f"Launched {start_bundle}")
            if agent.step_delay_sec > 0:
                time.sleep(max(agent.step_delay_sec, 1.2))
    elif plan.planned_by_llm and agent.auto_launch_app:
        cur0 = plan.current_step()
        if cur0 is not None and cur0.kind == StepKind.LAUNCH and cur0.target_app:
            fg_bundle, _ = agent.driver.get_foreground_app()
            launched_ok = fg_bundle == cur0.target_app
            if not launched_ok:
                try:
                    agent.driver.start_app(cur0.target_app)
                    agent._emit("app_launch", bundle_name=cur0.target_app, app_query=cur0.intent)
                    if agent.step_delay_sec > 0:
                        time.sleep(max(agent.step_delay_sec, 1.5))
                    launched_ok = True
                except Exception as exc:
                    expected_app_bundles.discard(cur0.target_app)
                    failed_init_bundles.add(cur0.target_app)
                    agent._emit("app_launch_failed", bundle_name=cur0.target_app, error=str(exc))
            if launched_ok:
                plan.advance_current(f"Launched {cur0.target_app}")
    elif agent.auto_launch_app and target_app_names:
        resolved_bundle = resolve_target_app_bundle(agent.driver, target_app_names[0], installed_apps)
        if resolved_bundle:
            expected_app_bundles.add(resolved_bundle)
            fg_bundle, _ = agent.driver.get_foreground_app()
            if fg_bundle != resolved_bundle:
                try:
                    agent.driver.start_app(resolved_bundle)
                    agent._emit("app_launch", bundle_name=resolved_bundle, app_query=target_app_names[0])
                    if agent.step_delay_sec > 0:
                        time.sleep(max(agent.step_delay_sec, 1.5))
                except Exception as exc:
                    expected_app_bundles.discard(resolved_bundle)
                    failed_init_bundles.add(resolved_bundle)
                    agent._emit("app_launch_failed", bundle_name=resolved_bundle, error=str(exc))

    if not plan.planned_by_llm and installed_apps and target_app_names and expected_app_bundles:
        for app_name in target_app_names:
            extra_b = resolve_target_app_bundle(
                agent.driver,
                app_name,
                installed_apps,
                allow_device_scan=False,
            )
            if extra_b and extra_b not in failed_init_bundles:
                expected_app_bundles.add(extra_b)

    memory = WorkingMemory()
    if initial_memory:
        memory.update(initial_memory)

    manager_owned = False
    return LoopState(
        goal=goal,
        installed_apps=installed_apps,
        expected_app_bundles=expected_app_bundles,
        plan=plan,
        desired_input_text=extract_input_text_from_goal(goal),
        multi_phase_legacy=(not plan.planned_by_llm) and (not dynamic_manager) and is_multi_phase_goal(goal),
        memory=memory,
        lease=SystemTwoLease(max_lease_steps=2, max_consecutive_llm=3),
        nav_guard=NavigationGuard(launcher_bundles=agent.LAUNCHER_BUNDLES),
        dynamic_manager=dynamic_manager,
        manager_owned=manager_owned,
        needs_manager_init=needs_manager_init,
        plan_events=plan_events,
        failed_bundles=failed_init_bundles,
        session_summary=session_summary,
        total_llm_tokens=total_llm_tokens,
    )


def _observe_step_screen(
    agent: HarmonyMobileJevAgent, step_num: int
) -> tuple[NormalizedScreen, str | None, float]:
    if agent.brain == "grid_vlm":
        return agent._observe_grid_only(step_num)
    if agent.brain == "ocr_hybrid":
        return agent._observe_ocr_only(step_num)
    screen, obs_ms = agent._observe()
    shot_path = agent._save_step_screenshot(step_num)
    return screen, shot_path, obs_ms


def _update_step_streaks_and_dead_ends(
    state: LoopState,
    screen: NormalizedScreen,
    *,
    agent: HarmonyMobileJevAgent | None = None,
) -> set[int]:
    """Update scroll/unchanged streaks, anchor outcomes, and dead-end blacklists."""
    if state.pending_anchor_tap is not None:
        prev_scr, prev_intent, tapped_el, prev_src = state.pending_anchor_tap
        state.pending_anchor_tap = None
        same_bundle = screen.foreground_bundle == prev_scr.foreground_bundle
        prev_sig = compute_page_signature(prev_scr)
        cur_sig = compute_page_signature(screen)
        minor_el_delta = abs(len(screen.elements) - len(prev_scr.elements)) < 6
        no_structural_transition = bool(
            same_bundle and cur_sig == prev_sig and minor_el_delta
        )
        if no_structural_transition:
            if prev_src == "anchor":
                state.anchor_blocked_sigs.add((prev_sig, tapped_el.index))
                state.ineffective_by_fp.setdefault(prev_scr.fingerprint, set()).add(tapped_el.index)
                state.ineffective_by_fp.setdefault(screen.fingerprint, set()).add(tapped_el.index)
                if agent is not None:
                    agent.anchor_memory.record_outcome(
                        screen=prev_scr,
                        intent=prev_intent,
                        element=tapped_el,
                        succeeded=False,
                    )
        else:
            state.commit_anchor_candidate = (prev_scr, prev_intent, tapped_el, prev_src)

    if state.steps:
        prev_step = state.steps[-1]
        if prev_step.action.action in {
            ActionType.SCROLL_DOWN,
            ActionType.SCROLL_UP,
            ActionType.SWIPE_LEFT,
            ActionType.SWIPE_RIGHT,
        }:
            state.scroll_streak += 1
        else:
            state.scroll_streak = 0

        if (
            prev_step.action.action != ActionType.WAIT
            and prev_step.screen_fingerprint == screen.fingerprint
        ):
            state.unchanged_streak += 1
            if (
                prev_step.action.action == ActionType.TAP
                and prev_step.action.target_index is not None
            ):
                state.ineffective_by_fp.setdefault(screen.fingerprint, set()).add(
                    prev_step.action.target_index
                )
        else:
            state.unchanged_streak = 0
            drifted_after_tap = bool(
                prev_step.action.action == ActionType.TAP
                and prev_step.action.target_index is not None
                and state.expected_app_bundles
                and prev_step.foreground_bundle in state.expected_app_bundles
                and (
                    agent.router.is_unexpected_app_drift(
                        screen,
                        expected_app_bundles=state.expected_app_bundles,
                        confirmed_non_drift_bundles=state.confirmed_non_drift_bundles,
                        launcher_bundles=agent.LAUNCHER_BUNDLES,
                    )
                    if agent is not None
                    else screen.foreground_bundle not in state.expected_app_bundles
                )
            )
            if drifted_after_tap:
                assert prev_step.action.target_index is not None
                state.dead_end_taps_by_fp.setdefault(prev_step.screen_fingerprint, set()).add(
                    prev_step.action.target_index
                )
                if state.last_tapped_key and state.last_tapped_key not in {"(unnamed)", "(icon)"}:
                    state.dead_end_keys_by_bundle.setdefault(
                        prev_step.foreground_bundle, set()
                    ).add(state.last_tapped_key)
                if state.last_tapped_coords is not None:
                    dcx, dcy = state.last_tapped_coords
                    state.drift_coords_by_bundle.setdefault(
                        prev_step.foreground_bundle, []
                    ).append((dcx, dcy, len(state.steps) + 8))
                state.pending_nav_edge = None
            elif (
                prev_step.action.action == ActionType.TAP
                and prev_step.action.target_index is not None
            ):
                state.pending_nav_edge = (
                    prev_step.screen_fingerprint,
                    prev_step.action.target_index,
                    prev_step.foreground_bundle,
                    state.last_tapped_key,
                    state.last_tapped_coords,
                )
            elif (
                prev_step.action.action in {ActionType.BACK, ActionType.OPEN_APP}
                and state.pending_nav_edge is not None
            ):
                orig_fp, orig_idx, orig_bundle, orig_key, orig_coords = state.pending_nav_edge
                returned_from_drift = (
                    prev_step.action.action == ActionType.BACK
                    or prev_step.foreground_bundle != orig_bundle
                )
                if screen.foreground_bundle == orig_bundle and returned_from_drift:
                    state.dead_end_taps_by_fp.setdefault(orig_fp, set()).add(orig_idx)
                    state.dead_end_taps_by_fp.setdefault(screen.fingerprint, set()).add(orig_idx)
                    if orig_key and orig_key not in {"(unnamed)", "(icon)"}:
                        state.dead_end_keys_by_bundle.setdefault(orig_bundle, set()).add(orig_key)
                    if prev_step.foreground_bundle != orig_bundle and orig_coords is not None:
                        state.drift_coords_by_bundle.setdefault(orig_bundle, []).append(
                            (orig_coords[0], orig_coords[1], len(state.steps) + 8)
                        )
                state.pending_nav_edge = None
            elif prev_step.action.action != ActionType.WAIT:
                state.pending_nav_edge = None

    cur_dead_ends = set(state.dead_end_taps_by_fp.get(screen.fingerprint, set()))
    bundle_dead_keys = state.dead_end_keys_by_bundle.get(screen.foreground_bundle)
    if bundle_dead_keys:
        for el in screen.elements:
            ekey = (el.element_id or el.text or el.description or "").strip()
            if ekey and ekey in bundle_dead_keys:
                cur_dead_ends.add(el.index)
    active_drift_coords = [
        (cx, cy, exp)
        for cx, cy, exp in state.drift_coords_by_bundle.get(screen.foreground_bundle, [])
        if len(state.steps) < exp
    ]
    if screen.foreground_bundle in state.drift_coords_by_bundle:
        state.drift_coords_by_bundle[screen.foreground_bundle] = active_drift_coords
    if active_drift_coords:
        for el in screen.elements:
            ex, ey = el.bounds.center
            if any(abs(ex - cx) <= 35 and abs(ey - cy) <= 35 for cx, cy, _ in active_drift_coords):
                cur_dead_ends.add(el.index)
    return cur_dead_ends


_OPEN_INPUT_NAV_RE = re.compile(
    r"(?:打开|点击|进入|新建|创建|聚焦|open|tap|focus|create).{0,18}"
    r"(?:搜索栏|搜索框|输入框|文本框|编辑器|笔记|search|input|editor|text\s*box)",
    re.IGNORECASE,
)
_STATE_CHANGE_NAV_RE = re.compile(
    r"(?:改为|改成|切换|选择|点选|勾选|设置|修改|确认|筛选|排序|change|switch|select|choose|pick|set|filter|sort)",
    re.IGNORECASE,
)


def _is_input_prep_navigate_step(step: PlanStep, screen: NormalizedScreen) -> bool:
    """Return True only when a NAVIGATE step explicitly prepares an input/editor screen."""
    intent = (step.intent or "").strip()
    if not intent or _STATE_CHANGE_NAV_RE.search(intent):
        return False
    if not _OPEN_INPUT_NAV_RE.search(intent):
        return False
    if step.done_when and not _screen_matches_completion_cues(
        screen, done_when=step.done_when, goal_subject="", goal=intent
    ):
        return False
    return True


def _resolve_active_plan_step(
    agent: HarmonyMobileJevAgent,
    state: LoopState,
    step_num: int,
    screen: NormalizedScreen,
) -> PlanStep | None:
    """Resolve current PlanStep, auto-advancing already-active LAUNCH and editable-input NAVIGATE."""
    plan = state.plan
    cur_plan_step: PlanStep | None = plan.current_step() if plan.planned_by_llm else None
    while (
        cur_plan_step is not None
        and cur_plan_step.kind == StepKind.LAUNCH
        and cur_plan_step.target_app
        and screen.foreground_bundle == cur_plan_step.target_app
    ):
        plan.advance_current(f"Already in {cur_plan_step.target_app}")
        cur_plan_step = plan.current_step()

    if (
        plan.planned_by_llm
        and cur_plan_step is not None
        and cur_plan_step.kind == StepKind.NAVIGATE
        and screen.foreground_bundle not in agent.LAUNCHER_BUNDLES
        and any(el.editable for el in screen.elements)
        and _is_input_prep_navigate_step(cur_plan_step, screen)
    ):
        next_pending = next(
            (s for s in plan.steps if s.id > cur_plan_step.id and s.status == "pending"),
            None,
        )
        if next_pending is not None and next_pending.kind in {StepKind.WRITE, StepKind.INPUT}:
            finished_id = cur_plan_step.id
            finished_intent = cur_plan_step.intent
            plan.advance_current("Editable input field visible on screen")
            agent._emit(
                "plan_step_done",
                step=step_num,
                step_id=finished_id,
                intent=finished_intent,
                result=cur_plan_step.result,
            )
            cur_plan_step = plan.current_step()

    if state.nav_subgoal_step_id is not None and (
        cur_plan_step is None or cur_plan_step.id != state.nav_subgoal_step_id
    ):
        state.clear_nav_subgoal()

    if (
        cur_plan_step is not None
        and state.plan_step_jev_delegated_id == cur_plan_step.id
        and cur_plan_step.kind == StepKind.WRITE
        and _screen_ready_for_write(screen)
        and state.steps
        and state.steps[-1].action.action in {ActionType.TAP, ActionType.OPEN_APP}
    ):
        state.clear_delegated_subgoal()

    return cur_plan_step


def _try_anchor_shortcut(
    *,
    agent: HarmonyMobileJevAgent,
    state: LoopState,
    screen: NormalizedScreen,
    cur_plan_step: PlanStep | None,
    cur_dead_ends: set[int],
    step_num: int,
) -> AgentAction | None:
    """Execute a verified multi-run AnchorMemory shortcut without LLM or Jev latency."""
    on_launcher = screen.foreground_bundle in agent.LAUNCHER_BUNDLES
    if state.manager_owned and not state.delegation.active:
        return None
    if (
        on_launcher
        or agent.brain not in {"hybrid", "jev", "ocr_hybrid"}
        or state.lease.is_active()
        or state.needs_manager_reassess
        or state.plan_step_jev_delegated_id is not None
    ):
        return None
    if state.needs_manager_init and step_num > 1:
        return None
    if cur_plan_step is not None and cur_plan_step.kind != StepKind.NAVIGATE:
        return None
    if state.steps and state.steps[-1].action.source == "anchor" and state.steps[-1].foreground_bundle == screen.foreground_bundle:
        return None

    intent_query = (
        state.delegation.subgoal
        if (state.manager_owned and state.delegation.active and state.delegation.subgoal)
        else (
            state.nav_subgoal_text
            if (cur_plan_step is not None and state.nav_subgoal_step_id == cur_plan_step.id and state.nav_subgoal_ttl > 0 and state.nav_subgoal_text)
            else (cur_plan_step.intent if cur_plan_step is not None else (state.active_subgoal or state.goal))
        )
    )
    excl = state.ineffective_by_fp.get(screen.fingerprint, set()) | cur_dead_ends
    cur_sig = compute_page_signature(screen)
    matches = agent.anchor_memory.match_screen(
        screen,
        intent=intent_query,
        excluded_indices=excl,
    )
    for m in matches:
        if not m.direct_shortcut or m.element.editable:
            continue
        if (cur_sig, m.element.index) in state.anchor_blocked_sigs:
            continue
        return AgentAction(
            action=ActionType.TAP,
            target_index=m.element.index,
            confidence=1.0,
            source="anchor",
            note=f"AnchorMemory shortcut ({m.entry.success_count}x): {m.entry.text_hint or m.entry.element_id}",
        )
    return None


def _record_step_bookkeeping(
    agent: HarmonyMobileJevAgent,
    state: LoopState,
    *,
    screen: NormalizedScreen,
    action: AgentAction,
    cur_plan_step: PlanStep | None,
) -> None:
    """Update anchor learning, visited targets, and LLM-override dead-end memory."""
    if state.commit_anchor_candidate is not None:
        c_scr, c_intent, c_el, c_src = state.commit_anchor_candidate
        state.commit_anchor_candidate = None
        if action.action in {ActionType.BACK, ActionType.HOME}:
            if c_src == "anchor":
                agent.anchor_memory.record_outcome(
                    screen=c_scr, intent=c_intent, element=c_el, succeeded=False
                )
        else:
            agent.anchor_memory.record_outcome(
                screen=c_scr, intent=c_intent, element=c_el, succeeded=True
            )

    if action.action == ActionType.TAP and action.target_index is not None:
        el = screen.find_by_index(action.target_index)
        is_tab_el = False
        if el:
            state.visited_targets.append(el.to_brief_label())
            raw_id = (el.element_id or "").strip()
            stable_id = "" if _is_synthetic_element_id(raw_id) else raw_id
            stable_key = (stable_id or el.text or el.description or "").strip()
            state.last_tapped_key = stable_key or raw_id
            state.last_tapped_coords = el.bounds.center
            state.recent_tap_records.append(
                (
                    len(state.steps) + 1,
                    action.source,
                    screen.foreground_bundle,
                    len(screen.elements),
                    el.bounds.center,
                    stable_key,
                    action.target_index,
                )
            )
            if len(state.recent_tap_records) > 16:
                state.recent_tap_records = state.recent_tap_records[-16:]
            is_tab_el = screen.is_horizontal_tab_like(el)
            if (
                not el.editable
                and screen.foreground_bundle not in agent.LAUNCHER_BUNDLES
                and (cur_plan_step is None or cur_plan_step.kind != StepKind.LOOP)
                and action.source in {"llm", "anchor", "jev"}
            ):
                learn_intent = (
                    state.delegation.subgoal
                    if (state.manager_owned and state.delegation.active and state.delegation.subgoal)
                    else (
                        (state.nav_subgoal_text or cur_plan_step.intent)
                        if cur_plan_step is not None
                        else (state.active_subgoal or state.goal)
                    )
                )
                state.pending_anchor_tap = (screen, learn_intent, el, action.source)
        else:
            state.last_tapped_key = ""
            state.last_tapped_coords = None
        state.step_target_keys.append(state.last_tapped_key)
        if action.source in {"jev", "planner"} and (
            cur_plan_step is None or cur_plan_step.kind != StepKind.LOOP
        ):
            state.recent_jev_taps.append(
                (
                    cur_plan_step.id if cur_plan_step is not None else None,
                    screen.foreground_bundle,
                    action.target_index,
                    state.last_tapped_key,
                    is_tab_el,
                )
            )
    else:
        state.last_tapped_key = ""
        state.last_tapped_coords = action.tap_xy
        tap_key = f"@{action.tap_xy[0]},{action.tap_xy[1]}" if action.tap_xy is not None else ""
        state.step_target_keys.append(action.bundle_name or tap_key)

    if (
        action.action != ActionType.WAIT
        and screen.foreground_bundle not in agent.LAUNCHER_BUNDLES
    ):
        goal_lbl = (
            cur_plan_step.intent
            if cur_plan_step is not None
            else (state.active_subgoal or state.goal)
        )[:32]
        state.recent_page_goals.append(
            (
                compute_page_signature(screen),
                cur_plan_step.id if cur_plan_step is not None else None,
                goal_lbl,
            )
        )
        if len(state.recent_page_goals) > 20:
            state.recent_page_goals = state.recent_page_goals[-20:]

    if (
        action.source == "llm"
        and state.steps
        and state.steps[-1].action.source == "jev"
        and state.steps[-1].action.action == ActionType.TAP
        and state.steps[-1].action.target_index is not None
        and (
            action.action != ActionType.TAP
            or action.target_index != state.steps[-1].action.target_index
        )
        and (cur_plan_step is None or cur_plan_step.kind != StepKind.LOOP)
    ):
        prev_tap = state.steps[-1]
        last_same = next(
            (t for t in reversed(state.recent_jev_taps) if t[2] == prev_tap.action.target_index),
            None,
        )
        if last_same is not None:
            state.recent_jev_taps.append(last_same)
            if last_same[4] and last_same[3]:
                state.dead_end_keys_by_bundle.setdefault(last_same[1], set()).add(last_same[3])


def run_goal_loop(
    agent: HarmonyMobileJevAgent,
    *,
    goal: str,
    start_bundle: str | None = None,
    wait_sec: float | None = None,
    initial_memory: list[str] | None = None,
    session_summary: str = "",
) -> RunResult:
    """Execute natural-language goal automation with Plan-and-Execute Dual-System coordination."""
    state = _init_loop_state(
        agent,
        goal=goal,
        start_bundle=start_bundle,
        initial_memory=initial_memory,
        session_summary=session_summary,
    )
    success = False
    stop_reason = "max_steps_reached"

    if agent.trace_dir is not None:
        agent.trace_dir.mkdir(parents=True, exist_ok=True)
        (agent.trace_dir / "trace.jsonl").write_text("", encoding="utf-8")

    for step_num in range(1, agent.max_steps + 1):
        screen, shot_path, obs_ms = _observe_step_screen(agent, step_num)
        state.visited_fps.add(screen.fingerprint)
        state.nav_guard.observe(screen)

        cur_dead_ends = _update_step_streaks_and_dead_ends(state, screen, agent=agent)
        agent._emit("step_start", step=step_num, max_steps=agent.max_steps, screen=screen)
        if screen.sanitizer_alerts:
            agent._emit("sanitizer_alert", step=step_num, alerts=screen.sanitizer_alerts)

        cur_plan_step = _resolve_active_plan_step(agent, state, step_num, screen)
        step_wait_sec = (
            cur_plan_step.wait_sec
            if (cur_plan_step is not None and cur_plan_step.wait_sec is not None)
            else wait_sec
        )
        agent._active_goal_wait_sec = step_wait_sec

        jev_in_tok = 0
        llm_in_tok = 0
        llm_out_tok = 0
        decide_ms = 0.0
        server_decide_ms: float | None = None

        if (
            cur_plan_step is not None
            and cur_plan_step.kind == StepKind.LAUNCH
            and cur_plan_step.target_app
            and not state.lease.is_active()
        ):
            action = AgentAction(
                action=ActionType.OPEN_APP,
                bundle_name=cur_plan_step.target_app,
                confidence=1.0,
                source="planner",
                note=f"Plan step #{cur_plan_step.id}: {cur_plan_step.intent}",
            )
            state.plan.advance_current(f"Launched {cur_plan_step.target_app}")
            agent._emit(
                "plan_step_done",
                step=step_num,
                step_id=cur_plan_step.id,
                intent=cur_plan_step.intent,
                result=cur_plan_step.result,
            )
        elif (
            anchor_act := _try_anchor_shortcut(
                agent=agent,
                state=state,
                screen=screen,
                cur_plan_step=cur_plan_step,
                cur_dead_ends=cur_dead_ends,
                step_num=step_num,
            )
        ) is not None:
            action = anchor_act
            if cur_plan_step is not None:
                cur_plan_step.attempts += 1
        elif agent.brain == "grid_vlm":
            assert shot_path is not None
            action, llm_dec = agent._decide_with_grid_vlm(
                mode="goal", goal=goal, screen=screen, steps=state.steps, grid_shot_path=shot_path
            )
            llm_in_tok, llm_out_tok = llm_dec.input_tokens, llm_dec.output_tokens
            decide_ms, server_decide_ms = llm_dec.latency_ms, llm_dec.server_latency_ms
        elif agent.brain == "llm":
            need_vis = agent.allow_ondemand_screenshots and (
                screen.needs_visual_fallback or state.unchanged_streak >= 2
            )
            if need_vis and not shot_path:
                shot_path = agent._capture_ondemand_screenshot(step_num)
            action, llm_dec = agent._decide_with_llm(
                mode="goal",
                goal=goal,
                screen=screen,
                steps=state.steps,
                installed_apps=state.installed_apps,
                shot_path=shot_path,
                working_memory=state.memory,
                force_vision=need_vis,
                role="executor",
                expected_app_bundles=state.expected_app_bundles,
                session_summary=state.session_summary,
            )
            llm_in_tok, llm_out_tok = llm_dec.input_tokens, llm_dec.output_tokens
            decide_ms, server_decide_ms = llm_dec.latency_ms, llm_dec.server_latency_ms
        elif agent.brain == "hybrid" and agent.llm is not None and should_route_direct_to_llm(
            plan=state.plan,
            cur_plan_step=cur_plan_step,
            lease=state.lease,
            multi_phase_legacy=state.multi_phase_legacy,
            active_subgoal=state.active_subgoal,
            subgoal_steps=state.subgoal_steps,
            step_num=step_num,
            steps=state.steps,
            screen=screen,
            plan_step_jev_delegated_id=state.plan_step_jev_delegated_id,
            needs_manager_init=state.needs_manager_init,
            needs_manager_reassess=state.needs_manager_reassess,
            dynamic_manager=state.dynamic_manager,
            nav_subgoal_ttl=state.nav_subgoal_ttl,
            manager_owned=state.manager_owned,
            delegation=state.delegation,
        ):
            try:
                action, llm_in_tok, llm_out_tok, decide_ms, server_decide_ms = run_direct_llm_step(
                    agent=agent,
                    state=state,
                    step_num=step_num,
                    screen=screen,
                    shot_path=shot_path,
                    cur_plan_step=cur_plan_step,
                    cur_dead_ends=cur_dead_ends,
                )
            except LLMClientError as exc:
                if agent.jev is None:
                    raise
                agent._emit("llm_direct_failover", step=step_num, error=str(exc)[:140])
                state.needs_manager_init = False
                state.needs_manager_reassess = False
                state.lease.on_jev_step()
                action, jev_in_tok, llm_in_tok, llm_out_tok, decide_ms, server_decide_ms = run_jev_step(
                    agent=agent,
                    state=state,
                    step_num=step_num,
                    screen=screen,
                    shot_path=shot_path,
                    cur_plan_step=cur_plan_step,
                    cur_dead_ends=cur_dead_ends,
                    step_wait_sec=step_wait_sec,
                )
        else:
            action, jev_in_tok, llm_in_tok, llm_out_tok, decide_ms, server_decide_ms = run_jev_step(
                agent=agent,
                state=state,
                step_num=step_num,
                screen=screen,
                shot_path=shot_path,
                cur_plan_step=cur_plan_step,
                cur_dead_ends=cur_dead_ends,
                step_wait_sec=step_wait_sec,
            )

        if state.nav_guard.would_exit_expected_app(
            action, screen, expected_app_bundles=state.expected_app_bundles
        ):
            agent._emit(
                "guard_blocked",
                step=step_num,
                reason=f"Blocked BACK at root of {screen.foreground_bundle} (converted to SCROLL_UP)",
            )
            action = AgentAction(
                action=ActionType.SCROLL_UP,
                confidence=1.0,
                source="guard",
                note=f"NavigationGuard blocked root BACK on {screen.foreground_bundle}",
            )

        if action.action == ActionType.DONE:
            unvisited_apps = find_unvisited_expected_bundles(state, screen)
            if unvisited_apps:
                next_app = unvisited_apps[0]
                agent._emit(
                    "guard_blocked",
                    step=step_num,
                    reason=f"Blocked premature DONE: required goal app {next_app} has 0 visited steps",
                )
                action = AgentAction(
                    action=ActionType.OPEN_APP,
                    bundle_name=next_app,
                    confidence=1.0,
                    source="guard",
                    note=f"Blocked premature DONE; opening unvisited required app {next_app}",
                )
                state.needs_manager_reassess = bool(state.plan.planned_by_llm or state.dynamic_manager)

        _sanitize_open_app_action(agent, state, action, current_bundle=screen.foreground_bundle)
        _record_step_bookkeeping(agent, state, screen=screen, action=action, cur_plan_step=cur_plan_step)

        state.total_jev_tokens += jev_in_tok
        state.total_llm_tokens += llm_in_tok + llm_out_tok
        state.nav_guard.record_action(action)
        step_trace = agent._execute_and_record_step(
            steps=state.steps,
            step_num=step_num,
            screen=screen,
            action=action,
            obs_ms=obs_ms,
            decide_ms=decide_ms,
            server_decide_ms=server_decide_ms,
            jev_in_tok=jev_in_tok,
            llm_in_tok=llm_in_tok,
            llm_out_tok=llm_out_tok,
            shot_path=shot_path,
        )
        if not step_trace.executed and action.action == ActionType.OPEN_APP and action.bundle_name:
            state.failed_bundles.add(action.bundle_name)
        if (
            step_trace.executed
            and cur_plan_step is not None
            and cur_plan_step.kind == StepKind.WRITE
            and action.action in {ActionType.TYPE_TEXT, ActionType.PRESS_ENTER}
        ):
            state.typed_in_step_ids.add(cur_plan_step.id)
        if (
            step_trace.executed
            and action.action == ActionType.OPEN_APP
            and action.bundle_name
            and (
                action.source == "planner"
                or _should_whitelist_opened_bundle(agent, state, action.bundle_name)
            )
        ):
            state.expected_app_bundles.add(action.bundle_name)

        if advance_post_execution_plan(
            agent=agent,
            state=state,
            step_num=step_num,
            screen=screen,
            action=action,
            cur_plan_step=cur_plan_step,
        ):
            success = True
            stop_reason = "goal_completed"
            break

        if agent.step_delay_sec > 0:
            launched_app = action.action == ActionType.OPEN_APP or (
                screen.foreground_bundle in agent.LAUNCHER_BUNDLES and action.action == ActionType.TAP
            )
            time.sleep(max(agent.step_delay_sec, 1.2) if launched_app else agent.step_delay_sec)

    avg_d, avg_srv = _compute_avg_latencies(state.steps)
    result = RunResult(
        mode="goal",
        brain=agent.brain,
        goal=goal,
        success=success,
        stop_reason=stop_reason,
        steps=state.steps,
        visited_screens=len(state.visited_fps),
        total_input_tokens=state.total_jev_tokens,
        total_llm_tokens=state.total_llm_tokens,
        avg_decide_ms=avg_d,
        avg_server_decide_ms=avg_srv,
        plan_events=list(state.plan_events),
        final_plan=state.plan.to_compact_list() if state.plan.planned_by_llm else [],
        memory_snapshot=state.memory.snapshot(),
    )
    if agent.trace_dir is not None:
        write_run_artifacts(result, agent.trace_dir)
    return result


# Backward-compatible aliases
_should_route_direct_to_llm = should_route_direct_to_llm
_emit_direct_llm_reason = emit_direct_llm_reason
