"""System One (Jev) step executor with threshold-free Pre-Gate & Post-Gate escalation."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..cognition.criteria import (
    _expand_nav_concepts,
    build_app_criteria,
    build_interactive_criteria,
    is_top_search_candidate,
    select_focused_max_items,
)
from ..cognition.jev_client import JevClientError, make_choice
from ..cognition.llm_client import LLMClientError
from ..cognition.planner import PlanStep, StepKind
from ..cognition.router import ProgressWatchdog
from ..core.intent import (
    extract_explicit_launch_app_names,
    extract_goal_terms,
    extract_input_text_from_goal,
    resolve_target_app_bundle,
)
from ..core.models import ActionType, AgentAction, NormalizedScreen
from ..perception.grid_overlay import draw_grid_overlay
from .loop_state import (
    LoopState,
    _fast_exit_no_vision_blind_screen,
    _find_unique_top_search_focus_action,
    _record_plan_event,
    _requires_system_two_capability,
    _screen_has_non_search_target,
    _screen_matches_completion_cues,
    _screen_ready_for_write,
    detect_active_macro_loop,
    find_unvisited_expected_bundles,
)
from .plan_manager import apply_llm_post_step

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent

_ESCAPE_GOAL_KWS = ("返回", "退出", "关闭", "取消", "back", "close", "dismiss", "cancel")
_OVERLAY_KWS = ("粘贴", "历史", "建议", "猜你想搜", "清空", "取消")
_SUBMIT_BTN_TEXTS = {"搜索", "search", "提交", "submit", "发送", "send"}
_GENERIC_DELEGATION_VERBS = frozenset({
    "点击", "打开", "进入", "选择", "查看", "找到", "切换", "设置", "页面", "界面",
    "按钮", "列表", "选项", "确认", "完成", "继续", "确定", "返回", "搜索", "输入",
    "tap", "open", "enter", "select", "click", "find", "switch", "page", "button",
})
_ORDINAL_OR_SCROLL_RE = (
    "第1", "第2", "第3", "第一", "第二", "第三", "下滑", "上滑", "滚动", "翻页",
    "返回", "关闭", "退出", "取消", "scroll", "swipe", "back", "close",
)


_NAV_PICKER_ACTION_WORDS = (
    "确定", "确认", "完成", "下一步", "更多", "全部", "国际", "港澳台", "海外", "国内",
    "done", "confirm", "more", "all",
)
_SEARCH_INTENT_KWS = ("搜索", "检索", "查找", "输入", "搜", "search", "type", "find", "query")


def _is_ungrounded_delegated_tap(
    effective_goal: str,
    picked_el: Any,
    screen: NormalizedScreen | None = None,
    *,
    interactive_count: int,
    anchor_idxs: set[int],
    submit_pending: bool,
    need_input: bool,
    step_done_when: str = "",
    step_input_text: str | None = None,
    allow_empty_label: bool = True,
    min_interactive: int = 20,
) -> bool:
    """Return True when Jev picks a blind/unaligned concrete TAP on a dense screen."""
    if picked_el is None or interactive_count < min_interactive or submit_pending or need_input:
        return False
    if picked_el.index in anchor_idxs or picked_el.editable:
        return False
    if screen is not None and is_top_search_candidate(picked_el, screen):
        return False
    goal_low = (effective_goal or "").lower()
    if any(k in goal_low for k in _ORDINAL_OR_SCROLL_RE):
        return False
    raw_lbl = f"{picked_el.text} {picked_el.description}".strip().lower()
    if not raw_lbl:
        return allow_empty_label
    if not allow_empty_label and any(w in raw_lbl for w in _NAV_PICKER_ACTION_WORDS):
        return False
    cue_source = " ".join(p for p in (effective_goal, step_done_when, step_input_text or "") if p)
    raw_terms = extract_goal_terms(cue_source)
    distinctive = {
        t.lower()
        for t in raw_terms
        if len(t) >= 2 and t.lower() not in _GENERIC_DELEGATION_VERBS
    }
    if not distinctive:
        return False
    expanded = _expand_nav_concepts(cue_source, distinctive)
    full_lbl = f"{raw_lbl} {picked_el.element_id}".lower()
    # Any semantic concept overlap or literal goal-term match counts as grounded
    if any(t in full_lbl for t in expanded):
        return False
    if any(t.lower() in full_lbl for t in raw_terms if len(t) >= 2):
        return False
    return True


def _resolve_step_intent(
    state: LoopState,
    cur_plan_step: PlanStep | None,
    screen: NormalizedScreen | None = None,
) -> tuple[str, str, str | None, bool, bool]:
    """Unify delegated PlanStep / nav_subgoal / dynamic subgoal into active step intent."""
    def _nav_search_binding(intent_text: str) -> str | None:
        if not any(kw in (intent_text or "").lower() for kw in _SEARCH_INTENT_KWS):
            return None
        bound = state.memory.resolve_text_binding(intent_text)
        if not bound:
            return None
        if screen is not None and _screen_has_non_search_target(screen, bound):
            return None
        if any(
            st.action.action == ActionType.TYPE_TEXT and st.action.text == bound
            for st in state.steps[-3:]
        ):
            return None
        return bound

    if state.manager_owned and state.delegation.active:
        effective_goal = state.delegation.subgoal
        step_done_when = state.delegation.done_when or (
            cur_plan_step.done_when if cur_plan_step is not None else ""
        )
        if cur_plan_step is not None:
            cur_plan_step.attempts += 1
        step_input_text = (
            cur_plan_step.input_text
            if (cur_plan_step is not None and cur_plan_step.input_text)
            else (
                state.memory.resolve_text_binding(effective_goal)
                or extract_input_text_from_goal(effective_goal)
            )
        )
        if (
            step_input_text
            and screen is not None
            and (cur_plan_step is None or cur_plan_step.kind == StepKind.NAVIGATE)
            and _screen_has_non_search_target(screen, step_input_text)
        ):
            step_input_text = None
        return effective_goal, step_done_when, step_input_text, True, True
    is_delegated_jev = bool(
        cur_plan_step is not None
        and state.plan_step_jev_delegated_id is not None
        and state.plan_step_jev_delegated_id == cur_plan_step.id
    )
    has_nav_subgoal = bool(
        cur_plan_step is not None
        and not is_delegated_jev
        and state.nav_subgoal_step_id == cur_plan_step.id
        and state.nav_subgoal_ttl > 0
        and state.nav_subgoal_text
    )
    step_done_when = ""
    if cur_plan_step is not None:
        if is_delegated_jev and state.plan_step_jev_subgoal:
            effective_goal = state.plan_step_jev_subgoal
            step_done_when = state.plan_step_jev_done_when or cur_plan_step.done_when
        elif has_nav_subgoal:
            effective_goal = state.nav_subgoal_text
            step_done_when = state.nav_done_when or cur_plan_step.done_when
            state.nav_subgoal_ttl -= 1
        else:
            effective_goal = cur_plan_step.intent
            step_done_when = cur_plan_step.done_when
        cur_plan_step.attempts += 1
        if is_delegated_jev:
            state.plan_step_jev_turns += 1
        step_input_text = cur_plan_step.input_text
        if not step_input_text and cur_plan_step.kind in {StepKind.INPUT, StepKind.WRITE}:
            step_input_text = state.memory.resolve_text_binding(effective_goal)
        elif not step_input_text and cur_plan_step.kind == StepKind.NAVIGATE:
            step_input_text = _nav_search_binding(effective_goal)
    else:
        effective_goal = state.active_subgoal or state.goal
        step_done_when = state.nav_done_when if state.active_subgoal else ""
        state.subgoal_steps += 1
        step_input_text = state.memory.resolve_text_binding(effective_goal) or (
            extract_input_text_from_goal(state.active_subgoal)
            if state.active_subgoal
            else state.desired_input_text
        )
        if (
            step_input_text
            and screen is not None
            and _screen_has_non_search_target(screen, step_input_text)
        ):
            step_input_text = None
    return effective_goal, step_done_when, step_input_text, is_delegated_jev, has_nav_subgoal


def _has_strong_text_match(
    interactive_criteria: dict[str, str],
    criteria_goal: str,
    plan_subject: str,
    *,
    submit_pending: bool,
) -> bool:
    """Return True when candidate list or scroll/browse intent is clear enough for Jev."""
    if submit_pending or len(interactive_criteria) <= 6:
        return True
    goal_low = (criteria_goal or "").lower()
    if any(k in goal_low for k in ("下滑", "上滑", "滚动", "翻页", "浏览", "scroll", "swipe")):
        return True
    terms = {t.lower() for t in extract_goal_terms(criteria_goal) if len(t) >= 2}
    if plan_subject and len(plan_subject.strip()) >= 2:
        terms.add(plan_subject.strip().lower())
    if not terms:
        return True
    for desc in interactive_criteria.values():
        low = desc.lower()
        if any(t in low for t in terms):
            return True
    return False


def _detect_need_app_launch_reason(
    agent: HarmonyMobileJevAgent,
    state: LoopState,
    screen: NormalizedScreen,
    *,
    on_launcher: bool,
    focused_goal: str,
) -> str | None:
    if (
        state.steps
        and state.steps[-1].action.action == ActionType.OPEN_APP
        and not state.steps[-1].executed
    ):
        return "need_app_launch(prev_open_app_failed)"
    if (
        not on_launcher
        and screen.foreground_bundle not in {"visual_ocr", "visual_only"}
        and state.installed_apps
        and focused_goal
        and any(
            k in focused_goal.lower()
            for k in ("打开", "启动", "切换到", "回到", "open", "launch", "switch")
        )
    ):
        for app_q in extract_explicit_launch_app_names(focused_goal, first_clause_only=True):
            target_b = resolve_target_app_bundle(
                agent.driver,
                app_q,
                state.installed_apps,
                allow_device_scan=False,
            )
            if target_b and target_b != screen.foreground_bundle:
                return f"need_app_launch({target_b})"
    return None


def _escalate_to_llm(
    *,
    agent: HarmonyMobileJevAgent,
    state: LoopState,
    step_num: int,
    screen: NormalizedScreen,
    shot_path: str | None,
    cur_plan_step: PlanStep | None,
    cur_dead_ends: set[int],
    editable_els: list[Any],
    need_input: bool,
    need_search_bar: bool,
    step_input_text: str | None,
    step_budget_exceeded: bool,
    escalate_reasons: list[str],
    request_vision: bool,
    pre_escalated: bool,
    jev_blocked: bool,
    jev_failover_err: str | None,
    chosen_act: ActionType,
    target_idx: int | None,
    bundle_name: str | None,
) -> tuple[AgentAction, int, int, float, float | None]:
    """Invoke System Two (LLM or grid VLM) when Pre-Gate or Post-Gate triggers."""
    assert agent.llm is not None
    agent._emit(
        "escalating",
        step=step_num,
        reasons=escalate_reasons,
        jev_action="SKIP" if pre_escalated else ("BLOCKED" if jev_blocked else chosen_act.value),
        jev_conf=0.0 if pre_escalated else 1.0,
    )
    eff_vision = bool(request_vision and agent.allow_ondemand_screenshots)
    if eff_vision and not shot_path:
        shot_path = agent._capture_ondemand_screenshot(step_num)
    hint_parts = list(escalate_reasons)
    if jev_failover_err is None and not pre_escalated and not jev_blocked:
        hint_parts.append(
            f"jev_candidate={chosen_act.value}(idx={target_idx},bundle={bundle_name})"
        )
    if any(r.startswith("macro_loop(") for r in escalate_reasons):
        hint_parts.append(
            "MACRO_LOOP_BREAKER: same screen+step repeated >=3x in 12 steps across popups/LLM; "
            "first verify Completion-First (DONE if satisfied), otherwise take a DIFFERENT UI path!"
        )
    if need_search_bar and step_input_text:
        hint_parts.append(f"goal_requires_search_text={step_input_text!r}")
    if cur_dead_ends:
        hint_parts.append(f"avoid_backtracked_indices={sorted(cur_dead_ends)}")
    unvisited_apps = find_unvisited_expected_bundles(state, screen)
    if unvisited_apps:
        hint_parts.append(f"unvisited_required_apps={unvisited_apps} (do NOT emit DONE until visited)")
    hybrid_hint_str = "; ".join(hint_parts)

    learned_already = False
    if agent.brain == "ocr_hybrid" and shot_path:
        base_dir = agent.trace_dir or Path("traces") / "ocr_tmp"
        grid_shot = base_dir / "screenshots" / f"step_{step_num:02d}_grid.jpg"
        draw_grid_overlay(
            Path(shot_path), grid_shot, cols=agent.grid_cols, rows=agent.grid_rows
        )
        action, llm_dec = agent._decide_with_grid_vlm(
            mode="goal",
            goal=state.goal,
            screen=screen,
            steps=state.steps,
            grid_shot_path=str(grid_shot),
        )
        action.note = f"[{'|'.join(escalate_reasons)}] {action.note}".strip()
        learned_already = True
    else:
        is_cognitive_step = (
            cur_plan_step is not None
            and cur_plan_step.kind in {StepKind.EXTRACT, StepKind.WRITE}
        )
        esc_role = (
            "manager"
            if (step_budget_exceeded or is_cognitive_step or state.dynamic_manager)
            else "executor"
        )
        action, llm_dec = agent._decide_with_llm(
            mode="goal",
            goal=state.goal,
            screen=screen,
            steps=state.steps,
            installed_apps=state.installed_apps,
            shot_path=shot_path,
            hybrid_hint=hybrid_hint_str,
            working_memory=state.memory,
            plan_steps=state.plan.to_compact_list() if state.plan.planned_by_llm else None,
            force_vision=eff_vision,
            role=esc_role,
            expected_app_bundles=state.expected_app_bundles,
            session_summary=state.session_summary,
        )
    if (
        action.action == ActionType.TAP
        and need_input
        and len(editable_els) == 1
        and action.target_index is not None
    ):
        picked_llm = screen.find_by_index(action.target_index)
        if picked_llm is not None and picked_llm.editable:
            action.action = ActionType.TYPE_TEXT
            action.text = step_input_text

    llm_in_tok, llm_out_tok, llm_ms, llm_srv_ms = apply_llm_post_step(
        agent=agent,
        state=state,
        step_num=step_num,
        screen=screen,
        action=action,
        llm_dec=llm_dec,
        cur_plan_step=cur_plan_step,
        step_budget_exceeded=step_budget_exceeded,
        learned_already=learned_already,
    )
    if (
        any(r.startswith("app_drift(") for r in escalate_reasons)
        and action.action not in {ActionType.OPEN_APP, ActionType.BACK, ActionType.HOME}
        and screen.foreground_bundle
        and screen.foreground_bundle not in agent.LAUNCHER_BUNDLES
    ):
        state.confirmed_non_drift_bundles.add(screen.foreground_bundle)
    return action, llm_in_tok, llm_out_tok, llm_ms, llm_srv_ms


def run_jev_step(
    *,
    agent: HarmonyMobileJevAgent,
    state: LoopState,
    step_num: int,
    screen: NormalizedScreen,
    shot_path: str | None,
    cur_plan_step: PlanStep | None,
    cur_dead_ends: set[int],
    step_wait_sec: float | None,
) -> tuple[AgentAction, int, int, int, float, float | None]:
    """Execute Path D: System One (Jev) primary execution with threshold-free Pre/Post Gates."""
    assert agent.jev is not None
    effective_goal, step_done_when, step_input_text, is_delegated_jev, has_nav_subgoal = (
        _resolve_step_intent(state, cur_plan_step, screen=screen)
    )
    in_loop_step = cur_plan_step is not None and cur_plan_step.kind == StepKind.LOOP
    on_launcher = screen.foreground_bundle in agent.LAUNCHER_BUNDLES
    warning = agent._unchanged_screen_warning(state.steps, screen)

    already_typed = bool(
        step_input_text
        and any(step_input_text in (el.text or "") for el in screen.elements if el.editable)
    )
    need_input_raw = bool(step_input_text and not already_typed)
    excl_res = ProgressWatchdog.compute_excluded_targets(
        screen,
        steps=state.steps,
        base_excluded=state.ineffective_by_fp.get(screen.fingerprint, set()) | cur_dead_ends,
        recent_jev_taps=state.recent_jev_taps,
        last_tapped_key=state.last_tapped_key,
        last_tapped_coords=state.last_tapped_coords,
        need_input_raw=need_input_raw,
        in_loop_step=in_loop_step,
        recent_tap_records=state.recent_tap_records,
    )
    excluded_idxs = excl_res.excluded_idxs
    editable_els = [el for el in screen.elements if el.editable and el.index not in excluded_idxs]
    need_input = bool(step_input_text and editable_els and not already_typed)
    need_search_bar = bool(step_input_text and not already_typed)

    pre_write_nav = bool(
        cur_plan_step is not None
        and cur_plan_step.kind == StepKind.WRITE
        and not _screen_ready_for_write(screen)
        and cur_plan_step.id not in state.typed_in_step_ids
    )
    is_search_write_intent = bool(
        pre_write_nav
        and cur_plan_step is not None
        and any(kw in cur_plan_step.intent.lower() for kw in ("搜索", "检索", "查找", "search"))
    )
    in_unexpected_app_drift = agent.router.is_unexpected_app_drift(
        screen,
        expected_app_bundles=state.expected_app_bundles,
        confirmed_non_drift_bundles=state.confirmed_non_drift_bundles,
        launcher_bundles=agent.LAUNCHER_BUNDLES,
    )

    det_focus_action = (
        None
        if (
            in_unexpected_app_drift
            and agent.brain in {"hybrid", "ocr_hybrid"}
            and agent.llm is not None
        )
        else _find_unique_top_search_focus_action(
            state=state,
            screen=screen,
            cur_plan_step=cur_plan_step,
            on_launcher=on_launcher,
            excluded_idxs=excluded_idxs,
            editable_els=editable_els,
            already_typed=already_typed,
            nav_search_text=(
                step_input_text
                if (
                    need_search_bar
                    and (
                        (cur_plan_step is not None and cur_plan_step.kind == StepKind.NAVIGATE)
                        or bool(state.active_subgoal)
                    )
                    and any(kw in (effective_goal or "").lower() for kw in _SEARCH_INTENT_KWS)
                )
                else None
            ),
        )
    )
    if det_focus_action is not None:
        return det_focus_action, 0, 0, 0, 0.0, None

    plan_subject = (
        step_input_text
        or next((s.input_text for s in state.plan.steps if s.input_text), "")
        or (state.desired_input_text or "")
    )
    filled_editables = {
        el.index
        for el in screen.elements
        if plan_subject
        and plan_subject.lower() in f"{el.text} {el.description}".lower()
        and (
            el.editable
            or (
                el.clickable
                and screen.screen_height > 0
                and el.bounds.top <= int(screen.screen_height * 0.24)
                and is_top_search_candidate(el, screen)
            )
        )
    }
    has_top_submit_btn = any(
        el.clickable
        and not el.editable
        and screen.screen_height > 0
        and screen.screen_width > 0
        and el.bounds.top <= int(screen.screen_height * 0.24)
        and el.bounds.width < int(screen.screen_width * 0.25)
        and (el.text or el.description or "").strip().lower() in _SUBMIT_BTN_TEXTS
        for el in screen.elements
    )
    submit_pending = bool(filled_editables and has_top_submit_btn and not need_input)
    if filled_editables and not need_input:
        other_interactive = [
            el for el in screen.elements
            if (el.clickable or el.editable) and el.index not in (excluded_idxs | filled_editables)
        ]
        if other_interactive:
            excluded_idxs = excluded_idxs | filled_editables

    criteria_goal = (
        ("点击搜索栏进入搜索输入页" if is_search_write_intent else "打开输入或编辑页面")
        if pre_write_nav
        else (
            effective_goal
            if (has_nav_subgoal or is_delegated_jev or not plan_subject or plan_subject.lower() in effective_goal.lower())
            else f"{effective_goal} {plan_subject}"
        )
    )

    anchor_matches = agent.anchor_memory.match_screen(
        screen,
        intent=effective_goal,
        excluded_indices=excluded_idxs,
    )
    anchor_idxs = {m.element.index for m in anchor_matches}
    target_budget = select_focused_max_items(
        screen,
        criteria_goal,
        base_max=32,
        anchor_indices=anchor_idxs,
        excluded_indices=excluded_idxs,
        need_input=need_input,
        boost_search_ui=need_search_bar or is_search_write_intent,
        warning=bool(warning),
    )
    interactive_criteria = build_interactive_criteria(
        screen,
        max_items=target_budget,
        goal=criteria_goal,
        visited_targets=state.visited_targets,
        excluded_indices=excluded_idxs,
        boost_search_ui=need_search_bar or is_search_write_intent,
        submit_pending=submit_pending,
        compact=True,
        query_subject=plan_subject,
        anchor_indices=anchor_idxs,
    )
    coord_choice_map: dict[str, tuple[str, int, int]] = {}
    coord_hints = state.memory.get_coord_hints(screen.foreground_bundle)
    if coord_hints and len(interactive_criteria) < target_budget:
        for c_idx, (c_lbl, cx, cy) in enumerate(coord_hints):
            if len(interactive_criteria) >= target_budget:
                break
            ckey = f"xy{c_idx}"
            interactive_criteria[ckey] = f"{c_lbl} @({cx},{cy})"
            coord_choice_map[ckey] = (c_lbl, cx, cy)

    in_expected_app = bool(
        not on_launcher
        and (not state.expected_app_bundles or screen.foreground_bundle in state.expected_app_bundles)
    )
    tap_desc = "Tap"
    if submit_pending:
        tap_desc = "Tap search/submit"
    elif pre_write_nav:
        tap_desc = "Tap search/input bar"
    elif anchor_idxs:
        tap_desc = "Tap target/anchor"
    action_criteria: dict[str, str] = {
        ActionType.TAP.value: tap_desc,
        ActionType.SCROLL_DOWN.value: "Scroll down",
    }
    if not (in_loop_step and state.unchanged_streak == 0):
        action_criteria[ActionType.SCROLL_UP.value] = "Scroll up"
    if need_input and step_input_text:
        action_criteria[ActionType.TYPE_TEXT.value] = f"Type '{step_input_text[:16]}'"
    has_later_plan_steps = (
        state.plan.planned_by_llm
        and cur_plan_step is not None
        and any(s.id > cur_plan_step.id and s.status == "pending" for s in state.plan.steps)
    )
    done_cue_matched = bool(
        not on_launcher
        and not need_input
        and not pre_write_nav
        and not in_loop_step
        and _screen_matches_completion_cues(
            screen,
            done_when=step_done_when,
            goal_subject=plan_subject,
            goal=effective_goal,
        )
    )
    allow_delegated_return = bool(
        is_delegated_jev and (not state.manager_owned or not step_done_when or done_cue_matched)
    )
    is_dynamic_subgoal = bool(
        (state.manager_owned and state.delegation.active and not state.plan.planned_by_llm)
        or (state.dynamic_manager and not state.plan.planned_by_llm and state.active_subgoal)
    )
    delegated_steps_count = (
        state.delegation.steps_used
        if (state.manager_owned and state.delegation.active)
        else state.subgoal_steps
    )
    is_empty_transition_screen = (
        len(screen.elements) <= 2
        and not any(e.clickable or e.editable for e in screen.elements)
    )
    has_real_jev_progress = any(
        s.action.source == "jev" and s.action.action != ActionType.WAIT
        for s in state.steps[-max(1, delegated_steps_count) :]
    )
    allow_dynamic_done = bool(
        is_dynamic_subgoal
        and (
            done_cue_matched
            or (
                not step_done_when
                and delegated_steps_count >= 2
                and has_real_jev_progress
                and not is_empty_transition_screen
            )
        )
    )
    allow_subgoal_done = bool(
        has_later_plan_steps
        and cur_plan_step is not None
        and cur_plan_step.kind == StepKind.NAVIGATE
        and (done_cue_matched or (not step_done_when and cur_plan_step.attempts >= 2))
    )
    if (
        not (step_num == 1 and on_launcher)
        and not (state.multi_phase_legacy and state.active_subgoal)
        and not (is_empty_transition_screen and not done_cue_matched)
        and not (is_dynamic_subgoal and not allow_dynamic_done)
        and not in_loop_step
        and not pre_write_nav
        and (not has_later_plan_steps or allow_subgoal_done or allow_delegated_return)
    ):
        if allow_delegated_return or is_dynamic_subgoal:
            action_criteria[ActionType.DONE.value] = (
                f"Arrived ({step_done_when[:22]}); ask LLM"
                if step_done_when
                else "Arrived; ready for LLM"
            )
        elif allow_subgoal_done:
            action_criteria[ActionType.DONE.value] = (
                f"Done when: {step_done_when[:24]}"
                if step_done_when
                else "Subgoal done; arrived"
            )
        elif done_cue_matched:
            action_criteria[ActionType.DONE.value] = "Done (goal cues visible on screen)"
        elif step_done_when:
            action_criteria[ActionType.DONE.value] = f"Done ({step_done_when[:24]})"
        else:
            action_criteria[ActionType.DONE.value] = "Done"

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
    if not on_launcher:
        at_expected_root = (
            screen.foreground_bundle in state.expected_app_bundles
            and state.nav_guard.is_at_app_root(screen)
        )
        if not at_expected_root and not (in_loop_step and state.unchanged_streak == 0):
            if screen.ime_window_visible and not need_input:
                action_criteria[ActionType.BACK.value] = "Back (close keyboard/IME)"
            elif looks_like_overlay:
                action_criteria[ActionType.BACK.value] = "Back (close popup/keyboard)"
            else:
                action_criteria[ActionType.BACK.value] = "Back"
        if (not in_expected_app or state.unchanged_streak >= 1) and not in_loop_step:
            action_criteria[ActionType.HOME.value] = "Home"
        if step_wait_sec is not None:
            prev_was_scroll = bool(
                state.steps
                and state.steps[-1].action.action in {ActionType.SCROLL_DOWN, ActionType.SCROLL_UP}
            )
            action_criteria[ActionType.WAIT.value] = (
                f"Wait {step_wait_sec:g}s" + (" after scroll" if prev_was_scroll else "")
            )
    if state.installed_apps and on_launcher:
        action_criteria[ActionType.OPEN_APP.value] = "Open app"
    # Always offer explicit BLOCKED escape hatch in hybrid mode (even inside delegated navigation)
    if (
        agent.brain in {"hybrid", "ocr_hybrid"}
        and agent.llm is not None
        and not in_loop_step
    ):
        action_criteria["BLOCKED"] = "Blocked; ask LLM"
    if not interactive_criteria:
        action_criteria.pop(ActionType.TAP.value, None)

    launchable_apps = [b for b in state.installed_apps if b not in agent.LAUNCHER_BUNDLES]
    app_criteria = (
        build_app_criteria(
            launchable_apps,
            effective_goal,
            max_items=4,
            compact=True,
            require_match=True,
        )
        if (launchable_apps and ActionType.OPEN_APP.value in action_criteria)
        else {}
    )
    if not app_criteria:
        action_criteria.pop(ActionType.OPEN_APP.value, None)

    if submit_pending:
        jev_goal_text = f"点击搜索提交查询（{plan_subject[:18]}）"
    elif pre_write_nav:
        jev_goal_text = "点击搜索栏进入搜索输入页" if is_search_write_intent else "打开输入或编辑页面"
    elif has_nav_subgoal or is_delegated_jev:
        jev_goal_text = effective_goal
    else:
        jev_goal_text = (
            effective_goal
            if (not plan_subject or plan_subject.lower() in effective_goal.lower())
            else f"{effective_goal}（主题:{plan_subject[:18]}）"
        )
    if step_done_when and step_done_when.lower() not in jev_goal_text.lower():
        jev_goal_text = f"{jev_goal_text} [完成:{step_done_when[:20]}]"

    repeat_hint = "!" if warning else ""
    action_goal_prompt = jev_goal_text if pre_write_nav else effective_goal
    questions: dict[str, dict[str, Any]] = {
        "action": make_choice(f"Goal: {action_goal_prompt}{repeat_hint}", action_criteria),
    }
    if len(interactive_criteria) >= 2:
        cue_terms = sorted(extract_goal_terms(criteria_goal), key=len, reverse=True)[:2]
        cue_tag = f" (cue: {'/'.join(cue_terms)})" if cue_terms and "/".join(cue_terms) != action_goal_prompt else ""
        mode_tag = ""
        if anchor_idxs:
            mode_tag = " [prefer anchor]"
        elif submit_pending:
            mode_tag = " [submit]"
        elif need_input or need_search_bar or is_search_write_intent:
            mode_tag = " [input/search]"
        questions["target"] = make_choice(
            f"Pick target element{mode_tag}{cue_tag}{repeat_hint}",
            interactive_criteria,
        )
    if len(app_criteria) >= 2:
        questions["app"] = make_choice("Pick app bundle", app_criteria)
    prio_indices = {int(k) for k in interactive_criteria if k.isdigit()}
    has_target_q = "target" in questions
    state_payload: dict[str, Any] = {
        "goal": jev_goal_text[:96],
        "screen": screen.to_jev_state(
            max_elements=6 if has_target_q else 10,
            max_text_len=18,
            priority_indices=None if has_target_q else prio_indices,
            exclude_indices=prio_indices if has_target_q else None,
        ),
    }
    recent_compact = agent._compact_recent_actions_for_jev(
        state.steps,
        limit=2,
        current_fingerprint=screen.fingerprint,
        current_element_count=len(screen.elements),
        current_bundle=screen.foreground_bundle,
    )
    if recent_compact:
        state_payload["recent_actions"] = recent_compact
    if cur_plan_step is not None and cur_plan_step.kind == StepKind.LOOP:
        state_payload["loop_progress"] = f"{cur_plan_step.completed_count}/{cur_plan_step.target_count}"
    mem_for_jev = state.memory.summary_for_jev()
    if mem_for_jev:
        state_payload["working_memory"] = mem_for_jev
    if screen.ime_window_visible:
        state_payload["ui_mode"] = "ime_open"
    elif screen.overlay_window_visible or screen.window_count > 1:
        state_payload["ui_mode"] = "modal_open"
    if done_cue_matched and ActionType.DONE.value in action_criteria:
        cue_txt = step_done_when or plan_subject or "target"
        state_payload["completion_cue"] = f"Visible on screen: {cue_txt[:24]}; choose DONE if satisfied"
    if warning:
        state_payload["last_action_warning"] = warning

    jev_in_tok = 0
    llm_in_tok = 0
    llm_out_tok = 0
    decide_ms = 0.0
    server_decide_ms: float | None = None
    chosen_act = ActionType.WAIT
    conf = 0.0
    target_idx: int | None = None
    tap_xy: tuple[int, int] | None = None
    bundle_name: str | None = None
    typed_text: str | None = None
    jev_failover_err: str | None = None
    jev_blocked = False

    step_budget_exceeded = bool(
        cur_plan_step is not None
        and cur_plan_step.kind != StepKind.LOOP
        and cur_plan_step.attempts >= cur_plan_step.step_budget
    )
    oscillating_loop = ProgressWatchdog.is_oscillating(screen, state.steps, in_loop_step=in_loop_step)
    blind_retreat = _fast_exit_no_vision_blind_screen(
        agent=agent,
        state=state,
        screen=screen,
        on_launcher=on_launcher,
        has_coord_hints=bool(coord_choice_map),
    )
    if blind_retreat is not None:
        return blind_retreat, 0, 0, 0, 0.0, None

    action_history = ProgressWatchdog.build_action_history(
        state.steps, state.step_target_keys, in_loop_step=in_loop_step
    )
    focused_goal = (
        (
            state.plan_step_jev_subgoal
            if (is_delegated_jev and state.plan_step_jev_subgoal)
            else (state.nav_subgoal_text if has_nav_subgoal else cur_plan_step.intent)
        )
        if cur_plan_step is not None
        else state.active_subgoal
    )
    interactive_count = sum(1 for el in screen.elements if el.clickable or el.editable)
    strong_text_match = _has_strong_text_match(
        interactive_criteria,
        criteria_goal,
        plan_subject,
        submit_pending=submit_pending,
    )
    dense_matrix_cells = ProgressWatchdog.count_homogeneous_grid_cells(screen)
    # Allow Jev directly on normal 30-85 element navigable pages (non-matrix); only block >85 extreme clutter
    allow_regular_dense_jev = bool(
        interactive_count <= 85 and dense_matrix_cells < 10 and interactive_criteria
    )
    macro_loop_hit = detect_active_macro_loop(state, screen, cur_plan_step)
    if macro_loop_hit is not None:
        m_cnt, m_sig = macro_loop_hit
        _record_plan_event(agent, state, "macro_loop", step=step_num, count=m_cnt, signature=m_sig)
        state.lease.on_jev_step()

    pre_escalate_reasons: list[str] = []
    pre_request_vision = False
    if agent.brain in {"hybrid", "ocr_hybrid"} and agent.llm is not None:
        pre_dec = agent.router.evaluate_pre_gate(
            screen=screen,
            unchanged_streak=state.unchanged_streak,
            oscillating_loop=oscillating_loop,
            step_budget_exceeded=step_budget_exceeded,
            need_input=need_input,
            has_nav_subgoal=has_nav_subgoal,
            prev_was_jev_tap=bool(
                state.steps
                and state.steps[-1].action.source == "jev"
                and state.steps[-1].action.action == ActionType.TAP
            ),
            in_unexpected_app_drift=in_unexpected_app_drift,
            expected_app_bundles=state.expected_app_bundles,
            need_app_launch_reason=_detect_need_app_launch_reason(
                agent, state, screen, on_launcher=on_launcher, focused_goal=focused_goal
            ),
            allow_ondemand_screenshots=agent.allow_ondemand_screenshots,
            has_coord_hints=bool(coord_choice_map),
            interactive_count=interactive_count,
            has_anchor_hit=bool(anchor_idxs),
            has_strong_text_match=strong_text_match or allow_regular_dense_jev,
            on_launcher=on_launcher,
            in_loop_step=in_loop_step,
            is_delegated_jev=is_delegated_jev,
            action_history=action_history,
            dense_matrix_cells=dense_matrix_cells,
            macro_loop_hit=macro_loop_hit,
            delegated_mode=bool(state.manager_owned and state.delegation.active),
        )
        pre_escalate_reasons = list(pre_dec.reasons)
        pre_request_vision = pre_dec.request_vision
        if state.manager_owned and state.delegation.active and state.delegation.exhausted():
            if "delegation_budget_exhausted" not in pre_escalate_reasons:
                pre_escalate_reasons.append("delegation_budget_exhausted")

    pre_escalated = bool(pre_escalate_reasons)
    if not pre_escalated:
        try:
            jev_resp = agent._call_jev(state_payload, questions, shot_path)
            jev_in_tok = jev_resp.input_tokens
            decide_ms = jev_resp.latency_ms
            server_decide_ms = jev_resp.server_latency_ms

            act_res = jev_resp.choices.get("action")
            jev_blocked = bool(act_res and act_res.choice == "BLOCKED")
            chosen_act = (
                ActionType(act_res.choice)
                if act_res and act_res.choice in ActionType._value2member_map_
                else ActionType.WAIT
            )
            conf = act_res.confidence if act_res else 0.0

            if chosen_act in {ActionType.TAP, ActionType.TYPE_TEXT}:
                if "target" in jev_resp.choices:
                    t_res = jev_resp.choices["target"]
                    if t_res.choice.isdigit():
                        target_idx = int(t_res.choice)
                        conf = min(conf, t_res.confidence)
                    elif t_res.choice in coord_choice_map and chosen_act == ActionType.TAP:
                        _, cx, cy = coord_choice_map[t_res.choice]
                        tap_xy = (cx, cy)
                        conf = min(conf, t_res.confidence)
                elif len(interactive_criteria) == 1:
                    only_key = next(iter(interactive_criteria))
                    if only_key.isdigit():
                        target_idx = int(only_key)
                    elif only_key in coord_choice_map and chosen_act == ActionType.TAP:
                        _, cx, cy = coord_choice_map[only_key]
                        tap_xy = (cx, cy)

                if chosen_act == ActionType.TYPE_TEXT:
                    typed_text = step_input_text
                    picked = screen.find_by_index(target_idx) if target_idx is not None else None
                    if (picked is None or not picked.editable) and editable_els:
                        target_idx = editable_els[0].index
                elif chosen_act == ActionType.TAP and need_input and target_idx is not None:
                    picked = screen.find_by_index(target_idx)
                    if picked is not None and picked.editable and len(editable_els) == 1:
                        chosen_act = ActionType.TYPE_TEXT
                        typed_text = step_input_text
            elif chosen_act == ActionType.OPEN_APP:
                if "app" in jev_resp.choices:
                    bundle_name = jev_resp.choices["app"].choice
                elif len(app_criteria) == 1:
                    bundle_name = next(iter(app_criteria))
        except JevClientError as exc:
            if agent.brain in {"hybrid", "ocr_hybrid"} and agent.llm is not None:
                jev_failover_err = str(exc)[:140]
            else:
                raise

    if pre_escalated:
        escalate_reasons = pre_escalate_reasons
        request_vision = pre_request_vision
    elif jev_failover_err is not None:
        escalate_reasons = [f"jev_failover({jev_failover_err})"]
        request_vision = screen.needs_visual_fallback or state.unchanged_streak >= 2
    elif agent.brain in {"hybrid", "ocr_hybrid"}:
        picked_target_el = screen.find_by_index(target_idx) if target_idx is not None else None
        target_invalid = bool(
            chosen_act in {ActionType.TAP, ActionType.TYPE_TEXT}
            and tap_xy is None
            and (
                picked_target_el is None
                or not (picked_target_el.clickable or picked_target_el.editable)
                or picked_target_el.index in excluded_idxs
            )
        )
        missing_input_text = bool(chosen_act == ActionType.TYPE_TEXT and not typed_text)
        open_app_invalid = bool(
            chosen_act == ActionType.OPEN_APP
            and (not bundle_name or bundle_name in state.failed_bundles)
        )
        subject_needle = (step_input_text or "").strip().lower()
        picked_label_low = (
            f"{picked_target_el.text} {picked_target_el.description}".lower()
            if picked_target_el is not None
            else ""
        )
        tapping_editable_to_focus = bool(
            chosen_act == ActionType.TAP
            and picked_target_el is not None
            and picked_target_el.index not in excluded_idxs
            and (
                picked_target_el.editable
                or (bool(subject_needle) and subject_needle in picked_label_low)
            )
        )
        goal_asks_escape = any(k in (effective_goal or "").lower() for k in _ESCAPE_GOAL_KWS)
        allow_escape = bool(
            state.unchanged_streak >= 1
            or not in_expected_app
            or looks_like_overlay
            or goal_asks_escape
        )
        is_complex_plan_done_check = bool(
            (
                (
                    state.plan.planned_by_llm
                    and (
                        len(state.plan.steps) >= 3
                        or any(s.kind in {StepKind.EXTRACT, StepKind.WRITE} for s in state.plan.steps)
                    )
                )
                or state.multi_phase_legacy
                or state.dynamic_manager
            )
            and not has_later_plan_steps
            and state.final_verify_count < 2
            and not (state.steps and state.steps[-1].action.source == "llm")
        )
        unverified_done = bool(
            chosen_act == ActionType.DONE
            and not is_delegated_jev
            and not is_dynamic_subgoal
            and not allow_subgoal_done
            and not is_complex_plan_done_check
            and bool(step_done_when)
            and not done_cue_matched
        )
        has_concrete_entity_target = bool(
            (state.manager_owned and state.delegation.active)
            or (
                (cur_plan_step is not None or bool(state.active_subgoal))
                and (
                    bool(step_input_text)
                    or bool(step_done_when)
                    or has_nav_subgoal
                    or bool(state.active_subgoal)
                )
                and not in_loop_step
                and not on_launcher
            )
        )
        ungrounded_delegated_tap = bool(
            has_concrete_entity_target
            and chosen_act == ActionType.TAP
            and tap_xy is None
            and not jev_blocked
            and _is_ungrounded_delegated_tap(
                effective_goal,
                picked_target_el,
                screen=screen,
                interactive_count=interactive_count,
                anchor_idxs=anchor_idxs,
                submit_pending=submit_pending,
                need_input=need_input,
                step_done_when=step_done_when,
                step_input_text=step_input_text,
                allow_empty_label=bool(state.manager_owned and state.delegation.active),
                min_interactive=18,
            )
        )
        esc = agent.router.evaluate(
            mode="goal",
            screen=screen,
            chosen_act=chosen_act,
            unchanged_streak=state.unchanged_streak,
            scroll_streak=state.scroll_streak,
            need_input=need_input,
            need_search_bar=need_search_bar,
            has_top_search_candidate=any(is_top_search_candidate(el, screen) for el in screen.elements),
            expected_app_bundles=state.expected_app_bundles,
            confirmed_non_drift_bundles=state.confirmed_non_drift_bundles,
            launcher_bundles=agent.LAUNCHER_BUNDLES,
            action_history=action_history,
            step_budget_exceeded=step_budget_exceeded,
            jev_blocked=jev_blocked,
            target_invalid=target_invalid,
            missing_input_text=missing_input_text,
            open_app_invalid=open_app_invalid,
            tapping_editable_to_focus=tapping_editable_to_focus,
            allow_escape=allow_escape,
            unverified_done=unverified_done,
            ungrounded_delegated_tap=ungrounded_delegated_tap,
        )
        escalate_reasons = list(esc.reasons)
        if coord_choice_map or (
            not agent.allow_ondemand_screenshots
            and any(e.clickable or e.editable for e in screen.elements)
        ):
            escalate_reasons = [r for r in escalate_reasons if r != "visual_fallback"]
        request_vision = esc.request_vision
    else:
        escalate_reasons = []
        request_vision = False

    jev_candidate_action = AgentAction(
        action=chosen_act,
        target_index=target_idx,
        tap_xy=tap_xy,
        text=typed_text,
        bundle_name=bundle_name,
        confidence=conf,
        source="jev",
    )
    if not pre_escalated and state.nav_guard.would_exit_expected_app(
        jev_candidate_action,
        screen,
        expected_app_bundles=state.expected_app_bundles,
    ):
        if agent.brain in {"hybrid", "ocr_hybrid"} and agent.llm is not None:
            escalate_reasons.append("root_back_blocked")
            agent._emit(
                "guard_blocked",
                step=step_num,
                reason=f"Blocked BACK at root of {screen.foreground_bundle} -> escalating to LLM",
            )

    if (
        not escalate_reasons
        and chosen_act == ActionType.DONE
        and state.manager_owned
        and state.delegation.active
        and agent.llm is not None
    ):
        arrived_subgoal = state.delegation.subgoal
        ledger_summary = state.delegation.finish_with_summary("subgoal_arrived")
        _record_plan_event(agent, state, "delegation_ended", step=step_num, reason="subgoal_arrived", ledger=ledger_summary)
        agent._emit(
            "manager_plan",
            step=step_num,
            reason=f"Jev 反馈委派子目标已到达（{arrived_subgoal[:24]}），交回 Manager 检查下一步",
        )
        escalate_reasons.append(
            f"subgoal_arrived({arrived_subgoal[:40]}; inspect updated screen, update memory, and decide next step or DONE)"
        )
        escalate_reasons.append(ledger_summary)
        pre_escalated = True

    if (
        not escalate_reasons
        and chosen_act == ActionType.DONE
        and is_delegated_jev
        and not state.manager_owned
        and cur_plan_step is not None
        and agent.llm is not None
    ):
        state.clear_delegated_subgoal()
        agent._emit(
            "manager_plan",
            step=step_num,
            reason=f"Plan step #{cur_plan_step.id} [{cur_plan_step.kind.value}]: Jev arrived; handing back to LLM",
        )
        escalate_reasons.append(
            f"plan_step(#{cur_plan_step.id} {cur_plan_step.kind.value}: {cur_plan_step.intent}; "
            "Jev completed delegated navigation/scroll, inspect screen and complete this step)"
        )
        pre_escalated = True

    if (
        not escalate_reasons
        and chosen_act == ActionType.DONE
        and state.dynamic_manager
        and not state.plan.planned_by_llm
        and agent.llm is not None
    ):
        arrived_subgoal = state.active_subgoal
        state.clear_dynamic_subgoal()
        agent._emit(
            "manager_plan",
            step=step_num,
            reason=f"Jev 反馈子目标已到达（{arrived_subgoal[:24]}），交回 Manager 检查下一步",
        )
        escalate_reasons.append(
            f"subgoal_arrived({arrived_subgoal[:40]}; inspect updated screen, update memory, and issue next subgoal or DONE)"
        )
        pre_escalated = True

    is_complex_plan = bool(
        (
            state.plan.planned_by_llm
            and (
                len(state.plan.steps) >= 3
                or any(s.kind in {StepKind.EXTRACT, StepKind.WRITE} for s in state.plan.steps)
            )
        )
        or state.multi_phase_legacy
        or state.dynamic_manager
    )
    at_tail_boundary = bool(
        not has_later_plan_steps
        or (
            state.plan.planned_by_llm
            and cur_plan_step is not None
            and all(
                s.kind == StepKind.EXTRACT
                for s in state.plan.steps
                if s.id > cur_plan_step.id and s.status == "pending"
            )
        )
    )
    if (
        not escalate_reasons
        and done_cue_matched
        and chosen_act != ActionType.DONE
        and at_tail_boundary
        and not in_loop_step
        and not pre_write_nav
        and agent.brain in {"hybrid", "ocr_hybrid"}
        and agent.llm is not None
        and state.final_verify_count < 2
        and not (state.steps and state.steps[-1].action.source == "llm")
    ):
        state.final_verify_count += 1
        escalate_reasons.append("done_cue_final_check")
        if agent.allow_ondemand_screenshots:
            request_vision = True

    if (
        not escalate_reasons
        and chosen_act == ActionType.DONE
        and is_complex_plan
        and not has_later_plan_steps
        and agent.brain in {"hybrid", "ocr_hybrid"}
        and agent.llm is not None
        and state.final_verify_count < 2
        and not (state.steps and state.steps[-1].action.source == "llm")
    ):
        state.final_verify_count += 1
        escalate_reasons.append("final_verification")
        if agent.allow_ondemand_screenshots:
            request_vision = True

    subgoal_advanced_action: AgentAction | None = None
    if (
        not escalate_reasons
        and chosen_act == ActionType.DONE
        and state.plan.planned_by_llm
        and cur_plan_step is not None
        and has_later_plan_steps
    ):
        finished_id = cur_plan_step.id
        finished_intent = cur_plan_step.intent
        state.plan.advance_current("Subgoal arrived (Jev)")
        agent._emit(
            "plan_step_done",
            step=step_num,
            step_id=finished_id,
            intent=finished_intent,
            result=cur_plan_step.result,
        )
        cur_plan_step = state.plan.current_step()
        if cur_plan_step is not None and cur_plan_step.kind == StepKind.LAUNCH and cur_plan_step.target_app:
            subgoal_advanced_action = AgentAction(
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
            cur_plan_step is not None
            and (
                cur_plan_step.kind in {StepKind.EXTRACT, StepKind.WRITE}
                or _requires_system_two_capability(cur_plan_step)
            )
            and agent.brain == "hybrid"
            and agent.llm is not None
        ):
            agent._emit(
                "manager_plan",
                step=step_num,
                reason=f"Plan step #{cur_plan_step.id} [{cur_plan_step.kind.value}]: {cur_plan_step.intent}",
            )
            escalate_reasons.append(
                f"plan_step(#{cur_plan_step.id} {cur_plan_step.kind.value}: {cur_plan_step.intent}; "
                "complete this cognitive step and set step_status='done' + step_result when satisfied)"
            )
            pre_escalated = True
        else:
            adv_input_text = (
                (
                    cur_plan_step.input_text
                    or (
                        state.memory.resolve_text_binding(cur_plan_step.intent)
                        if cur_plan_step.kind in {StepKind.INPUT, StepKind.WRITE}
                        else None
                    )
                )
                if cur_plan_step is not None
                else None
            )
            adv_already_typed = bool(
                adv_input_text
                and any(adv_input_text in (el.text or "") for el in screen.elements if el.editable)
            )
            next_focus = _find_unique_top_search_focus_action(
                state=state,
                screen=screen,
                cur_plan_step=cur_plan_step,
                on_launcher=on_launcher,
                excluded_idxs=excluded_idxs,
                editable_els=editable_els,
                already_typed=adv_already_typed,
            )
            if next_focus is not None:
                subgoal_advanced_action = next_focus
            else:
                agent._active_goal_wait_sec = 0.0
                subgoal_advanced_action = AgentAction(
                    action=ActionType.WAIT,
                    confidence=conf,
                    source="jev",
                    note="Subgoal arrived; advancing to next plan step",
                )

    if subgoal_advanced_action is not None:
        state.lease.on_jev_step()
        action = subgoal_advanced_action
    elif escalate_reasons and agent.llm is not None:
        if state.manager_owned and state.delegation.active:
            ledger_summary = state.delegation.finish_with_summary("|".join(escalate_reasons[:2]))
            _record_plan_event(
                agent,
                state,
                "delegation_ended",
                step=step_num,
                reason="|".join(escalate_reasons[:2]),
                ledger=ledger_summary,
            )
            escalate_reasons = [ledger_summary, *escalate_reasons]
        try:
            action, llm_in_tok, llm_out_tok, llm_ms, llm_srv_ms = _escalate_to_llm(
                agent=agent,
                state=state,
                step_num=step_num,
                screen=screen,
                shot_path=shot_path,
                cur_plan_step=cur_plan_step,
                cur_dead_ends=cur_dead_ends,
                editable_els=editable_els,
                need_input=need_input,
                need_search_bar=need_search_bar,
                step_input_text=step_input_text,
                step_budget_exceeded=step_budget_exceeded,
                escalate_reasons=escalate_reasons,
                request_vision=request_vision,
                pre_escalated=pre_escalated,
                jev_blocked=jev_blocked,
                jev_failover_err=jev_failover_err,
                chosen_act=chosen_act,
                target_idx=target_idx,
                bundle_name=bundle_name,
            )
            decide_ms += llm_ms
            if llm_srv_ms is not None:
                server_decide_ms = (server_decide_ms or 0.0) + llm_srv_ms
        except LLMClientError as llm_err:
            if jev_failover_err is not None:
                raise
            state.lease.on_jev_step()
            action = AgentAction(
                action=chosen_act,
                target_index=target_idx,
                text=typed_text,
                bundle_name=bundle_name,
                confidence=conf,
                source="jev",
                note=f"[llm_fallback_failed: {str(llm_err)[:80]}]",
            )
    else:
        state.lease.on_jev_step()
        action = jev_candidate_action
        if (
            state.unchanged_streak >= 2
            and not on_launcher
            and action.action == ActionType.TAP
            and (action.target_index in excluded_idxs or agent.llm is None or agent.brain == "jev")
        ):
            action = AgentAction(
                action=ActionType.BACK,
                confidence=1.0,
                source="guard",
                note=f"Auto BACK after {state.unchanged_streak} unchanged steps without progress",
            )

    return action, jev_in_tok, llm_in_tok, llm_out_tok, decide_ms, server_decide_ms
