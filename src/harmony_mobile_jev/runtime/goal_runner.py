"""Goal-directed HarmonyOS NEXT GUI automation orchestration loop (v2 Plan-and-Execute).

Architecture:
1. Optional Upfront Planner (`PlanState`): decomposes multi-phase/cognitive goals into typed
   atomic steps (`LAUNCH`, `NAVIGATE`, `INPUT`, `EXTRACT`, `LOOP`, `WRITE`) using the device's
   real `installed_apps`; simple single-app goals take the fast path directly with Jev.
2. Capability-Boundary Routing:
   - `LAUNCH`            -> deterministic system driver (`start_app`, 0 tokens)
   - `NAVIGATE`/`LOOP`   -> System One (Jev) primary executor
   - `INPUT`             -> System One (Jev) for single fixed box; System Two for multi-field
   - `EXTRACT`/`WRITE`   -> System Two (LLM) directly
3. Universal Execution Invariants (`NavigationGuard` + deterministic `LOOP` counter):
   - Root-Back Protection prevents stray `BACK` on an app's home screen from popping out
     into unrelated background apps (e.g. WeChat).
   - Deterministic `LOOP` counting lets Jev execute 100% of iterations and stops on exact count.
"""

from __future__ import annotations

import re
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..cognition.anchor_memory import compute_page_signature
from ..cognition.criteria import (
    build_app_criteria,
    build_interactive_criteria,
    is_top_search_candidate,
    rank_installed_apps_for_llm,
    select_focused_max_items,
)
from ..cognition.jev_client import JevClientError, make_choice
from ..cognition.llm_client import GenerativeLLMClient, LLMClientError, LLMDecision
from ..cognition.planner import PlanState, PlanStep, StepKind
from ..cognition.router import SystemTwoLease, WorkingMemory
from ..core.intent import (
    extract_explicit_launch_app_names,
    extract_goal_terms,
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
    StepTrace,
)
from ..execution.guard import NavigationGuard
from ..perception.grid_overlay import draw_grid_overlay
from ..reporting.reporter import write_run_artifacts

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent


_SYS2_CAPABILITY_RE = re.compile(
    r"(?:长按|全选|复制|剪切板|剪贴板|粘贴|拖拽|"
    r"long[_\s-]*press|select\s+all|copy|paste|clipboard|drag)",
    re.IGNORECASE,
)


@dataclass
class LoopState:
    """Mutable per-run orchestration state for `run_goal_loop`."""

    goal: str
    installed_apps: list[str]
    expected_app_bundles: set[str]
    plan: PlanState
    desired_input_text: str | None
    multi_phase_legacy: bool
    memory: WorkingMemory
    lease: SystemTwoLease
    nav_guard: NavigationGuard
    confirmed_non_drift_bundles: set[str] = field(default_factory=set)
    session_summary: str = ""
    active_subgoal: str = ""
    subgoal_steps: int = 0
    plan_step_jev_delegated_id: int | None = None
    plan_step_jev_max_turns: int = 0
    plan_step_jev_turns: int = 0
    plan_step_jev_subgoal: str = ""
    plan_step_jev_done_when: str = ""
    nav_subgoal_step_id: int | None = None
    nav_subgoal_text: str = ""
    nav_done_when: str = ""
    nav_subgoal_ttl: int = 0
    dynamic_manager: bool = False
    needs_manager_init: bool = False
    needs_manager_reassess: bool = False
    final_verify_count: int = 0
    plan_events: list[dict[str, Any]] = field(default_factory=list)
    steps: list[StepTrace] = field(default_factory=list)
    visited_fps: set[str] = field(default_factory=set)
    visited_targets: list[str] = field(default_factory=list)
    ineffective_by_fp: dict[str, set[int]] = field(default_factory=dict)
    dead_end_taps_by_fp: dict[str, set[int]] = field(default_factory=dict)
    dead_end_keys_by_bundle: dict[str, set[str]] = field(default_factory=dict)
    drift_coords_by_bundle: dict[str, list[tuple[int, int, int]]] = field(default_factory=dict)
    failed_bundles: set[str] = field(default_factory=set)
    typed_in_step_ids: set[int] = field(default_factory=set)
    recent_jev_taps: list[tuple[int | None, str, int, str, bool]] = field(default_factory=list)
    pending_nav_edge: tuple[str, int, str, str, tuple[int, int] | None] | None = None
    pending_anchor_tap: tuple[NormalizedScreen, str, UIElement, str] | None = None
    commit_anchor_candidate: tuple[NormalizedScreen, str, UIElement, str] | None = None
    anchor_blocked_sigs: set[tuple[str, int]] = field(default_factory=set)
    last_tapped_key: str = ""
    last_tapped_coords: tuple[int, int] | None = None
    step_target_keys: list[str] = field(default_factory=list)
    unchanged_streak: int = 0
    scroll_streak: int = 0
    total_jev_tokens: int = 0
    total_llm_tokens: int = 0


def _clear_nav_subgoal(state: LoopState) -> None:
    state.nav_subgoal_step_id = None
    state.nav_subgoal_text = ""
    state.nav_done_when = ""
    state.nav_subgoal_ttl = 0


def _record_plan_event(
    agent: HarmonyMobileJevAgent,
    state: LoopState,
    event_type: str,
    **payload: Any,
) -> None:
    state.plan_events.append({"type": event_type, **payload})
    agent._emit(event_type, **payload)


_BUNDLE_NOISE_SEGS = frozenset({
    "com",
    "ohos",
    "huawei",
    "hmos",
    "hos",
    "android",
    "app",
    "application",
    "client",
    "mobile",
})


def _sanitize_open_app_action(
    agent: HarmonyMobileJevAgent,
    state: LoopState,
    action: AgentAction,
    *,
    current_bundle: str = "",
) -> None:
    """Correct ungrounded/hallucinated OPEN_APP bundle names against real `installed_apps`."""
    if (
        action.action != ActionType.OPEN_APP
        or not action.bundle_name
        or not state.installed_apps
    ):
        return
    installed_set = set(state.installed_apps)
    is_known_failed = action.bundle_name in state.failed_bundles
    if action.bundle_name in installed_set and not is_known_failed:
        return

    local_queries: list[str] = []
    for text in (action.note or "", state.active_subgoal or ""):
        for app_name in extract_target_app_names(text):
            if app_name not in local_queries:
                local_queries.append(app_name)
    queries = local_queries or extract_target_app_names(state.goal)
    for q in queries:
        resolved = resolve_target_app_bundle(
            agent.driver,
            q,
            state.installed_apps,
            allow_device_scan=False,
        )
        if (
            resolved
            and resolved in installed_set
            and resolved != current_bundle
            and resolved not in state.failed_bundles
        ):
            orig = action.bundle_name
            action.bundle_name = resolved
            action.note = f"{action.note} [bundle_corrected:{orig}->{resolved}]".strip()
            return

    segs = [
        seg.lower()
        for seg in re.split(r"[._-]+", action.bundle_name)
        if len(seg) >= 4 and seg.lower() not in _BUNDLE_NOISE_SEGS
    ]
    if segs:
        best_b: str | None = None
        best_score = 0
        for cand in state.installed_apps:
            c_low = cand.lower()
            if (
                c_low.startswith("com.atomicservice.")
                or cand == current_bundle
                or cand in state.failed_bundles
            ):
                continue
            sc = sum(1 for seg in segs if seg in c_low)
            if sc > best_score:
                best_score = sc
                best_b = cand
        if best_b is not None:
            orig = action.bundle_name
            action.bundle_name = best_b
            action.note = f"{action.note} [bundle_corrected:{orig}->{best_b}]".strip()
            return

    if is_known_failed:
        orig = action.bundle_name
        action.action = ActionType.HOME
        action.bundle_name = None
        action.note = f"{action.note} [failed_bundle_to_home:{orig}]".strip()


def _should_whitelist_opened_bundle(
    agent: HarmonyMobileJevAgent,
    state: LoopState,
    bundle_name: str,
) -> bool:
    if not state.expected_app_bundles:
        return True
    if bundle_name in state.expected_app_bundles:
        return True
    goal_apps = extract_target_app_names(state.goal)
    if not goal_apps:
        return True
    unresolved_goal_apps = False
    for app_name in goal_apps:
        resolved = (
            resolve_target_app_bundle(
                agent.driver,
                app_name,
                state.installed_apps,
                allow_device_scan=False,
            )
            if state.installed_apps
            else None
        )
        if resolved == bundle_name:
            return True
        if resolved is None:
            unresolved_goal_apps = True
    return unresolved_goal_apps


def _requires_system_two_capability(step: PlanStep | None) -> bool:
    """Detect universal gestures or clipboard actions outside System One (Jev)'s action space."""
    if step is None or step.kind != StepKind.NAVIGATE:
        return False
    return bool(_SYS2_CAPABILITY_RE.search(step.intent or ""))


_CLIPBOARD_PASTE_KWS = ("来自剪贴板", "剪贴板", "剪切板", "粘贴", "paste", "clipboard")


def _screen_ready_for_write(screen: NormalizedScreen) -> bool:
    """Return True when the screen already exposes an editable box or clipboard paste control."""
    if any(el.editable for el in screen.elements):
        return True
    return any(
        el.clickable
        and any(kw in f"{el.text} {el.description}".lower() for kw in _CLIPBOARD_PASTE_KWS)
        for el in screen.elements
    )


def _is_redundant_back_subgoal(action: AgentAction, screen: Any, subgoal: str) -> bool:
    """Guard against LLM setting subgoal='返回...' on the exact step it ALREADY executes BACK."""
    if not subgoal:
        return False
    sg = subgoal.strip()
    is_back_sg = bool(
        sg.startswith(("返回", "回到", "点击返回", "点击左上角返回", "按返回"))
        or sg.lower().startswith(("return to", "go back", "press back", "tap back"))
    )
    if not is_back_sg:
        return False
    if action.action == ActionType.BACK:
        return True
    if action.action == ActionType.TAP and action.target_index is not None:
        el = screen.find_by_index(action.target_index)
        if el is not None:
            cx, cy = el.bounds.center
            if cx <= int(screen.screen_width * 0.22) and cy <= int(screen.screen_height * 0.12):
                return True
            if "返回" in (el.text or "") or "back" in f"{el.element_id} {el.description}".lower():
                return True
    return False


def _compute_avg_latencies(steps: list[StepTrace]) -> tuple[float, float | None]:
    decide_vals = [s.decide_ms for s in steps if s.decide_ms > 0]
    avg_d = sum(decide_vals) / len(decide_vals) if decide_vals else 0.0
    srv_vals = [s.server_decide_ms for s in steps if s.server_decide_ms is not None]
    avg_srv = (sum(srv_vals) / len(srv_vals)) if srv_vals else None
    return avg_d, avg_srv


def _compute_top2_margin(probs: dict[str, float] | None) -> float | None:
    if not probs or len(probs) < 2:
        return None
    top = sorted(probs.values(), reverse=True)
    return max(0.0, top[0] - top[1])


def _apply_llm_plan_updates(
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
    if (
        agent.brain == "hybrid"
        and agent.llm is not None
        and needs_llm_plan(goal, target_app_names)
    ):
        if has_custom_stage0_planner and not wants_dynamic_manager:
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
            # Mobilerun-aligned screen-first Manager: skip blind Stage 0 plan() and inspect Step 1 screen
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
            if extra_b:
                expected_app_bundles.add(extra_b)

    memory = WorkingMemory()
    if initial_memory:
        memory.update(initial_memory)

    return LoopState(
        goal=goal,
        installed_apps=installed_apps,
        expected_app_bundles=expected_app_bundles,
        plan=plan,
        desired_input_text=extract_input_text_from_goal(goal),
        multi_phase_legacy=(not plan.planned_by_llm) and (not dynamic_manager) and is_multi_phase_goal(goal),
        memory=memory,
        lease=SystemTwoLease(),
        nav_guard=NavigationGuard(launcher_bundles=agent.LAUNCHER_BUNDLES),
        dynamic_manager=dynamic_manager,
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
        _clear_nav_subgoal(state)

    if (
        cur_plan_step is not None
        and state.plan_step_jev_delegated_id == cur_plan_step.id
        and cur_plan_step.kind == StepKind.WRITE
        and _screen_ready_for_write(screen)
        and state.steps
        and state.steps[-1].action.action in {ActionType.TAP, ActionType.OPEN_APP}
    ):
        state.plan_step_jev_delegated_id = None
        state.plan_step_jev_turns = 0
        state.plan_step_jev_max_turns = 0
        state.plan_step_jev_subgoal = ""
        state.plan_step_jev_done_when = ""

    return cur_plan_step


def _apply_llm_post_step(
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
    _apply_llm_plan_updates(
        agent=agent,
        state=state,
        step_num=step_num,
        plan=state.plan,
        memory=state.memory,
        llm_dec=llm_dec,
        action=action,
        screen=screen,
    )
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
    exec_budget = max(
        1,
        min(
            int(getattr(llm_dec, "executor_steps", None) or (2 if state.plan.planned_by_llm else 3)),
            6,
        ),
    )
    if not state.plan.planned_by_llm:
        if llm_dec.subgoal and not _is_redundant_back_subgoal(action, screen, llm_dec.subgoal):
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
        elif action.action == ActionType.OPEN_APP or _is_redundant_back_subgoal(action, screen, llm_dec.subgoal):
            state.active_subgoal = ""
            state.nav_done_when = ""
            state.nav_subgoal_ttl = 0
    if action.action == ActionType.DONE:
        eff_handoff = "jev"
        state.lease.on_llm_decision("jev")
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
        llm_dec.subgoal and not _is_redundant_back_subgoal(action, screen, llm_dec.subgoal)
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
        state.plan_step_jev_delegated_id = None
        state.plan_step_jev_turns = 0
        state.plan_step_jev_max_turns = 0
        state.plan_step_jev_subgoal = ""
        state.plan_step_jev_done_when = ""

    active_after_update = state.plan.current_step() if state.plan.planned_by_llm else None
    subgoal_candidate = (
        llm_dec.subgoal
        if (llm_dec.subgoal and not _is_redundant_back_subgoal(action, screen, llm_dec.subgoal))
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
        _clear_nav_subgoal(state)
    return (
        llm_dec.input_tokens,
        llm_dec.output_tokens,
        llm_dec.latency_ms,
        llm_dec.server_latency_ms,
    )


def _run_direct_llm_step(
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
    hint_label, is_lease_step = _emit_direct_llm_reason(
        agent=agent,
        step_num=step_num,
        plan=state.plan,
        cur_plan_step=cur_plan_step,
        lease=state.lease,
        active_subgoal=state.active_subgoal,
        subgoal_steps=state.subgoal_steps,
        needs_manager_init=state.needs_manager_init,
        needs_manager_reassess=state.needs_manager_reassess,
    )
    need_vis = agent.allow_ondemand_screenshots and (
        screen.needs_visual_fallback or state.unchanged_streak >= 2
    )
    if need_vis and not shot_path:
        shot_path = agent._capture_ondemand_screenshot(step_num)
    if cur_dead_ends:
        hint_label = f"{hint_label}; avoid_backtracked_indices={sorted(cur_dead_ends)}"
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
    in_tok, out_tok, dec_ms, srv_ms = _apply_llm_post_step(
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


_GENERIC_DONE_CUE_TERMS = frozenset({
    "出现", "显示", "进入", "完成", "可见", "页面", "界面", "打开", "看到", "到达",
    "loaded", "visible", "page", "screen", "done", "open",
})


def _screen_matches_completion_cues(
    screen: NormalizedScreen,
    *,
    done_when: str,
    goal_subject: str,
    goal: str,
) -> bool:
    """Return True when visible non-search-bar elements contain explicit completion evidence."""
    body_parts: list[str] = []
    for el in screen.elements:
        if el.editable or is_top_search_candidate(el, screen):
            continue
        txt = f"{el.text} {el.description}".strip()
        if txt:
            body_parts.append(txt.lower())
    if not body_parts:
        return False
    blob = " ".join(body_parts)
    if done_when:
        cue_terms = sorted(
            (
                t for t in extract_goal_terms(done_when)
                if len(t) >= 2 and t.lower() not in _GENERIC_DONE_CUE_TERMS
            ),
            key=lambda t: (-len(t), t),
        )
        if cue_terms:
            return all(t.lower() in blob for t in cue_terms[:4])
    subj = (goal_subject or "").strip().lower()
    if subj and len(subj) >= 2 and subj in blob:
        if any(k in goal.lower() for k in ("价格", "最低", "多少", "price", "cost")):
            if any(sym in blob for sym in ("¥", "￥", "元", "$")):
                return True
    return False


def _find_unique_top_search_focus_action(
    *,
    state: LoopState,
    screen: NormalizedScreen,
    cur_plan_step: PlanStep | None,
    on_launcher: bool,
    excluded_idxs: set[int],
    editable_els: list[Any],
    already_typed: bool,
) -> AgentAction | None:
    """Return a deterministic TAP on a unique top search bar when INPUT/search-WRITE needs focus."""
    if cur_plan_step is None or on_launcher or editable_els or already_typed:
        return None
    if (
        state.expected_app_bundles
        and screen.foreground_bundle not in state.expected_app_bundles
    ):
        return None
    is_search_write = bool(
        cur_plan_step.kind == StepKind.WRITE
        and not _screen_ready_for_write(screen)
        and cur_plan_step.id not in state.typed_in_step_ids
        and any(kw in cur_plan_step.intent.lower() for kw in ("搜索", "检索", "查找", "search"))
    )
    if cur_plan_step.kind != StepKind.INPUT and not is_search_write:
        return None
    top_search_cands = [
        el
        for el in screen.elements
        if el.clickable
        and not el.editable
        and el.index not in excluded_idxs
        and is_top_search_candidate(el, screen)
    ]
    if len(top_search_cands) != 1:
        return None
    cand = top_search_cands[0]
    cand_key = (cand.element_id or cand.text or cand.description or "").strip()
    already_activated = any(
        st.action.source == "planner"
        and st.action.action == ActionType.TAP
        and st.foreground_bundle == screen.foreground_bundle
        and (
            st.action.target_index == cand.index
            or (
                cand_key
                and i < len(state.step_target_keys)
                and state.step_target_keys[i] == cand_key
            )
        )
        for i, st in enumerate(state.steps[-6:], start=max(0, len(state.steps) - 6))
    )
    if already_activated:
        return None
    return AgentAction(
        action=ActionType.TAP,
        target_index=cand.index,
        confidence=1.0,
        source="planner",
        note=f"Deterministic INPUT focus on unique top search bar [{cand.index}]",
    )


def _fast_exit_no_vision_blind_screen(
    *,
    agent: HarmonyMobileJevAgent,
    state: LoopState,
    screen: NormalizedScreen,
    on_launcher: bool,
    has_coord_hints: bool,
) -> AgentAction | None:
    """Wait once on a loading 0-element screen, then exit persistent blind screens via BACK in --no-vision."""
    if (
        agent.allow_ondemand_screenshots
        or on_launcher
        or has_coord_hints
        or not screen.needs_visual_fallback
        or any(e.clickable or e.editable for e in screen.elements)
        or not state.steps
    ):
        return None
    prev = state.steps[-1]
    if (
        prev.element_count > 0
        and prev.action.action in {ActionType.TAP, ActionType.OPEN_APP}
    ):
        agent._active_goal_wait_sec = 0.4
        return AgentAction(
            action=ActionType.WAIT,
            confidence=1.0,
            source="planner",
            note="No-vision 0-element page loading; waiting once",
        )
    if (
        prev.element_count == 0
        and prev.screen_fingerprint == screen.fingerprint
        and prev.action.action != ActionType.BACK
    ):
        back_act = AgentAction(
            action=ActionType.BACK,
            confidence=1.0,
            source="planner",
            note="No-vision persistent 0-element blind spot; exiting via BACK",
        )
        if not state.nav_guard.would_exit_expected_app(
            back_act, screen, expected_app_bundles=state.expected_app_bundles
        ):
            return back_act
    return None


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
        state.nav_subgoal_text
        if (cur_plan_step is not None and state.nav_subgoal_step_id == cur_plan_step.id and state.nav_subgoal_ttl > 0 and state.nav_subgoal_text)
        else (cur_plan_step.intent if cur_plan_step is not None else (state.active_subgoal or state.goal))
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


def _run_jev_path(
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
    """Execute Path D: System One (Jev) primary execution, 3-signal routing, and LLM rescue."""
    assert agent.jev is not None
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
    else:
        effective_goal = state.active_subgoal or state.goal
        state.subgoal_steps += 1
        step_input_text = (
            extract_input_text_from_goal(state.active_subgoal)
            if state.active_subgoal
            else state.desired_input_text
        ) or state.memory.resolve_text_binding(effective_goal)

    on_launcher = screen.foreground_bundle in agent.LAUNCHER_BUNDLES
    warning = agent._unchanged_screen_warning(state.steps, screen)
    excluded_idxs = state.ineffective_by_fp.get(screen.fingerprint, set()) | cur_dead_ends
    already_typed = bool(
        step_input_text
        and any(step_input_text in (el.text or "") for el in screen.elements if el.editable)
    )
    need_input_raw = bool(step_input_text and not already_typed)
    if cur_plan_step is None or cur_plan_step.kind != StepKind.LOOP:
        # Track recent Jev taps across step transitions within the same bundle (so rejected tabs stay blocked)
        same_bundle_taps = [
            (idx_t, k_t)
            for _sid_t, b_t, idx_t, k_t, _is_tab in state.recent_jev_taps[-8:]
            if b_t == screen.foreground_bundle
        ]
        repeat_idxs = {
            idx_t for idx_t, _ in same_bundle_taps if sum(1 for i2, _ in same_bundle_taps if i2 == idx_t) >= 2
        }
        repeat_key_counts: dict[str, int] = {}
        for _, k_t in same_bundle_taps:
            if k_t and k_t not in {"(unnamed)", "(icon)"}:
                repeat_key_counts[k_t] = repeat_key_counts.get(k_t, 0) + 1
        repeat_keys = {k_t for k_t, cnt in repeat_key_counts.items() if cnt >= 2}
        immediate_coord_match = False
        if state.steps:
            last_step = state.steps[-1]
            if (
                last_step.action.source == "jev"
                and last_step.action.action == ActionType.TAP
                and last_step.foreground_bundle == screen.foreground_bundle
                and state.last_tapped_key
                and state.last_tapped_key not in {"(unnamed)", "(icon)"}
            ):
                same_coords = bool(
                    state.last_tapped_coords is not None
                    and any(
                        (el.element_id or el.text or el.description or "").strip() == state.last_tapped_key
                        and abs(el.bounds.center[0] - state.last_tapped_coords[0]) <= 30
                        and abs(el.bounds.center[1] - state.last_tapped_coords[1]) <= 30
                        for el in screen.elements
                    )
                )
                if (
                    last_step.screen_fingerprint == screen.fingerprint
                    or abs(last_step.element_count - len(screen.elements)) <= 2
                    or same_coords
                ):
                    repeat_keys.add(state.last_tapped_key)
                    immediate_coord_match = same_coords
        cand_extra: set[int] = set()
        for el in screen.elements:
            if not (el.clickable or el.editable):
                continue
            ekey = (el.element_id or el.text or el.description or "").strip()
            is_rep = el.index in repeat_idxs or (ekey and ekey in repeat_keys)
            if not is_rep:
                continue
            # Allow editable boxes once when input is needed for TYPE_TEXT; block repeated TAPs otherwise
            if el.editable and need_input_raw and repeat_key_counts.get(ekey, 0) < 2 and not immediate_coord_match:
                continue
            cand_extra.add(el.index)
        if cand_extra:
            remaining = [
                el for el in screen.elements
                if (el.clickable or el.editable) and el.index not in (excluded_idxs | cand_extra)
            ]
            if remaining:
                excluded_idxs = excluded_idxs | cand_extra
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
        and (el.text or el.description or "").strip().lower() in {"搜索", "search", "提交", "submit", "发送", "send"}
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
        base_max=18 if warning else 16,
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

    in_loop_step = cur_plan_step is not None and cur_plan_step.kind == StepKind.LOOP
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
    allow_delegated_return = bool(is_delegated_jev)
    is_dynamic_subgoal = bool(
        state.dynamic_manager and not state.plan.planned_by_llm and state.active_subgoal
    )
    is_empty_transition_screen = (
        len(screen.elements) <= 2
        and not any(e.clickable or e.editable for e in screen.elements)
    )
    has_real_jev_progress = any(
        s.action.source == "jev" and s.action.action != ActionType.WAIT
        for s in state.steps[-max(1, state.subgoal_steps) :]
    )
    allow_dynamic_done = bool(
        is_dynamic_subgoal
        and (
            done_cue_matched
            or (state.subgoal_steps >= 2 and has_real_jev_progress and not is_empty_transition_screen)
        )
    )
    allow_subgoal_done = bool(
        has_later_plan_steps
        and cur_plan_step is not None
        and cur_plan_step.kind == StepKind.NAVIGATE
        and (cur_plan_step.attempts >= 2 or done_cue_matched)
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
    if not on_launcher:
        at_expected_root = (
            screen.foreground_bundle in state.expected_app_bundles
            and state.nav_guard.is_at_app_root(screen)
        )
        if not at_expected_root and not (in_loop_step and state.unchanged_streak == 0):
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
                            for kw in ("粘贴", "历史", "建议", "猜你想搜", "清空", "取消")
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
    if (
        agent.brain in {"hybrid", "ocr_hybrid"}
        and agent.llm is not None
        and not in_loop_step
        and not is_delegated_jev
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
    act_conf = 0.0
    prob_margin: float | None = None
    target_conf: float | None = None
    target_margin: float | None = None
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
    oscillating_loop = False
    if (
        (cur_plan_step is None or cur_plan_step.kind != StepKind.LOOP)
        and len(state.steps) >= 3
    ):
        s3, s2, s1 = state.steps[-3], state.steps[-2], state.steps[-1]
        if (
            s3.action.source == "jev"
            and s2.action.source == "jev"
            and s1.action.source == "jev"
            and s3.action.action not in {ActionType.WAIT, ActionType.DONE}
            and s2.action.action not in {ActionType.WAIT, ActionType.DONE}
            and s1.action.action not in {ActionType.WAIT, ActionType.DONE}
            and screen.foreground_bundle == s1.foreground_bundle == s2.foreground_bundle == s3.foreground_bundle
            and screen.fingerprint == s2.screen_fingerprint
            and s1.screen_fingerprint == s3.screen_fingerprint
            and screen.fingerprint != s1.screen_fingerprint
        ):
            oscillating_loop = True

    blind_retreat = _fast_exit_no_vision_blind_screen(
        agent=agent,
        state=state,
        screen=screen,
        on_launcher=on_launcher,
        has_coord_hints=bool(coord_choice_map),
    )
    if blind_retreat is not None:
        return blind_retreat, 0, 0, 0, 0.0, None

    pre_escalate_reasons: list[str] = []
    if agent.brain in {"hybrid", "ocr_hybrid"} and agent.llm is not None:
        if (
            screen.needs_visual_fallback
            and not coord_choice_map
            and (
                agent.allow_ondemand_screenshots
                or not any(e.clickable or e.editable for e in screen.elements)
            )
        ):
            pre_escalate_reasons.append("visual_fallback")
        if state.unchanged_streak >= 2:
            pre_escalate_reasons.append("stuck_loop")
        elif oscillating_loop:
            pre_escalate_reasons.append("oscillating_loop")
        elif state.unchanged_streak == 1 and need_input:
            pre_escalate_reasons.append("need_text_input")
        if step_budget_exceeded:
            pre_escalate_reasons.append("step_budget_exceeded")
        if in_unexpected_app_drift:
            expected_label = (
                next(iter(state.expected_app_bundles))
                if len(state.expected_app_bundles) == 1
                else "|".join(sorted(state.expected_app_bundles))
            )
            pre_escalate_reasons.append(
                f"app_drift({screen.foreground_bundle}!={expected_label})"
            )
        if (
            has_nav_subgoal
            and state.unchanged_streak >= 1
            and state.steps
            and state.steps[-1].action.source == "jev"
            and state.steps[-1].action.action == ActionType.TAP
        ):
            pre_escalate_reasons.append("nav_subgoal_unchanged")
        focused_goal = (
            (
                state.plan_step_jev_subgoal
                if (is_delegated_jev and state.plan_step_jev_subgoal)
                else (
                    state.nav_subgoal_text
                    if has_nav_subgoal
                    else cur_plan_step.intent
                )
            )
            if cur_plan_step is not None
            else state.active_subgoal
        )
        if (
            state.steps
            and state.steps[-1].action.action == ActionType.OPEN_APP
            and not state.steps[-1].executed
        ):
            pre_escalate_reasons.append("need_app_launch(prev_open_app_failed)")
        elif (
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
                    pre_escalate_reasons.append(f"need_app_launch({target_b})")
                    break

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
            act_conf = act_res.confidence if act_res else 0.0
            conf = act_conf
            prob_margin = _compute_top2_margin(act_res.probabilities if act_res else None)

            if chosen_act in {ActionType.TAP, ActionType.TYPE_TEXT}:
                if "target" in jev_resp.choices:
                    t_res = jev_resp.choices["target"]
                    target_conf = t_res.confidence
                    target_margin = _compute_top2_margin(t_res.probabilities)
                    if t_res.choice.isdigit():
                        target_idx = int(t_res.choice)
                        conf = min(act_conf, t_res.confidence)
                    elif t_res.choice in coord_choice_map and chosen_act == ActionType.TAP:
                        _, cx, cy = coord_choice_map[t_res.choice]
                        tap_xy = (cx, cy)
                        conf = min(act_conf, t_res.confidence)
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
        request_vision = screen.needs_visual_fallback or state.unchanged_streak >= 2 or oscillating_loop
    elif jev_failover_err is not None:
        escalate_reasons = [f"jev_failover({jev_failover_err})"]
        request_vision = screen.needs_visual_fallback or state.unchanged_streak >= 2
    elif jev_blocked and agent.brain in {"hybrid", "ocr_hybrid"}:
        escalate_reasons = ["jev_blocked"]
        request_vision = True
    elif agent.brain in {"hybrid", "ocr_hybrid"}:
        esc = agent.router.evaluate(
            mode="goal",
            screen=screen,
            chosen_act=chosen_act,
            conf=act_conf if target_conf is not None else conf,
            hybrid_conf_threshold=agent.hybrid_conf_threshold,
            unchanged_streak=state.unchanged_streak,
            scroll_streak=state.scroll_streak,
            need_input=need_input,
            need_search_bar=need_search_bar,
            has_top_search_candidate=any(is_top_search_candidate(el, screen) for el in screen.elements),
            expected_app_bundles=state.expected_app_bundles,
            confirmed_non_drift_bundles=state.confirmed_non_drift_bundles,
            launcher_bundles=agent.LAUNCHER_BUNDLES,
            action_history=(
                None
                if (cur_plan_step is not None and cur_plan_step.kind == StepKind.LOOP)
                else [
                    (
                        s.action.action.value,
                        s.action.source,
                        state.step_target_keys[i] if i < len(state.step_target_keys) else "",
                    )
                    for i, s in enumerate(state.steps)
                ]
            ),
            step_budget_exceeded=step_budget_exceeded,
            prob_margin=prob_margin,
            target_conf=target_conf,
            target_margin=target_margin,
            target_count=len(interactive_criteria),
            target_is_anchor=(target_idx in anchor_idxs if target_idx is not None else False),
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

    # Delegated EXTRACT/WRITE: Jev signals arrival/ready -> hand back to LLM on current screen
    if (
        not escalate_reasons
        and chosen_act == ActionType.DONE
        and is_delegated_jev
        and cur_plan_step is not None
        and agent.llm is not None
    ):
        state.plan_step_jev_delegated_id = None
        state.plan_step_jev_turns = 0
        state.plan_step_jev_max_turns = 0
        state.plan_step_jev_subgoal = ""
        state.plan_step_jev_done_when = ""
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

    # Dynamic subgoal without PlanState: Jev DONE signals subgoal arrival -> return to Manager
    if (
        not escalate_reasons
        and chosen_act == ActionType.DONE
        and state.dynamic_manager
        and not state.plan.planned_by_llm
        and agent.llm is not None
    ):
        arrived_subgoal = state.active_subgoal
        state.active_subgoal = ""
        state.nav_done_when = ""
        state.nav_subgoal_ttl = 0
        state.subgoal_steps = 0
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

    # Subgoal DONE inside NAVIGATE advances plan immediately without calling LLM checkpoint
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
        agent._emit(
            "escalating",
            step=step_num,
            reasons=escalate_reasons,
            jev_action="SKIP" if pre_escalated else ("BLOCKED" if jev_blocked else chosen_act.value),
            jev_conf=0.0 if pre_escalated else conf,
        )
        request_vision = bool(request_vision and agent.allow_ondemand_screenshots)
        if request_vision and not shot_path:
            shot_path = agent._capture_ondemand_screenshot(step_num)
        hint_parts = list(escalate_reasons)
        if jev_failover_err is None and not pre_escalated and not jev_blocked:
            hint_parts.append(
                f"jev_candidate={chosen_act.value}(idx={target_idx},bundle={bundle_name},conf={conf:.2f})"
            )
        if need_search_bar and step_input_text:
            hint_parts.append(f"goal_requires_search_text={step_input_text!r}")
        if cur_dead_ends:
            hint_parts.append(f"avoid_backtracked_indices={sorted(cur_dead_ends)}")
        hybrid_hint_str = "; ".join(hint_parts)

        try:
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
                    force_vision=request_vision,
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

            llm_in_tok, llm_out_tok, llm_ms, llm_srv_ms = _apply_llm_post_step(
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
            and (action.target_index in excluded_idxs or action.confidence < 0.35)
        ):
            action = AgentAction(
                action=ActionType.BACK,
                confidence=1.0,
                source="guard",
                note=f"Auto BACK after {state.unchanged_streak} unchanged steps (low_conf={conf:.2f})",
            )

    return action, jev_in_tok, llm_in_tok, llm_out_tok, decide_ms, server_decide_ms


def _advance_post_execution_plan(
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
        state.plan_step_jev_delegated_id = None
        state.plan_step_jev_turns = 0
        state.plan_step_jev_max_turns = 0
        state.plan_step_jev_subgoal = ""
        state.plan_step_jev_done_when = ""
    if state.nav_subgoal_step_id is not None and (
        next_step is None
        or next_step.id != state.nav_subgoal_step_id
        or state.nav_subgoal_ttl <= 0
    ):
        _clear_nav_subgoal(state)
        if (
            state.dynamic_manager
            and action.action != ActionType.DONE
            and next_step is not None
            and next_step.kind != StepKind.LOOP
        ):
            state.needs_manager_reassess = True
    return action.action == ActionType.DONE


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

        # Path A: Deterministic Cross-App LAUNCH Step (0 tokens, 0ms decision)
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
        # Path A2: Verified AnchorMemory Entry Shortcut (0 LLM, 0 Jev)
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
        # Path B: Pure Grid VLM / Pure LLM Brains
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
        # Path C: Direct System Two (LLM) Routing by Capability Boundary / Lease
        elif agent.brain == "hybrid" and agent.llm is not None and _should_route_direct_to_llm(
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
        ):
            action, llm_in_tok, llm_out_tok, decide_ms, server_decide_ms = _run_direct_llm_step(
                agent=agent,
                state=state,
                step_num=step_num,
                screen=screen,
                shot_path=shot_path,
                cur_plan_step=cur_plan_step,
                cur_dead_ends=cur_dead_ends,
            )
        # Path D: System One (Jev) Primary Execution + 3-Signal Router + Failover
        else:
            action, jev_in_tok, llm_in_tok, llm_out_tok, decide_ms, server_decide_ms = _run_jev_path(
                agent=agent,
                state=state,
                step_num=step_num,
                screen=screen,
                shot_path=shot_path,
                cur_plan_step=cur_plan_step,
                cur_dead_ends=cur_dead_ends,
                step_wait_sec=step_wait_sec,
            )

        # Universal Root-Back safety check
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

        _sanitize_open_app_action(agent, state, action, current_bundle=screen.foreground_bundle)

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
                state.last_tapped_key = (el.element_id or el.text or el.description or "").strip()
                state.last_tapped_coords = el.bounds.center
                is_tab_el = screen.is_horizontal_tab_like(el)
                if (
                    not el.editable
                    and screen.foreground_bundle not in agent.LAUNCHER_BUNDLES
                    and (cur_plan_step is None or cur_plan_step.kind != StepKind.LOOP)
                    and (action.source in {"llm", "anchor"} or (action.source == "jev" and action.confidence >= 0.45))
                ):
                    learn_intent = (
                        (state.nav_subgoal_text or cur_plan_step.intent)
                        if cur_plan_step is not None
                        else (state.active_subgoal or state.goal)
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
            # Suppress returning directly to a Jev tap that LLM just had to override
            last_same = next(
                (t for t in reversed(state.recent_jev_taps) if t[2] == prev_tap.action.target_index),
                None,
            )
            if last_same is not None:
                state.recent_jev_taps.append(last_same)
                # If Jev tapped a wrong horizontal tab (e.g. 用户/AI搜索) that LLM corrected,
                # permanently blacklist that tab key for this bundle during the run.
                if last_same[4] and last_same[3]:
                    state.dead_end_keys_by_bundle.setdefault(last_same[1], set()).add(last_same[3])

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

        if _advance_post_execution_plan(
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


def _should_route_direct_to_llm(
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
) -> bool:
    """Capability-boundary routing decision for System Two (LLM)."""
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


def _emit_direct_llm_reason(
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
) -> tuple[str, bool]:
    if lease.is_active():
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
