"""Shared orchestration state and deterministic step guards for `run_goal_loop`."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..cognition.anchor_memory import compute_page_signature
from ..cognition.criteria import is_top_search_candidate
from ..cognition.planner import PlanState, PlanStep, StepKind
from ..cognition.router import DelegationContract, ProgressWatchdog, SystemTwoLease, WorkingMemory
from ..core.intent import (
    extract_goal_terms,
    extract_target_app_names,
    resolve_target_app_bundle,
)
from ..core.models import (
    ActionType,
    AgentAction,
    NormalizedScreen,
    StepTrace,
    UIElement,
)
from ..execution.guard import NavigationGuard

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent


_SYS2_CAPABILITY_RE = re.compile(
    r"(?:长按|全选|复制|剪切板|剪贴板|粘贴|拖拽|"
    r"long[_\s-]*press|select\s+all|copy|paste|clipboard|drag)",
    re.IGNORECASE,
)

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

_CLIPBOARD_PASTE_KWS = ("来自剪贴板", "剪贴板", "剪切板", "粘贴", "paste", "clipboard")

_GENERIC_DONE_CUE_TERMS = frozenset({
    "出现", "显示", "进入", "完成", "可见", "页面", "界面", "打开", "看到", "到达",
    "标签", "标签页", "按钮", "处于", "选中", "选中态", "高亮", "状态", "栏", "列表", "方案", "结果",
    "loaded", "visible", "page", "screen", "done", "open", "tab", "button", "selected", "checked",
    "active", "state", "bar", "list", "result",
})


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
    manager_owned: bool = False
    delegation: DelegationContract = field(default_factory=DelegationContract)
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
    recent_tap_records: list[tuple[int, str, str, int, tuple[int, int] | None, str, int]] = field(
        default_factory=list
    )
    recent_page_goals: list[tuple[str, int | None, str]] = field(default_factory=list)
    unchanged_streak: int = 0
    scroll_streak: int = 0
    total_jev_tokens: int = 0
    total_llm_tokens: int = 0

    def clear_nav_subgoal(self) -> None:
        self.nav_subgoal_step_id = None
        self.nav_subgoal_text = ""
        self.nav_done_when = ""
        self.nav_subgoal_ttl = 0

    def clear_delegated_subgoal(self) -> None:
        self.plan_step_jev_delegated_id = None
        self.plan_step_jev_turns = 0
        self.plan_step_jev_max_turns = 0
        self.plan_step_jev_subgoal = ""
        self.plan_step_jev_done_when = ""

    @property
    def execution_mode(self) -> str:
        if self.manager_owned:
            return "delegated_jev" if self.delegation.active else "manager"
        return "legacy_jev"

    def clear_dynamic_subgoal(self) -> None:
        self.active_subgoal = ""
        self.nav_done_when = ""
        self.nav_subgoal_ttl = 0
        self.subgoal_steps = 0


def _clear_nav_subgoal(state: LoopState) -> None:
    state.clear_nav_subgoal()


def _record_plan_event(
    agent: HarmonyMobileJevAgent,
    state: LoopState,
    event_type: str,
    **payload: Any,
) -> None:
    state.plan_events.append({"type": event_type, **payload})
    agent._emit(event_type, **payload)


def detect_active_macro_loop(
    state: LoopState,
    screen: NormalizedScreen,
    cur_plan_step: PlanStep | None,
) -> tuple[int, str] | None:
    """Check whether `(page_sig, step_id)` revisited >=3 non-consecutive times in trailing 12 steps."""
    if cur_plan_step is not None and cur_plan_step.kind == StepKind.LOOP:
        return None
    cur_key = (
        compute_page_signature(screen),
        cur_plan_step.id if cur_plan_step is not None else None,
        (
            cur_plan_step.intent
            if cur_plan_step is not None
            else (state.active_subgoal or state.goal)
        )[:32],
    )
    return ProgressWatchdog.detect_macro_loop(
        state.recent_page_goals + [cur_key],
        min_repeats=3,
        window=12,
    )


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


def find_unvisited_expected_bundles(
    state: LoopState, screen: NormalizedScreen
) -> list[str]:
    """Return goal-required app bundles never opened or visited when no PlanState governs completion."""
    if not state.expected_app_bundles or state.plan.planned_by_llm or state.confirmed_non_drift_bundles:
        return []
    visited = {st.foreground_bundle for st in state.steps if st.foreground_bundle}
    for st in state.steps:
        if st.action.action == ActionType.OPEN_APP and st.action.bundle_name:
            visited.add(st.action.bundle_name)
    if screen.foreground_bundle:
        visited.add(screen.foreground_bundle)
    return sorted(
        b
        for b in state.expected_app_bundles
        if b not in visited and b not in state.failed_bundles
    )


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


def _is_redundant_action_subgoal(action: AgentAction, screen: Any, subgoal: str) -> bool:
    """Guard against LLM echoing the exact action/element it ALREADY executes on this step."""
    if _is_redundant_back_subgoal(action, screen, subgoal):
        return True
    if not subgoal or action.action != ActionType.TAP or action.target_index is None:
        return False
    el = screen.find_by_index(action.target_index)
    if el is None:
        return False
    el_txt = (el.text or el.description or "").strip().lower()
    if len(el_txt) < 3:
        return False
    sg_low = subgoal.strip().lower()
    if any(sep in sg_low for sep in ("然后", "随后", "之后", "并且", "并切", "再", "then")):
        return False
    if not any(v in sg_low for v in ("点击", "点选", "选择", "打开", "tap", "click", "select")):
        return False
    return el_txt in sg_low or (len(el_txt) >= 6 and el_txt[:8] in sg_low)


def _compute_avg_latencies(steps: list[StepTrace]) -> tuple[float, float | None]:
    decide_vals = [s.decide_ms for s in steps if s.decide_ms > 0]
    avg_d = sum(decide_vals) / len(decide_vals) if decide_vals else 0.0
    srv_vals = [s.server_decide_ms for s in steps if s.server_decide_ms is not None]
    avg_srv = (sum(srv_vals) / len(srv_vals)) if srv_vals else None
    return avg_d, avg_srv


def _screen_matches_completion_cues(
    screen: NormalizedScreen,
    *,
    done_when: str,
    goal_subject: str,
    goal: str,
) -> bool:
    """Return True when visible non-search-bar elements contain explicit completion evidence."""
    body_parts: list[str] = []
    selected_parts: list[str] = []
    for el in screen.elements:
        if el.editable or is_top_search_candidate(el, screen):
            continue
        txt = f"{el.text} {el.description}".strip()
        if txt:
            low = txt.lower()
            body_parts.append(low)
            if el.checked:
                selected_parts.append(low)
    if not body_parts:
        return False
    blob = " ".join(body_parts)
    selected_blob = " ".join(selected_parts)
    if done_when:
        # Support "A/B" slash alternatives as OR-groups while stripping UI meta words
        or_groups: list[list[str]] = []
        for chunk in re.split(r"[\s,，;；、。\"“”'‘’「」『』()（）\[\]]+", done_when):
            if not chunk:
                continue
            if "/" in chunk or "|" in chunk:
                alts = [
                    t.lower()
                    for part in re.split(r"[/|]+", chunk)
                    for t in extract_goal_terms(part)
                    if len(t) >= 2 and t.lower() not in _GENERIC_DONE_CUE_TERMS
                ]
                if alts:
                    or_groups.append(alts)
            else:
                for t in extract_goal_terms(chunk):
                    if len(t) >= 2 and t.lower() not in _GENERIC_DONE_CUE_TERMS:
                        or_groups.append([t.lower()])
        asks_selected = any(k in done_when.lower() for k in ("选中", "勾选", "高亮", "selected", "checked", "active"))
        if asks_selected and selected_blob and or_groups:
            if any(any(t in selected_blob for t in grp) for grp in or_groups):
                return True
        if or_groups:
            dedup_groups: list[list[str]] = []
            seen_g: set[tuple[str, ...]] = set()
            for grp in sorted(or_groups, key=lambda g: -max(len(x) for x in g)):
                key = tuple(grp)
                if key not in seen_g:
                    seen_g.add(key)
                    dedup_groups.append(grp)
            return all(any(t in blob for t in grp) for grp in dedup_groups[:4])
    subj = (goal_subject or "").strip().lower()
    if subj and len(subj) >= 2 and subj in blob:
        if any(k in goal.lower() for k in ("价格", "最低", "多少", "price", "cost")):
            if any(sym in blob for sym in ("¥", "￥", "元", "$")):
                return True
    return False


def _screen_has_non_search_target(screen: NormalizedScreen, needle: str) -> bool:
    """Return True when non-search body controls already contain the target entity text."""
    low = (needle or "").strip().lower()
    if len(low) < 2:
        return False
    return any(
        (el.clickable or el.editable)
        and not el.editable
        and not is_top_search_candidate(el, screen)
        and low in f"{el.text} {el.description}".lower()
        for el in screen.elements
    )


def _find_unique_top_search_focus_action(
    *,
    state: LoopState,
    screen: NormalizedScreen,
    cur_plan_step: PlanStep | None,
    on_launcher: bool,
    excluded_idxs: set[int],
    editable_els: list[Any],
    already_typed: bool,
    nav_search_text: str | None = None,
) -> AgentAction | None:
    """Return a deterministic TAP on a unique top search bar when INPUT/search needs focus."""
    is_nav_search = bool(
        nav_search_text
        and (
            (cur_plan_step is not None and cur_plan_step.kind == StepKind.NAVIGATE)
            or bool(state.active_subgoal)
        )
        and not _screen_has_non_search_target(screen, nav_search_text)
        and not any(
            st.action.action == ActionType.TYPE_TEXT and st.action.text == nav_search_text
            for st in state.steps[-3:]
        )
    )
    if on_launcher or editable_els or already_typed or (cur_plan_step is None and not is_nav_search):
        return None
    if (
        state.expected_app_bundles
        and screen.foreground_bundle not in state.expected_app_bundles
    ):
        return None
    is_search_write = bool(
        cur_plan_step is not None
        and cur_plan_step.kind == StepKind.WRITE
        and not _screen_ready_for_write(screen)
        and cur_plan_step.id not in state.typed_in_step_ids
        and any(kw in cur_plan_step.intent.lower() for kw in ("搜索", "检索", "查找", "search"))
    )
    if (
        cur_plan_step is not None
        and cur_plan_step.kind != StepKind.INPUT
        and not is_search_write
        and not is_nav_search
    ):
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
