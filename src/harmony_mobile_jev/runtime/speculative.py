"""Async speculative lookahead session models, tick replay, and hit/miss alignment."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..cognition.checklist import (
    _find_visible_element,
    append_observed_texts,
    tick_due_items,
)
from ..cognition.llm_client import LLMDecision
from ..cognition.router import WorkingMemory
from ..core.intent import (
    extract_goal_terms,
    extract_target_literals,
    literal_matches_text,
)
from ..core.models import (
    ActionType,
    AgentAction,
    NormalizedScreen,
    StepTrace,
    compute_page_signature,
)
from .executor_backends import stable_element_identity
from .speculative_safety import (
    clone_working_memory,
    extract_provisional_nav_clauses,
    extract_provisional_nav_intent,
    is_speculative_action_safe,
    provisional_checklist_item,
)

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent
    from .run_state import RunState


@dataclass
class SpeculativeStepRecord:
    """One speculatively executed step stored for tick replay & rollback."""

    step_num: int
    before_screen: NormalizedScreen
    action: AgentAction
    target_label: str
    stable_id: str
    decision_source: str
    after_screen: NormalizedScreen | None = None
    executed: bool = True


@dataclass
class SpeculativeManagerSnapshot:
    """Thread-safe inputs copied on the main loop thread before spawning worker LLM."""

    steps: list[StepTrace]
    installed_apps: list[str]
    expected_app_bundles: set[str]
    memory: WorkingMemory
    plan: str
    progress_summary: str
    current_subgoal: str
    previous_screen: NormalizedScreen | None
    error_history: list[str]
    pending_messages: list[str]


@dataclass
class SpeculativeInitSession:
    """In-flight async Manager `init` call paired with foreground speculative steps."""

    executor: ThreadPoolExecutor
    future: Future[tuple[LLMDecision, float, float | None, str | None]]
    anchor_step: int
    anchor_screen: NormalizedScreen
    anchor_shot_path: str | None
    anchor_observed_texts: list[str]
    started_perf: float
    budget: int
    provisional_intent: str
    provisional_clauses: list[str] = field(default_factory=list)
    clause_cursor: int = 0
    trail: list[SpeculativeStepRecord] = field(default_factory=list)
    observed_screens: list[NormalizedScreen] = field(default_factory=list)
    finished_perf: float | None = None
    closed: bool = False

    def current_clause(self) -> str | None:
        if self.provisional_clauses:
            if self.clause_cursor < len(self.provisional_clauses):
                return self.provisional_clauses[self.clause_cursor]
            return None
        return self.provisional_intent or None

    def advance_clause_after_observation(self, screen: NormalizedScreen) -> None:
        if not self.trail or not self.provisional_clauses:
            return
        last = self.trail[-1]
        if last.after_screen is None:
            last.after_screen = screen
        if last.executed and last.after_screen.fingerprint != last.before_screen.fingerprint:
            if self.clause_cursor < len(self.provisional_clauses):
                self.clause_cursor += 1
                next_c = self.current_clause()
                if next_c is not None:
                    self.provisional_intent = next_c

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.executor.shutdown(wait=True)


def build_readonly_manager_snapshot(state: RunState) -> SpeculativeManagerSnapshot:
    """Capture a thread-safe snapshot of `RunState` for background Manager calls."""
    return SpeculativeManagerSnapshot(
        steps=list(state.steps),
        installed_apps=list(state.installed_apps),
        expected_app_bundles=set(state.expected_app_bundles),
        memory=clone_working_memory(state.memory),
        plan=str(state.plan or ""),
        progress_summary=str(state.progress_summary or ""),
        current_subgoal=str(state.current_subgoal or ""),
        previous_screen=state.previous_screen,
        error_history=state.error_history(),
        pending_messages=[m["message"] for m in state.drain_external_messages()],
    )


def apply_decision_semantic_updates(
    agent: HarmonyMobileJevAgent,
    state: RunState,
    dec: LLMDecision,
    *,
    anchor_screen: NormalizedScreen,
) -> None:
    """Apply Manager's returned memory, bindings, and plan text safely on the main thread."""
    if dec.memory:
        state.memory.update(dec.memory)
    add_mem = str(getattr(dec, "add_memory", "") or "").strip()
    if add_mem:
        state.memory.update([add_mem])
    bindings = getattr(dec, "text_bindings", None)
    if isinstance(bindings, dict) and bindings:
        state.memory.bind_texts(bindings)
    agent._last_run_memory = state.memory.snapshot()

    plan = str(getattr(dec, "plan", "") or "").strip()
    subgoal = str(getattr(dec, "subgoal", "") or "").strip()
    if plan:
        state.previous_plan = state.plan
        state.plan = plan
    elif subgoal and not state.plan:
        state.plan = subgoal

    progress = str(getattr(dec, "progress_summary", "") or "").strip()
    if progress:
        state.progress_summary = progress[:300]
    thought = str(getattr(dec, "reasoning", "") or "").strip()
    if thought:
        state.last_thought = thought[:200]
    if subgoal:
        if subgoal != state.current_subgoal:
            state.pending_input_text = None
        state.current_subgoal = subgoal
    new_input = getattr(dec, "input_text", None)
    if new_input:
        state.pending_input_text = str(new_input).strip()[:300]
    if getattr(dec, "action", "") == ActionType.TAP.value and getattr(dec, "target_index", None) is None:
        tap_xy = getattr(dec, "tap_xy", None)
        if tap_xy is not None:
            state.memory.add_coord_hint(
                anchor_screen.foreground_bundle,
                thought or "tap_xy",
                tap_xy[0],
                tap_xy[1],
            )


def replay_checklist_ticks_over_screens(
    state: RunState,
    *,
    anchor_screen: NormalizedScreen,
    anchor_step: int,
    observed_screens: list[NormalizedScreen],
) -> list[dict[str, Any]]:
    """Advance newly compiled checklist items through all screens visited speculatively."""
    ticked_events: list[dict[str, Any]] = []
    if not state.steps_plan:
        return ticked_events

    baseline_fp = anchor_screen.fingerprint
    baseline_sig = compute_page_signature(anchor_screen)
    activation_step = max(0, anchor_step - 1)

    for scr in observed_screens:
        while True:
            unfinished = [it for it in state.steps_plan if it.status not in {"done", "skipped"}]
            if not unfinished:
                break
            cur = unfinished[0]
            if cur.status == "pending":
                cur.status = "in_progress"
                cur.activated_at_step = activation_step
                cur.tick_baseline_fp = baseline_fp
                cur.tick_baseline_sig = baseline_sig
            ticks = tick_due_items(state, scr)
            if not ticks:
                break
            state.pending_input_text = None
            ticked_events.extend(ticks)
            baseline_fp = scr.fingerprint
            baseline_sig = compute_page_signature(scr)
        append_observed_texts(state, scr)
    return ticked_events


def is_direct_action_already_executed(
    spec_trail: list[SpeculativeStepRecord],
    direct_action: AgentAction | None,
    *,
    anchor_screen: NormalizedScreen,
) -> bool:
    """True when Manager's immediate direct_action already ran during speculation."""
    if direct_action is None or not spec_trail:
        return False
    first = spec_trail[0]
    if not first.executed or first.action.action != direct_action.action:
        return False
    if direct_action.action == ActionType.OPEN_APP:
        return bool(direct_action.bundle_name and first.action.bundle_name == direct_action.bundle_name)
    if direct_action.action == ActionType.TAP:
        if direct_action.target_index is not None and first.action.target_index == direct_action.target_index:
            return True
        if direct_action.target_index is not None and first.stable_id:
            dir_el = anchor_screen.find_by_index(direct_action.target_index)
            if dir_el is not None:
                return stable_element_identity(dir_el, anchor_screen) == first.stable_id
        return False
    return direct_action.action in {
        ActionType.SCROLL_DOWN,
        ActionType.SCROLL_UP,
        ActionType.SWIPE_LEFT,
        ActionType.SWIPE_RIGHT,
    }


def evaluate_speculation_alignment(
    state: RunState,
    *,
    session: SpeculativeInitSession,
    current_screen: NormalizedScreen,
    replayed_ticks: list[dict[str, Any]],
    direct_action: AgentAction | None,
) -> tuple[str, bool, int]:
    """Return `(outcome, direct_action_already_done, rollback_depth)`."""
    if not session.trail:
        return "hit", False, 0

    direct_done = is_direct_action_already_executed(
        session.trail,
        direct_action,
        anchor_screen=session.anchor_screen,
    )
    if (
        not direct_done
        and direct_action is not None
        and direct_action.action == ActionType.OPEN_APP
        and direct_action.bundle_name
        and current_screen.foreground_bundle
        and current_screen.foreground_bundle.strip().lower() == str(direct_action.bundle_name).strip().lower()
    ):
        direct_done = True
    transitions = sum(
        1
        for rec in session.trail
        if rec.executed and rec.after_screen is not None and rec.after_screen.fingerprint != rec.before_screen.fingerprint
    )
    if current_screen.fingerprint == session.anchor_screen.fingerprint or transitions == 0:
        return "hit", direct_done, 0
    if replayed_ticks or direct_done:
        return "hit", direct_done, 0

    allowed_bundles = set(state.expected_app_bundles) | set(state.confirmed_non_drift_bundles)
    for item in state.steps_plan:
        if isinstance(item.tick_rule, dict) and item.tick_rule.get("type") == "app_visited":
            b = str(item.tick_rule.get("bundle") or "").strip()
            if b:
                allowed_bundles.add(b)
    if allowed_bundles and current_screen.foreground_bundle and current_screen.foreground_bundle not in allowed_bundles:
        return "miss", False, transitions

    cue_terms: list[str] = []
    for item in state.steps_plan:
        if item.status in {"done", "skipped"}:
            continue
        cue_terms.extend(extract_target_literals(item.intent or ""))
        cue_terms.extend(t for t in extract_goal_terms(item.intent or "") if len(t) >= 2)
        if isinstance(item.tick_rule, dict) and item.tick_rule.get("text"):
            cue_terms.append(str(item.tick_rule["text"]))
    if direct_action is not None and direct_action.note:
        cue_terms.extend(extract_target_literals(direct_action.note))
    cue_set = {c.strip() for c in cue_terms if c and len(c.strip()) >= 2}

    clicked_text = " ".join(rec.target_label for rec in session.trail if rec.target_label)
    if any(literal_matches_text(c, clicked_text) for c in cue_set):
        return "hit", False, 0
    if any(_find_visible_element(current_screen, c, include_editable=True) is not None for c in cue_set):
        return "hit", False, 0
    return "miss", False, transitions


__all__ = [
    "SpeculativeInitSession",
    "SpeculativeManagerSnapshot",
    "SpeculativeStepRecord",
    "apply_decision_semantic_updates",
    "build_readonly_manager_snapshot",
    "clone_working_memory",
    "evaluate_speculation_alignment",
    "extract_provisional_nav_clauses",
    "extract_provisional_nav_intent",
    "is_direct_action_already_executed",
    "is_speculative_action_safe",
    "provisional_checklist_item",
    "replay_checklist_ticks_over_screens",
]
