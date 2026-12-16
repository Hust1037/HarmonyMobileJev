"""Pluggable single-action executor backends for the Manager–Executor loop.

- `JevBackend`: default executor. Jev is a fast, stateless choice model that takes ONE
  atomic subgoal + the current candidate element table and returns one action + target
  + calibrated confidence + explicit abstain reason. It never loops, never plans, and
  never decides task completion.
- `LlmBackend`: Mobilerun-style single-action LLM executor used as a fallback when Jev
  is unavailable / errors / abstains repeatedly (run-level circuit breaker decides).
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..cognition.criteria import (
    build_interactive_criteria,
    is_top_search_candidate,
    select_focused_max_items,
)
from ..cognition.jev_client import JevClientError, make_choice
from ..cognition.llm_client import LLMClientError
from ..cognition.router import ProgressWatchdog
from ..core.intent import extract_input_text_from_goal, extract_target_literals, literal_matches_text
from ..core.models import ActionType, AgentAction, NormalizedScreen

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent
    from .run_state import RunState


@dataclass
class BackendDecision:
    """Outcome of one single-action executor backend call (before device execution)."""

    action: AgentAction | None = None
    backend: str = "jev"
    abstain: bool = False
    abstain_reason: str = ""
    error: str | None = None
    confidence: float = 0.0
    selected_label: str = ""
    confidence_raw: float = 0.0
    latency_ms: float = 0.0
    server_latency_ms: float | None = None
    jev_tokens: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    description: str = ""
    thought: str = ""
    raw_action: dict[str, Any] = field(default_factory=dict)


def _excluded_targets(state: RunState, screen: NormalizedScreen) -> set[int]:
    """Avoid immediately repeating a TAP that did not change the screen."""
    excluded: set[int] = set()
    if not state.steps:
        return excluded
    last = state.steps[-1]
    if (
        last.screen_fingerprint == screen.fingerprint
        and last.action.action == ActionType.TAP
        and last.action.target_index is not None
    ):
        excluded.add(last.action.target_index)
    # Exclude repeated identical failed targets within the same screen
    failed_taps = [
        s.action.target_index
        for s in state.steps
        if s.screen_fingerprint == screen.fingerprint
        and s.action.action == ActionType.TAP
        and s.action.target_index is not None
        and (not s.executed or bool(s.error))
    ]
    excluded.update(i for i in failed_taps if i is not None)
    return excluded


class JevBackend:
    """Stateless single-action executor powered by the Jev choice model."""

    name = "jev"

    def decide(
        self,
        *,
        agent: HarmonyMobileJevAgent,
        state: RunState,
        screen: NormalizedScreen,
        subgoal: str,
        input_text: str | None,
        step_num: int,
        shot_path: str | None,
    ) -> BackendDecision:
        served = datetime_ms()
        if agent.jev is None:
            return BackendDecision(
                backend=self.name,
                error="Jev client is not configured",
                abstain=True,
                abstain_reason="unsupported",
            )

        input_text = input_text or extract_input_text_from_goal(subgoal)
        excluded = _excluded_targets(state, screen)
        visited_targets = [s.target_label for s in state.steps if s.target_label]
        boost_search = any(
            kw in (subgoal or "").lower()
            for kw in ("搜索", "检索", "搜索框", "搜索栏", "输入框", "输入", "search", "type", "query")
        )
        editable_els = [e for e in screen.elements if e.editable and e.index not in excluded]
        need_input = bool(input_text and editable_els)

        max_items = select_focused_max_items(
            screen,
            subgoal,
            base_max=32,
            excluded_indices=excluded,
            need_input=need_input,
            boost_search_ui=boost_search,
        )
        interactive_criteria = build_interactive_criteria(
            screen,
            max_items=max_items,
            goal=subgoal,
            visited_targets=visited_targets,
            excluded_indices=excluded,
            boost_search_ui=boost_search,
            compact=True,
            query_subject=input_text or "",
        )

        literal_tokens = extract_target_literals(subgoal)
        if literal_tokens and interactive_criteria and not need_input:
            label_blob = " ".join(interactive_criteria.values())
            if not any(literal_matches_text(tok, label_blob) for tok in literal_tokens):
                return BackendDecision(
                    backend=self.name,
                    abstain=True,
                    abstain_reason="literal_not_in_candidates",
                    confidence=0.0,
                    latency_ms=max(0.0, datetime_ms() - served),
                )

        action_criteria: dict[str, str] = {}
        if interactive_criteria:
            action_criteria[ActionType.TAP.value] = "Tap target"
        if need_input:
            action_criteria[ActionType.TYPE_TEXT.value] = f"Type '{input_text[:16]}'"
        action_criteria[ActionType.SCROLL_DOWN.value] = "Scroll down"
        action_criteria[ActionType.SCROLL_UP.value] = "Scroll up"
        action_criteria[ActionType.BACK.value] = "Back"
        action_criteria["BLOCKED"] = "Blocked / cannot locate target; abstain"

        questions: dict[str, dict[str, Any]] = {
            "action": make_choice(f"Goal: {subgoal[:180]}", action_criteria),
        }
        if len(interactive_criteria) >= 2:
            questions["target"] = make_choice(
                "Pick target element for the atomic instruction",
                interactive_criteria,
            )

        prio_indices = {int(k) for k in interactive_criteria if k.isdigit()}
        has_target_q = "target" in questions
        state_payload: dict[str, Any] = {
            "goal": subgoal[:180],
            "screen": screen.to_jev_state(
                max_elements=8 if has_target_q else 12,
                max_text_len=18,
                priority_indices=None if has_target_q else prio_indices,
                exclude_indices=prio_indices if has_target_q else None,
            ),
        }
        recent = agent._compact_recent_actions_for_jev(
            state.steps,
            limit=2,
            current_fingerprint=screen.fingerprint,
            current_element_count=len(screen.elements),
            current_bundle=screen.foreground_bundle,
        )
        if recent:
            state_payload["recent_actions"] = recent
        mem = state.memory.summary_for_jev()
        if mem:
            state_payload["working_memory"] = mem
        if screen.ime_window_visible:
            state_payload["ui_mode"] = "ime_open"
        elif screen.overlay_window_visible or screen.window_count > 1:
            state_payload["ui_mode"] = "modal_open"

        req_id = uuid.uuid4().hex[:10]
        agent._emit_event(
            "jev_request",
            step=step_num,
            subgoal=subgoal,
            candidate_count=len(interactive_criteria),
            action_whitelist=sorted(action_criteria.keys()),
            request_id=req_id,
        )

        try:
            jev_resp = agent._call_jev(state_payload, questions, shot_path)
        except JevClientError as exc:
            return BackendDecision(
                backend=self.name,
                error=str(exc)[:200],
                abstain=False,
                confidence=0.0,
                latency_ms=max(0.0, datetime_ms() - served),
            )
        except Exception as exc:  # defensive: never crash loop on executor parsing issue
            return BackendDecision(
                backend=self.name,
                error=f"Jev invocation failed: {exc}"[:200],
                abstain=False,
                confidence=0.0,
                latency_ms=max(0.0, datetime_ms() - served),
            )

        act_res = jev_resp.choices.get("action")
        chosen_act = act_res.choice if act_res else ""
        confidence = act_res.confidence if act_res else 0.0

        def _abstain(reason: str) -> BackendDecision:
            return BackendDecision(
                backend=self.name,
                abstain=True,
                abstain_reason=reason,
                confidence=confidence,
                confidence_raw=confidence,
                latency_ms=jev_resp.latency_ms,
                server_latency_ms=jev_resp.server_latency_ms,
                jev_tokens=jev_resp.input_tokens,
            )

        if chosen_act == "BLOCKED":
            return _abstain("blocked")
        if chosen_act not in {a.value for a in ActionType}:
            return _abstain("no_action")

        target_idx: int | None = None
        confidence_raw = confidence
        if chosen_act in {ActionType.TAP.value, ActionType.TYPE_TEXT.value}:
            t_res = jev_resp.choices.get("target")
            if t_res is not None:
                if t_res.choice.isdigit():
                    target_idx = int(t_res.choice)
                    confidence = min(confidence, t_res.confidence)
                else:
                    return _abstain("unsupported_target")
            elif len(interactive_criteria) == 1:
                only_key = next(iter(interactive_criteria))
                if only_key.isdigit():
                    target_idx = int(only_key)
            if target_idx is None:
                return _abstain("missing_target")
            picked = screen.find_by_index(target_idx)
            if picked is None or not (picked.clickable or picked.editable):
                return _abstain("invalid_target")
            if chosen_act == ActionType.TYPE_TEXT.value:
                if not picked.editable:
                    if editable_els:
                        target_idx = editable_els[0].index
                    else:
                        return _abstain("no_editable_target")
                picked = screen.find_by_index(target_idx) or picked
            selected_label = picked.to_jev_label(max_text_len=18)
        else:
            selected_label = ""

        # Explicit calibrated abstain threshold (default 0.0 -> only BLOCKED/invalid abstain)
        min_conf = float(getattr(agent, "jev_min_confidence", 0.0) or 0.0)
        if min_conf > 0.0 and confidence < min_conf:
            return _abstain("low_confidence")

        action = AgentAction(
            action=ActionType(chosen_act),
            target_index=target_idx,
            text=input_text if chosen_act == ActionType.TYPE_TEXT.value else None,
            confidence=confidence,
            source="jev",
            note=f"subgoal:{subgoal[:40]}"[:80],
        )
        decision = BackendDecision(
            action=action,
            backend=self.name,
            abstain=False,
            confidence=confidence,
            confidence_raw=confidence_raw,
            selected_label=selected_label,
            latency_ms=jev_resp.latency_ms,
            server_latency_ms=jev_resp.server_latency_ms,
            jev_tokens=jev_resp.input_tokens,
            description=f"Jev chose {chosen_act}"
            + (f" target={target_idx}" if target_idx is not None else ""),
            raw_action={"action": chosen_act, "target_index": target_idx, "confidence": confidence},
        )
        return decision


class LlmBackend:
    """Fallback single-action executor driven by the LLM (Mobilerun ExecutorAgent)."""

    name = "llm"

    def decide(
        self,
        *,
        agent: HarmonyMobileJevAgent,
        state: RunState,
        screen: NormalizedScreen,
        subgoal: str,
        input_text: str | None,
        step_num: int,
        shot_path: str | None,
        fallback_reason: str = "",
    ) -> BackendDecision:
        if agent.llm is None:
            return BackendDecision(backend=self.name, error="LLM client is not configured")
        hint = (
            f"Execute ONLY this single atomic subgoal on the current screen: {subgoal}. "
            "Choose one immediate action and target_index; do not plan multi-step sequences."
        )
        if input_text:
            hint += f" Literal input_text for TYPE_TEXT: {input_text!r}."
        if fallback_reason:
            hint += f" (fallback reason: {fallback_reason})"
        try:
            action, dec = agent._decide_with_llm(
                mode="goal",
                goal=state.goal,
                screen=screen,
                steps=state.steps,
                installed_apps=state.installed_apps,
                shot_path=shot_path,
                hybrid_hint=hint,
                working_memory=state.memory,
                plan_steps=None,
                force_vision=False,
                role="executor",
                expected_app_bundles=state.expected_app_bundles,
                session_summary=state.session_summary,
            )
        except LLMClientError as exc:
            return BackendDecision(backend=self.name, error=str(exc)[:200])
        if action.action == ActionType.DONE:
            return BackendDecision(
                backend=self.name,
                abstain=True,
                abstain_reason="executor_done_refused",
                confidence=0.0,
                llm_input_tokens=dec.input_tokens,
                llm_output_tokens=dec.output_tokens,
                latency_ms=dec.latency_ms,
            )
        if action.action == ActionType.TYPE_TEXT and not action.text:
            action.text = input_text
        if not action.text and input_text and action.action == ActionType.TYPE_TEXT:
            action.text = input_text
        action.source = "llm"
        return BackendDecision(
            action=action,
            backend=self.name,
            confidence=0.90,
            selected_label="",
            latency_ms=dec.latency_ms,
            server_latency_ms=dec.server_latency_ms,
            llm_input_tokens=dec.input_tokens,
            llm_output_tokens=dec.output_tokens,
            description=f"LLM chose {action.action.value}",
            thought=dec.reasoning,
            raw_action=action.to_dict(),
        )


def datetime_ms() -> float:
    return time.perf_counter() * 1000.0


def compare_screens(prev: NormalizedScreen | None, cur: NormalizedScreen) -> dict[str, Any]:
    """Compute a compact deterministic UI diff between two normalized screens."""
    if prev is None:
        return {"added": [], "removed": [], "changed": [], "fingerprint_changed": True}
    prev_map = {el.index: (el.text, el.description, el.checked, el.enabled) for el in prev.elements}
    cur_map = {el.index: (el.text, el.description, el.checked, el.enabled) for el in cur.elements}

    def _label(el_tuple: tuple[str, str, bool, bool]) -> str:
        t = (el_tuple[0] or el_tuple[1] or "").strip()
        return t[:24] or "(unnamed)"

    added = [
        _label(cur_map[i])
        for i in sorted(cur_map.keys() - prev_map.keys())
    ][:8]
    removed = [
        _label(prev_map[i])
        for i in sorted(prev_map.keys() - cur_map.keys())
    ][:8]
    changed = [
        _label(cur_map[i])
        for i in sorted(prev_map.keys() & cur_map.keys())
        if prev_map[i] != cur_map[i]
    ][:8]
    return {
        "added": added,
        "removed": removed,
        "changed": changed,
        "fingerprint_changed": prev.fingerprint != cur.fingerprint,
        "prev_fingerprint": prev.fingerprint,
        "fingerprint": cur.fingerprint,
        "foreground_changed": prev.foreground_bundle != cur.foreground_bundle,
        "prev_bundle": prev.foreground_bundle,
        "bundle": cur.foreground_bundle,
        "element_count": f"{len(prev.elements)}->{len(cur.elements)}",
    }


def format_screen_diff(diff: dict[str, Any]) -> str:
    if not diff.get("fingerprint_changed"):
        return "Screen unchanged (same fingerprint)."
    parts: list[str] = []
    if diff.get("foreground_changed"):
        parts.append(f"app: {diff.get('prev_bundle')} -> {diff.get('bundle')}")
    parts.append(f"elements: {diff.get('element_count')}")
    if diff.get("added"):
        parts.append("added: " + ", ".join(diff["added"]))
    if diff.get("removed"):
        parts.append("removed: " + ", ".join(diff["removed"]))
    if diff.get("changed"):
        parts.append("changed: " + ", ".join(diff["changed"]))
    return "; ".join(parts)


def describe_action_for_ledger(action: AgentAction, screen: NormalizedScreen | None = None) -> str:
    if action.action == ActionType.TAP and action.target_index is not None and screen is not None:
        el = screen.find_by_index(action.target_index)
        label = (el.text or el.description or el.element_id or "").strip() if el is not None else ""
        return f"TAP({action.target_index}{':' + label[:20] if label else ''})"
    return action.action.value


# Re-export helper for tests/backends
__all__ = [
    "BackendDecision",
    "JevBackend",
    "LlmBackend",
    "compare_screens",
    "describe_action_for_ledger",
    "format_screen_diff",
    "ProgressWatchdog",
    "is_top_search_candidate",
]
