"""Pluggable single-action executor backends for the Manager–Executor loop.

- `JevBackend`: default executor. Jev is a fast, stateless choice model that takes ONE
  atomic subgoal + the current candidate element table and returns one action + target
  + calibrated confidence + explicit abstain reason. It never loops, never plans, and
  never decides task completion.
- `LlmBackend`: Mobilerun-style single-action LLM executor used as a fallback when Jev
  is unavailable / errors / abstains repeatedly (run-level circuit breaker decides).
"""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..cognition.criteria import (
    build_jev_candidates,
    resolve_jev_max_candidates,
    resolve_jev_max_elements,
)
from ..cognition.jev_client import JevClientError, make_choice
from ..cognition.llm_client import LLMClientError
from ..cognition.router import ProgressWatchdog
from ..core.intent import extract_input_text_from_goal, extract_target_literals, literal_matches_text
from ..core.models import (
    ActionType,
    AgentAction,
    NormalizedScreen,
    UIElement,
    compact_pipe_text,
    compute_page_signature,
)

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


_HEX_PTR_RE = re.compile(r"@0x[0-9a-fA-F]+")


def stable_element_identity(el: UIElement, screen: NormalizedScreen) -> str:
    """Stable target identity surviving minor index shifts across renders.

    Uses `(role, mode, normalized_label_or_id, quantized_pos_cluster)` rather than
    transient `target_index` or unstable ArkUI `View(...)@0x...` pointer suffixes.
    """
    role = (el.node_type or "Node").split(".")[-1]
    mode = "input" if el.editable else "tap"
    raw_lbl = (el.text or el.description or "").strip()
    if raw_lbl:
        lbl = compact_pipe_text(raw_lbl, max_len=36).lower()
    else:
        lbl = _HEX_PTR_RE.sub("", str(el.element_id or "")).strip().lower()[:24] or "(icon)"
    w = max(1, int(screen.screen_width or 1260))
    h = max(1, int(screen.screen_height or 2844))
    cx, cy = el.bounds.center
    qx = max(0, min(19, (cx * 20) // w))
    qy = max(0, min(19, (cy * 20) // h))
    return f"{role}|{mode}|{lbl}|@{qx},{qy}"


@dataclass
class JevRanking:
    """One Jev response's full candidate ranking, stored by stable element identity.

    Jev returns calibrated probabilities over every candidate for free; keeping them
    lets a later step (or a same-step mismatch fallback) pick the next-best candidate
    without paying another Jev round-trip.
    """

    fingerprint: str
    page_sig: str
    item_key: str
    ranked: list[tuple[str, float]] = field(default_factory=list)
    action_probs: dict[str, float] = field(default_factory=dict)
    created_step: int = 0
    tried_stable_ids: set[str] = field(default_factory=set)
    reuses: int = 0


def build_jev_ranking(
    *,
    screen: NormalizedScreen,
    item_key: str,
    step_num: int,
    target_probs: dict[str, float],
    action_probs: dict[str, float],
    chosen_target_index: int | None = None,
) -> JevRanking | None:
    """Convert a `target` question's probability map into a stable-id ranking.

    `chosen_target_index` is the target this same response is about to execute; it is
    recorded as already tried so a later reuse walks past it instead of re-picking
    `ranked[0]`. Returns None when the response carried no usable probabilities (e.g. the
    API omitted them, or the token-budget retry shrank the candidate set to a subset).
    """
    if not target_probs:
        return None
    by_index = {el.index: el for el in screen.elements if el.clickable or el.editable}
    best: dict[str, float] = {}
    for key, prob in target_probs.items():
        if not str(key).isdigit():
            continue
        el = by_index.get(int(key))
        if el is None:
            continue
        sid = stable_element_identity(el, screen)
        best[sid] = max(best.get(sid, 0.0), float(prob))
    if not best:
        return None
    ranked = sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))
    tried: set[str] = set()
    chosen = by_index.get(chosen_target_index) if chosen_target_index is not None else None
    if chosen is not None:
        tried.add(stable_element_identity(chosen, screen))
    return JevRanking(
        fingerprint=screen.fingerprint,
        page_sig=compute_page_signature(screen),
        item_key=item_key,
        ranked=ranked,
        action_probs=dict(action_probs),
        created_step=step_num,
        tried_stable_ids=tried,
    )


def resolve_ranked_pick(
    ranking: JevRanking,
    *,
    screen: NormalizedScreen,
    excluded: set[int],
    extra_tried: set[str],
    require_non_editable: bool = True,
) -> tuple[int, float] | None:
    """Return `(element_index, probability)` for the best untried candidate still on screen.

    An identity that matches more than one element is skipped rather than guessed: two
    rows sharing a label and a quantized position bucket cannot be told apart safely.
    """
    buckets: dict[str, list[UIElement]] = {}
    for el in screen.elements:
        if el.clickable or el.editable:
            buckets.setdefault(stable_element_identity(el, screen), []).append(el)
    for sid, prob in ranking.ranked:
        if sid in extra_tried:
            continue
        hits = buckets.get(sid) or []
        if len(hits) != 1:
            continue
        el = hits[0]
        if el.index in excluded:
            continue
        if require_non_editable and el.editable:
            continue
        return el.index, prob
    return None


def _excluded_targets(state: RunState, screen: NormalizedScreen) -> set[int]:
    """Avoid repeating immediately useless or failed TAP targets by index + stable identity."""
    excluded: set[int] = set()
    if not state.steps:
        return excluded

    ineffective_stable_ids: set[str] = set()
    hist_by_step = {
        int(item["step"]): item
        for item in (state.action_history or [])
        if isinstance(item, dict) and item.get("step") is not None
    }
    cur_sig = compute_page_signature(screen)

    last = state.steps[-1]
    if last.screen_fingerprint == screen.fingerprint and last.action.action == ActionType.TAP:
        if last.action.target_index is not None:
            excluded.add(last.action.target_index)
        h_last = hist_by_step.get(last.step)
        if h_last and h_last.get("stable_id"):
            ineffective_stable_ids.add(str(h_last["stable_id"]))

    # Exclude failed TAPs or non-progress TAPs on the same screen/page signature
    recent_steps = state.steps[-6:]
    for offset, st in enumerate(recent_steps):
        if st.action.action != ActionType.TAP:
            continue
        failed = (not st.executed) or bool(st.error)
        next_same_fp = (
            offset + 1 < len(recent_steps)
            and recent_steps[offset + 1].screen_fingerprint == st.screen_fingerprint
        )
        same_context = (
            st.screen_fingerprint == screen.fingerprint
            or (
                st.foreground_bundle == screen.foreground_bundle
                and (
                    (failed and offset >= len(recent_steps) - 2)
                    or (cur_sig != "generic" and (hist_by_step.get(st.step) or {}).get("page_sig") == cur_sig)
                )
            )
        )
        if not same_context:
            continue
        if failed or next_same_fp:
            if st.screen_fingerprint == screen.fingerprint and st.action.target_index is not None:
                excluded.add(st.action.target_index)
            h_item = hist_by_step.get(st.step)
            if h_item and h_item.get("stable_id"):
                ineffective_stable_ids.add(str(h_item["stable_id"]))

    if ineffective_stable_ids:
        for el in screen.elements:
            if (el.clickable or el.editable) and stable_element_identity(el, screen) in ineffective_stable_ids:
                excluded.add(el.index)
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
        editable_els = [e for e in screen.elements if e.editable and e.index not in excluded]
        need_input = bool(input_text and editable_els)

        # Option A: clean structural leaves up to JEV_MAX_CANDIDATES (default 50), no heuristic shrinkage/scoring.
        # On >50 screens, literal matches are prioritized in this single batch; BLOCKED escalates to Manager.
        max_items = resolve_jev_max_candidates()
        interactive_criteria = build_jev_candidates(
            screen,
            max_items=max_items,
            goal=subgoal,
            visited_targets=visited_targets,
            excluded_indices=excluded,
            compact=True,
            max_text_len=36,
        )

        cache_key = (
            subgoal,
            screen.fingerprint,
            compute_page_signature(screen),
            input_text or "",
        )
        if (
            getattr(agent, "jev_reuse", False)
            and getattr(agent, "jev_ranking_cache", False)
            and not need_input
        ):
            entry = state.jev_ranking_cache.get(cache_key)
            if entry is not None and entry.reuses < int(getattr(agent, "jev_reuse_max", 2)):
                pick = resolve_ranked_pick(
                    entry,
                    screen=screen,
                    excluded=excluded,
                    extra_tried=entry.tried_stable_ids,
                )
                if pick is not None:
                    idx, prob = pick
                    el = screen.find_by_index(idx)
                    if el is not None:
                        entry.reuses += 1
                        entry.tried_stable_ids.add(stable_element_identity(el, screen))
                        state.metrics["jev_reused_steps"] = (
                            int(state.metrics.get("jev_reused_steps", 0)) + 1
                        )
                        state.last_decision_source = "jev_reused"
                        return BackendDecision(
                            action=AgentAction(
                                action=ActionType.TAP,
                                target_index=idx,
                                confidence=prob,
                                source="jev",
                                note=f"jev_reuse:{subgoal[:32]}"[:80],
                            ),
                            backend=self.name,
                            abstain=False,
                            confidence=prob,
                            confidence_raw=prob,
                            selected_label=el.to_jev_label(max_text_len=18),
                            latency_ms=0.0,
                            jev_tokens=0,
                            description=f"Jev ranking reused (#{entry.reuses}) target={idx}",
                            raw_action={
                                "action": ActionType.TAP.value,
                                "target_index": idx,
                                "confidence": prob,
                                "reused": True,
                                "reuse_of_step": entry.created_step,
                            },
                        )

        # Diagnostic only: do NOT hard-abstain Jev before asking it; let Jev return TAP/SCROLL/BACK/BLOCKED.
        literal_tokens = extract_target_literals(subgoal)
        literal_missing_diag = False
        if literal_tokens and interactive_criteria and not need_input:
            label_blob = " ".join(interactive_criteria.values())
            literal_missing_diag = not any(literal_matches_text(tok, label_blob) for tok in literal_tokens)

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
        jev_max_elements = resolve_jev_max_elements(default=8 if has_target_q else 12)
        state_payload: dict[str, Any] = {
            "goal": subgoal[:180],
            "screen": screen.to_jev_state(
                max_elements=jev_max_elements,
                max_text_len=24,
                priority_indices=None if has_target_q else prio_indices,
                exclude_indices=prio_indices if has_target_q else None,
            ),
        }
        if literal_missing_diag:
            state_payload["candidate_note"] = "literal_not_in_batch"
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

        state.metrics["jev_calls"] = int(state.metrics.get("jev_calls", 0)) + 1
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

        t_res = jev_resp.choices.get("target")
        target_probs = dict(t_res.probabilities) if t_res is not None else {}
        action_probs = dict(act_res.probabilities) if act_res is not None else {}
        ranking_on = bool(getattr(agent, "jev_ranking_cache", False))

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
                # Gated: _emit_jev_telemetry reads raw_action, so an always-populated
                # abstain payload would change the emitted event on a default run.
                raw_action=(
                    {
                        "action": chosen_act,
                        "target_index": None,
                        "confidence": confidence,
                        "target_probs": target_probs,
                        "action_probs": action_probs,
                    }
                    if ranking_on
                    else {}
                ),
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

        # Cached only once the executed target is known, so reuse can skip past it. Abstain
        # paths above return first: they escalate to the Manager, which clears the cache.
        if ranking_on:
            ranking = build_jev_ranking(
                screen=screen,
                item_key=f"{subgoal}|{input_text or ''}",
                step_num=step_num,
                target_probs=target_probs,
                action_probs=action_probs,
                chosen_target_index=target_idx,
            )
            if ranking is not None:
                state.jev_ranking_cache[cache_key] = ranking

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
            raw_action=(
                {
                    "action": chosen_act,
                    "target_index": target_idx,
                    "confidence": confidence,
                    "target_probs": target_probs,
                    "action_probs": action_probs,
                }
                if ranking_on
                else {"action": chosen_act, "target_index": target_idx, "confidence": confidence}
            ),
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
]
