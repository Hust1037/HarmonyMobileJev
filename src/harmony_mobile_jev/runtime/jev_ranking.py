"""Jev candidate probability ranking cache, target exclusion, and UI diff helpers."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..core.models import (
    ActionType,
    AgentAction,
    NormalizedScreen,
    UIElement,
    compact_pipe_text,
    compute_page_signature,
)
from ..core.screen_format import apply_borrowed_jev_label, infer_borrowed_text_map

if TYPE_CHECKING:
    from .run_state import RunState

_HEX_PTR_RE = re.compile(r"@0x[0-9a-fA-F]+")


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


def resolve_jev_chosen_target(
    *,
    chosen_act: str,
    t_res: Any,
    interactive_criteria: dict[str, str],
    screen: NormalizedScreen,
    editable_els: list[UIElement],
    confidence: float,
) -> tuple[int | None, float, str, str | None]:
    """Resolve Jev target element & adjust confidence/editability."""
    if chosen_act not in {
        ActionType.TAP.value,
        ActionType.LONG_PRESS.value,
        ActionType.TYPE_TEXT.value,
    }:
        return None, confidence, "", None
    target_idx: int | None = None
    if t_res is not None:
        if t_res.choice.isdigit():
            target_idx = int(t_res.choice)
            confidence = min(confidence, t_res.confidence)
        else:
            return None, confidence, "", "unsupported_target"
    elif len(interactive_criteria) == 1:
        only_key = next(iter(interactive_criteria))
        if only_key.isdigit():
            target_idx = int(only_key)
    if target_idx is None:
        return None, confidence, "", "missing_target"
    picked = screen.find_by_index(target_idx)
    if picked is None or not (picked.clickable or picked.editable):
        return None, confidence, "", "invalid_target"
    if chosen_act == ActionType.TYPE_TEXT.value:
        if not picked.editable:
            if editable_els:
                target_idx = editable_els[0].index
            else:
                return None, confidence, "", "no_editable_target"
        picked = screen.find_by_index(target_idx) or picked
    raw_lbl = picked.to_jev_label(max_text_len=24)
    if not (picked.text or picked.hint or picked.description or "").strip():
        raw_lbl = apply_borrowed_jev_label(raw_lbl, picked, infer_borrowed_text_map(screen))
    return target_idx, confidence, raw_lbl, None


_PUA_GLYPH_RE = re.compile(r"[\ue000-\uf8ff]+")


def _strip_pua_text(text: str) -> str:
    cleaned = _PUA_GLYPH_RE.sub("", text or "")
    cleaned = re.sub(r"[\s,，|/·•]+", " ", cleaned).strip(" ,，|/·•")
    return cleaned


def stable_element_identity(el: UIElement, screen: NormalizedScreen) -> str:
    """Stable target identity surviving minor index shifts and iconfont PUA glyph toggles."""
    role = (el.node_type or "Node").split(".")[-1]
    mode = "input" if el.editable else "tap"
    raw_lbl = (el.text or el.description or "").strip()
    if raw_lbl:
        norm_lbl = _strip_pua_text(raw_lbl) or raw_lbl
        lbl = compact_pipe_text(norm_lbl, max_len=36).lower()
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
    """One Jev response's full candidate ranking, stored by stable element identity."""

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
    """Convert a `target` probability map into a stable-id ranking."""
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
    """Return `(element_index, probability)` for the best untried candidate still on screen."""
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


def _excluded_targets(state: RunState, screen: NormalizedScreen, subgoal: str = "") -> set[int]:
    """Avoid repeating immediately useless, blind-spot, or already-selected tab TAP targets."""
    excluded: set[int] = set()
    hist_by_step = {
        int(item["step"]): item
        for item in (state.action_history or [])
        if isinstance(item, dict) and item.get("step") is not None
    }
    cur_sig = compute_page_signature(screen)
    ineffective_stable_ids: set[str] = set()

    if state.steps:
        last = state.steps[-1]
        if last.screen_fingerprint == screen.fingerprint and last.action.action == ActionType.TAP:
            if last.action.target_index is not None:
                excluded.add(last.action.target_index)
            h_last = hist_by_step.get(last.step)
            if h_last and h_last.get("stable_id"):
                ineffective_stable_ids.add(str(h_last["stable_id"]))

        recent_steps = state.steps[-8:]
        for offset, st in enumerate(recent_steps):
            if st.action.action != ActionType.TAP:
                continue
            failed = (not st.executed) or bool(st.error)
            next_same_fp = (
                offset + 1 < len(recent_steps)
                and recent_steps[offset + 1].screen_fingerprint == st.screen_fingerprint
            )
            into_blind_spot = (
                st.element_count >= 5
                and offset + 1 < len(recent_steps)
                and recent_steps[offset + 1].foreground_bundle == st.foreground_bundle
                and recent_steps[offset + 1].element_count <= 2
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
            if failed or next_same_fp or into_blind_spot:
                if st.screen_fingerprint == screen.fingerprint and st.action.target_index is not None:
                    excluded.add(st.action.target_index)
                h_item = hist_by_step.get(st.step)
                if h_item and h_item.get("stable_id"):
                    ineffective_stable_ids.add(str(h_item["stable_id"]))

        # Also exclude any target tapped >=2 times recently on the same page_sig/layout
        # even if countdowns/tickers mutate the full-screen fingerprint.
        recent_same_ctx_taps: dict[str, int] = {}
        for h_item in state.action_history[-6:]:
            if not isinstance(h_item, dict) or h_item.get("act") != ActionType.TAP.value:
                continue
            sid = str(h_item.get("stable_id") or "")
            h_sig = str(h_item.get("page_sig") or "")
            if sid and cur_sig != "generic" and h_sig == cur_sig:
                recent_same_ctx_taps[sid] = recent_same_ctx_taps.get(sid, 0) + 1
        for sid, cnt in recent_same_ctx_taps.items():
            if cnt >= 2:
                ineffective_stable_ids.add(sid)

    ledger = getattr(state, "transition_ledger", None)
    cur_step = int(getattr(state, "step_number", 0) or len(state.steps))
    toggled_centers: list[tuple[int, int]] = []
    if ledger is not None:
        ineffective_stable_ids.update(ledger.oscillating_stable_ids(screen, cur_sig, current_step=cur_step))
        ineffective_stable_ids.update(ledger.noop_stable_ids(screen, cur_sig))
        ineffective_stable_ids.update(ledger.blind_stable_ids(screen, cur_sig))
        ineffective_stable_ids.update(ledger.toggled_stable_ids(screen, cur_sig, current_step=cur_step))
        toggled_centers = ledger.toggled_centers(screen, cur_sig, current_step=cur_step)

    if ineffective_stable_ids or ledger is not None:
        center_tol = max(48, int((screen.screen_height or 2400) * 0.025))
        for el in screen.elements:
            if not (el.clickable or el.editable):
                continue
            sid = stable_element_identity(el, screen)
            if sid in ineffective_stable_ids:
                excluded.add(el.index)
            elif ledger is not None and ledger.is_cross_owner_cooldown(sid, "jev", cur_step, page_sig=cur_sig):
                excluded.add(el.index)
            elif toggled_centers and not el.editable:
                cx, cy = el.bounds.center
                if any(abs(cx - tx) <= center_tol and abs(cy - ty) <= center_tol for tx, ty in toggled_centers):
                    excluded.add(el.index)

    if subgoal and not re.search(r"(?:标签|页签|tab|切换|分类)", subgoal, re.IGNORECASE):
        from ..cognition.criteria_ranking import extract_goal_ordinal

        if extract_goal_ordinal(subgoal) is not None:
            selected_tabs = [
                el.index
                for el in screen.elements
                if el.clickable and not el.editable and el.selected and screen.is_horizontal_tab_like(el)
            ]
            if selected_tabs and any(
                (el.clickable or el.editable) and el.index not in excluded and el.index not in selected_tabs
                for el in screen.elements
            ):
                excluded.update(selected_tabs)

    return excluded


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

    added = [_label(cur_map[i]) for i in sorted(cur_map.keys() - prev_map.keys())][:8]
    removed = [_label(prev_map[i]) for i in sorted(prev_map.keys() - cur_map.keys())][:8]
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


def compute_top2_margin(probs: dict[str, float] | None) -> float | None:
    """Return top-1 minus top-2 probability margin when >= 2 candidates are scored."""
    if not probs or len(probs) < 2:
        return None
    top = sorted((float(v) for v in probs.values()), reverse=True)
    return max(0.0, top[0] - top[1])


def evaluate_jev_confidence_gate(
    *,
    chosen_act: str,
    act_conf: float,
    action_probs: dict[str, float],
    target_conf: float | None,
    target_probs: dict[str, float],
    target_count: int,
    picked_element: UIElement | None,
    dense_grid_cells: int,
    base_thresh: float,
) -> tuple[str | None, float | None, float | None]:
    """Evaluate calibrated N-diluted confidence & Top-1/Top-2 margin for dense UIs.

    Allows clearly separated choices whose probability is diluted across many candidates,
    while rejecting near-uniform guesses and Top-1/Top-2 ties on dense icon/card screens.
    Returns `(abstain_reason_or_None, action_margin, target_margin)`.
    """
    act_margin = compute_top2_margin(action_probs)
    target_margin = compute_top2_margin(target_probs)

    thresh = max(0.05, min(0.95, float(base_thresh or 0.35)))
    if act_conf < thresh:
        return "low_confidence", act_margin, target_margin
    if act_margin is not None and act_margin < 0.06 and act_conf < 0.48:
        return "ambiguous_action", act_margin, target_margin

    needs_target = chosen_act in {
        ActionType.TAP.value,
        ActionType.LONG_PRESS.value,
        ActionType.TYPE_TEXT.value,
    }
    if needs_target and target_conf is not None and target_count >= 2:
        uniform_p = 1.0 / max(2, target_count)
        noise_floor = min(thresh, max(0.08, 2.2 * uniform_p))
        if target_conf < noise_floor:
            return "low_confidence", act_margin, target_margin

        is_dense = target_count >= 12 or dense_grid_cells >= 10
        picked_unnamed = bool(
            picked_element is not None
            and not (picked_element.text or picked_element.description).strip()
        )
        if target_conf < thresh:
            if chosen_act != ActionType.TAP.value:
                return "low_confidence", act_margin, target_margin
            if is_dense and picked_unnamed and target_conf < max(0.28, thresh * 0.8):
                return "low_confidence", act_margin, target_margin
            req_margin = max(0.10 if is_dense else 0.06, min(0.14, 2.2 * uniform_p))
            if is_dense and picked_unnamed:
                req_margin = min(0.16, req_margin + 0.02)
            if target_margin is None or target_margin < req_margin:
                return "ambiguous_target", act_margin, target_margin
        elif target_margin is not None:
            if is_dense and target_margin < 0.08 and target_conf < 0.50:
                return "ambiguous_target", act_margin, target_margin
            if target_margin < 0.04 and target_conf < 0.45:
                return "ambiguous_target", act_margin, target_margin

    return None, act_margin, target_margin


def build_jev_raw_action(
    *,
    action: str,
    target_index: int | None,
    confidence: float,
    ranking_on: bool,
    target_probs: dict[str, float],
    action_probs: dict[str, float],
    act_margin: float | None = None,
    target_margin: float | None = None,
) -> dict[str, Any]:
    """Assemble compact `raw_action` metadata for telemetry and ranking reuse."""
    raw: dict[str, Any] = {
        "action": action,
        "target_index": target_index,
        "confidence": confidence,
    }
    if ranking_on:
        raw["target_probs"] = target_probs
        raw["action_probs"] = action_probs
    if act_margin is not None and ranking_on:
        raw["action_margin"] = round(act_margin, 4)
    if target_margin is not None:
        raw["target_margin"] = round(target_margin, 4)
    return raw


def describe_action_for_ledger(action: AgentAction, screen: NormalizedScreen | None = None) -> str:
    if action.action == ActionType.TAP and action.target_index is not None and screen is not None:
        el = screen.find_by_index(action.target_index)
        label = (el.text or el.description or el.element_id or "").strip() if el is not None else ""
        return f"TAP({action.target_index}{':' + label[:20] if label else ''})"
    return action.action.value
