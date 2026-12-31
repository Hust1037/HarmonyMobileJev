"""Node-level geometry filtering, hoisting, and candidate sampling for HarmonyOS UI trees."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from ..core.models import Bounds, UIElement
from ..core.screen_format import _is_synthetic_element_id
from .sanitizer import (
    _NOISE_TEXT_VALUES,
    CLICKABLE_HINT_TYPES,
    EDITABLE_TYPES,
    LAYOUT_CONTAINER_TYPES,
    SYSTEM_OVERLAY_TEXTS,
    _as_bool,
    _collect_descendant_text,
    _count_interactive_descendants,
    _has_interactive_descendant,
    parse_bounds,
)


def _most_inside(outer: Bounds, inner: Bounds, *, ratio: float = 0.85) -> bool:
    if inner.area <= 0:
        return False
    ix = max(0, min(outer.right, inner.right) - max(outer.left, inner.left))
    iy = max(0, min(outer.bottom, inner.bottom) - max(outer.top, inner.top))
    return ix * iy >= ratio * inner.area


def _is_modal_container_type(node_type: str) -> bool:
    if node_type == "MenuItem":
        return False
    low = (node_type or "").lower()
    return node_type == "Menu" or any(k in low for k in ("dialog", "popup", "modal", "sheet", "alert"))


def _max_visible_child_area_ratio(node: dict[str, Any], parent_b: Bounds) -> float:
    if parent_b.area <= 0:
        return 0.0
    max_ch = 0
    for ch in node.get("children") or []:
        if not isinstance(ch, dict):
            continue
        cattrs = ch.get("attributes") or {}
        if not _as_bool(cattrs.get("visible"), default=True):
            continue
        cb = parse_bounds(cattrs.get("bounds"))
        if cb is not None and cb.area > max_ch:
            max_ch = cb.area
    return max_ch / float(parent_b.area)


def _head_mid_tail_sample(pool: list[int], cap: int) -> list[int]:
    if cap <= 0 or not pool:
        return []
    if len(pool) <= cap:
        return list(pool)
    if cap <= 2:
        return list(pool[:cap])
    tail_n = min(max(2, cap // 4), len(pool) // 3)
    head_n = min(max(2, cap // 3), len(pool) - tail_n)
    mid_n = max(0, cap - head_n - tail_n)
    out = list(pool[:head_n])
    if mid_n > 0:
        mid_pool = pool[head_n : len(pool) - tail_n]
        if len(mid_pool) <= mid_n:
            out.extend(mid_pool)
        else:
            step = len(mid_pool) / float(mid_n)
            out.extend(mid_pool[min(len(mid_pool) - 1, int(i * step))] for i in range(mid_n))
    if tail_n > 0:
        out.extend(pool[-tail_n:])
    return out


def _sample_candidates(
    candidates: list[dict[str, Any]],
    max_elements: int,
) -> list[dict[str, Any]]:
    """Cap candidates without dropping semantically labeled actionable controls first."""
    if max_elements <= 0 or len(candidates) <= max_elements:
        return list(candidates)
    semantic_interactive: list[int] = []
    static_text: list[int] = []
    other: list[int] = []
    for i, cand in enumerate(candidates):
        is_interactive = bool(cand.get("clickable") or cand.get("editable"))
        has_label = bool(
            str(cand.get("raw_text") or "").strip() or str(cand.get("raw_desc") or "").strip()
        )
        if is_interactive and (has_label or cand.get("editable")):
            semantic_interactive.append(i)
        elif is_interactive:
            other.append(i)
        elif has_label:
            static_text.append(i)
        else:
            other.append(i)
    picked: list[int] = []
    static_reserve = min(len(static_text), max(4, max_elements // 6)) if static_text else 0
    semantic_cap = max(0, max_elements - static_reserve)
    picked.extend(
        semantic_interactive
        if len(semantic_interactive) <= semantic_cap
        else _head_mid_tail_sample(semantic_interactive, semantic_cap)
    )
    remaining = max_elements - len(picked)
    if remaining > 0 and static_text:
        picked.extend(_head_mid_tail_sample(static_text, min(static_reserve, remaining)))
    remaining = max_elements - len(picked)
    if remaining > 0 and other:
        picked.extend(_head_mid_tail_sample(other, remaining))
    remaining = max_elements - len(picked)
    if remaining > 0:
        used = set(picked)
        picked.extend([i for i in range(len(candidates)) if i not in used][:remaining])
    return [candidates[i] for i in sorted(set(picked))]


def _compute_screen_fingerprint(
    fg_bundle: str,
    fg_ability: str,
    elements: list[UIElement],
) -> str:
    """Hash all normalized elements (including lower-screen grids and checked states) into a stable screen fingerprint."""
    fp_parts = [fg_bundle, fg_ability, str(len(elements))] + [
        f"{e.node_type}:{e.text}:{e.hint[:16] + ':' if e.hint else ''}{e.description[:24]}:{e.element_id}:{int(e.clickable)}:{int(e.checked or e.selected)}:{int(e.enabled)}:{e.bounds.left // 48}:{e.bounds.top // 48}"
        for e in elements
    ]
    return hashlib.sha256("|".join(fp_parts).encode("utf-8")).hexdigest()[:16]


def make_candidate_dict(
    *,
    node_type: str,
    raw_text: str,
    raw_desc: str,
    element_id: str,
    bounds: Bounds,
    clickable: bool,
    scrollable: bool,
    editable: bool,
    enabled: bool,
    checked: bool,
    selected: bool,
    bundle_name: str,
    window_id: str,
    post_seq: int,
    raw_hint: str = "",
    cand_uid: int = 0,
    parent_uid: int | None = None,
    explicit_clickable: bool = False,
    is_leaf: bool = True,
    hoisted_text: bool = False,
    long_clickable_only: bool = False,
) -> dict[str, Any]:
    return {
        "node_type": node_type,
        "raw_text": raw_text,
        "raw_desc": raw_desc,
        "raw_hint": raw_hint,
        "element_id": element_id,
        "bounds": bounds,
        "clickable": clickable,
        "scrollable": scrollable,
        "editable": editable,
        "enabled": enabled,
        "checked": checked,
        "selected": selected,
        "bundle_name": bundle_name,
        "window_id": window_id,
        "_post_seq": post_seq,
        "_cand_uid": cand_uid,
        "_parent_uid": parent_uid,
        "_explicit_clickable": explicit_clickable,
        "_is_leaf": is_leaf,
        "_hoisted_text": hoisted_text,
        "_long_clickable_only": long_clickable_only,
    }


_STATE_WIDGET_TYPES = frozenset({
    "Toggle", "Switch", "Checkbox", "CheckBox", "Radio", "RadioButton",
    "ToggleButton", "CheckedTextView",
})
_INDICATOR_PROTECTED_TYPES = frozenset({
    "TextInput", "TextArea", "Search", "SearchField", "SearchView",
    "Checkbox", "CheckBox", "Radio", "RadioButton", "Toggle", "Switch",
    "ToggleButton", "CheckedTextView",
})
_LEAF_ICON_NODE_TYPES = frozenset({
    "Image", "SymbolGlyph", "Path", "Canvas", "SVG", "ImageAnimator",
})


def _has_leaf_icon_descendant(node: dict[str, Any], *, max_depth: int = 3) -> bool:
    """Return True if a clickable container wraps a visible graphic/icon leaf (e.g. `+`, back, more)."""
    def _rec(cur: dict[str, Any], depth: int) -> bool:
        if depth > max_depth:
            return False
        for ch in cur.get("children") or []:
            if not isinstance(ch, dict):
                continue
            attrs = ch.get("attributes") or {}
            if not _as_bool(attrs.get("visible"), default=True):
                continue
            if str(attrs.get("type") or "") in _LEAF_ICON_NODE_TYPES:
                return True
            if _rec(ch, depth + 1):
                return True
        return False

    return _rec(node, 1)


def _collect_descendant_state_flags(
    node: dict[str, Any],
    *,
    max_depth: int = 4,
) -> tuple[bool, bool]:
    """Hoist `checked`/`selected` from visible child state widgets inside a single-control container."""
    hoisted_checked = False
    hoisted_selected = False

    def _rec(cur: dict[str, Any], depth: int) -> None:
        nonlocal hoisted_checked, hoisted_selected
        if depth > max_depth or (hoisted_checked and hoisted_selected):
            return
        for ch in cur.get("children") or []:
            if not isinstance(ch, dict):
                continue
            cattrs = ch.get("attributes") or {}
            if not _as_bool(cattrs.get("visible"), default=True):
                continue
            ctype = str(cattrs.get("type") or "")
            if _as_bool(cattrs.get("checked"), default=False):
                hoisted_checked = True
            if _as_bool(cattrs.get("selected"), default=False):
                hoisted_selected = True
            ch_interactive = (
                _as_bool(cattrs.get("clickable"), default=False)
                or _as_bool(cattrs.get("longClickable"), default=False)
                or _as_bool(cattrs.get("editable"), default=False)
                or ctype in EDITABLE_TYPES
            )
            if ch_interactive and ctype not in _STATE_WIDGET_TYPES:
                continue
            _rec(ch, depth + 1)

    _rec(node, 1)
    return hoisted_checked, hoisted_selected


def filter_unnamed_indicator_clusters(
    candidates: list[dict[str, Any]],
    *,
    screen_w: int,
    screen_h: int,
) -> list[dict[str, Any]]:
    """Drop dense horizontal rows (>=4) of tiny unnamed dot/pagination indicators spaced <=5.5% apart."""
    if len(candidates) < 4:
        return candidates
    max_w = max(24, int(screen_w * 0.08))
    max_h = max(24, int(screen_h * 0.04))
    row_tol = max(24, int(screen_h * 0.015))
    max_dx = max(24, int(screen_w * 0.055))

    dot_indices: list[int] = []
    for i, c in enumerate(candidates):
        if (
            not c.get("clickable")
            or c.get("editable")
            or c.get("scrollable")
            or c.get("checked")
            or c.get("selected")
            or str(c.get("node_type") or "") in _INDICATOR_PROTECTED_TYPES
        ):
            continue
        if (
            str(c.get("raw_text") or "").strip()
            or str(c.get("raw_desc") or "").strip()
            or str(c.get("raw_hint") or "").strip()
        ):
            continue
        eid = str(c.get("element_id") or "").strip()
        if eid and not _is_synthetic_element_id(eid):
            continue
        b = c.get("bounds")
        if b is None or b.width <= 0 or b.height <= 0 or b.width > max_w or b.height > max_h:
            continue
        dot_indices.append(i)
    if len(dot_indices) < 4:
        return candidates

    # Group by (window_id, vertical center band) then find contiguous x-spacing chains >=4.
    groups: list[tuple[str, int, list[int]]] = []
    for idx in sorted(dot_indices, key=lambda i: (str(candidates[i].get("window_id") or ""), candidates[i]["bounds"].center[1])):
        wid = str(candidates[idx].get("window_id") or "")
        cy = candidates[idx]["bounds"].center[1]
        placed = False
        for g_idx, (g_wid, g_cy, members) in enumerate(groups):
            if g_wid == wid and abs(cy - g_cy) <= row_tol:
                members.append(idx)
                groups[g_idx] = (g_wid, int((g_cy * (len(members) - 1) + cy) / len(members)), members)
                placed = True
                break
        if not placed:
            groups.append((wid, cy, [idx]))

    dropped: set[int] = set()
    for _, _, members in groups:
        if len(members) < 4:
            continue
        members_sorted = sorted(members, key=lambda i: candidates[i]["bounds"].center[0])
        run = [members_sorted[0]]
        for nxt in members_sorted[1:]:
            prev_cx = candidates[run[-1]]["bounds"].center[0]
            nxt_cx = candidates[nxt]["bounds"].center[0]
            if nxt_cx - prev_cx <= max_dx:
                run.append(nxt)
            else:
                if len(run) >= 4:
                    dropped.update(run)
                run = [nxt]
        if len(run) >= 4:
            dropped.update(run)

    if not dropped:
        return candidates
    kept = [c for i, c in enumerate(candidates) if i not in dropped]
    if not any(c.get("clickable") or c.get("editable") for c in kept):
        return candidates
    return kept


def extract_node_info(node: dict[str, Any], attrs: dict[str, Any], *, foreground_bundle: str) -> dict[str, Any]:
    """Extract normalized flags, semantic labels, and container structure metrics from one ArkUI node."""
    node_type = str(attrs.get("type") or "Unknown")
    clickable = _as_bool(attrs.get("clickable"), default=False)
    long_clickable = _as_bool(attrs.get("longClickable"), default=False)
    scrollable = _as_bool(attrs.get("scrollable"), default=False)
    enabled = _as_bool(attrs.get("enabled"), default=True)
    checked = _as_bool(attrs.get("checked"), default=False)
    selected = _as_bool(attrs.get("selected"), default=False)
    editable = _as_bool(attrs.get("editable"), default=False) or (node_type in EDITABLE_TYPES)
    if node_type in CLICKABLE_HINT_TYPES and enabled:
        clickable = True

    own_text = (attrs.get("text") or "").strip()
    desc = (attrs.get("description") or "").strip()
    hint = (attrs.get("hint") or attrs.get("hintText") or attrs.get("placeholder") or "").strip()
    if own_text.lower() in _NOISE_TEXT_VALUES:
        own_text = ""
    if desc.lower() in _NOISE_TEXT_VALUES:
        desc = ""
    if hint.lower() in _NOISE_TEXT_VALUES:
        hint = ""
    el_id = str(attrs.get("id") or attrs.get("key") or "").strip()

    has_children = bool(node.get("children"))
    own_semantic = bool(own_text or desc)
    interactive_desc_count = _count_interactive_descendants(node, max_count=2) if has_children else 0
    if not editable and has_children and interactive_desc_count < 2 and (not checked or not selected):
        h_chk, h_sel = _collect_descendant_state_flags(node)
        checked = checked or h_chk
        selected = selected or h_sel
    return {
        "node_type": node_type,
        "clickable": clickable,
        "long_clickable": long_clickable,
        "scrollable": scrollable,
        "enabled": enabled,
        "checked": checked,
        "selected": selected,
        "editable": editable,
        "own_text": own_text,
        "desc": desc,
        "hint": hint,
        "effective_text": own_text if editable else (own_text or hint),
        "el_id": el_id,
        "has_children": has_children,
        "own_semantic": own_semantic,
        "is_interactive": enabled and (clickable or long_clickable or editable or scrollable),
        "interactive_desc_count": interactive_desc_count,
        "has_descendant_text": bool(_collect_descendant_text(node, limit=1) if has_children and not own_semantic else []),
        "has_leaf_icon_descendant": bool(
            has_children
            and not own_semantic
            and interactive_desc_count == 0
            and _has_leaf_icon_descendant(node)
        ),
        "node_bundle": str(attrs.get("bundleName") or foreground_bundle),
    }


_PURE_NUMBER_OR_PRICE_RE = re.compile(r"^[\d.,¥￥$€£%+\-/:\s]+$")


def _collect_owned_non_interactive_text(node: dict[str, Any], limit: int = 6) -> list[str]:
    """Collect visible semantic text owned directly by `node` without crossing into interactive children.

    Skips pure numeric/price tokens (e.g. crossed-out original prices like `39.5`) so
    multi-action cards do not get mislabelled with a stray static price.
    """
    texts: list[str] = []

    def _walk(cur: dict[str, Any]) -> None:
        if len(texts) >= limit:
            return
        for ch in cur.get("children") or []:
            if len(texts) >= limit or not isinstance(ch, dict):
                return
            attrs = ch.get("attributes") or {}
            if not _as_bool(attrs.get("visible"), default=True):
                continue
            ntype = str(attrs.get("type") or "")
            if (
                _as_bool(attrs.get("clickable"), default=False)
                or _as_bool(attrs.get("longClickable"), default=False)
                or _as_bool(attrs.get("editable"), default=False)
                or ntype in EDITABLE_TYPES
                or ntype in CLICKABLE_HINT_TYPES
            ):
                continue
            for key in ("text", "description", "hint"):
                val = (attrs.get(key) or "").strip()
                if (
                    val
                    and val.lower() not in _NOISE_TEXT_VALUES
                    and not _PURE_NUMBER_OR_PRICE_RE.match(val)
                    and val not in texts
                ):
                    texts.append(val)
                    if len(texts) >= limit:
                        return
            _walk(ch)

    _walk(node)
    return texts


def evaluate_node_emission(
    node: dict[str, Any],
    info: dict[str, Any],
    *,
    bounds: Bounds | None,
    screen_w: int,
    screen_h: int,
    inside_clickable_parent: bool,
    include_non_interactive_text: bool,
) -> tuple[bool, bool, str, bool]:
    """Compute `(is_wrapper_container, is_redundant_nested, effective_text, hoisted)` and filter flags."""
    screen_area = max(1, screen_w * screen_h)
    node_type = info["node_type"]
    editable = info["editable"]
    own_semantic = info["own_semantic"]
    has_children = info["has_children"]
    interactive_desc_count = info["interactive_desc_count"]
    is_interactive = info["is_interactive"]
    bounds_area_ratio = (bounds.area / screen_area) if bounds is not None else 0.0

    max_child_ratio = (
        _max_visible_child_area_ratio(node, bounds)
        if (not editable and not own_semantic and not info["el_id"] and has_children and bounds is not None and interactive_desc_count >= 1)
        else 0.0
    )
    owned_texts = (
        _collect_owned_non_interactive_text(node)
        if (
            is_interactive
            and not editable
            and not info["scrollable"]
            and not own_semantic
            and has_children
            and interactive_desc_count >= 1
            and bounds is not None
            and bounds_area_ratio < 0.25
            and bounds.height <= int(screen_h * 0.16)
        )
        else []
    )
    is_compound_owner = bool(
        owned_texts
        and is_interactive
        and not editable
        and not info["scrollable"]
        and bounds is not None
        and bounds_area_ratio < 0.25
        and bounds.height <= int(screen_h * 0.16)
    )
    is_wrapper_container = bool(
        is_interactive
        and not editable
        and not is_compound_owner
        and has_children
        and interactive_desc_count >= 1
        and (
            (not own_semantic and (interactive_desc_count >= 2 or bounds_area_ratio >= 0.35 or max_child_ratio >= 0.85))
            or (interactive_desc_count >= 2 and bounds_area_ratio >= 0.35)
        )
    )
    is_decorative_empty = bool(
        is_interactive
        and not editable
        and not own_semantic
        and not info["has_descendant_text"]
        and bounds is not None
        and (
            bounds_area_ratio >= 0.08
            or (has_children and bounds.width >= int(screen_w * 0.85) and bounds.height >= int(screen_h * 0.02))
        )
    )
    is_wrapper_container = is_wrapper_container or is_decorative_empty
    is_redundant_nested = bool(
        inside_clickable_parent
        and not editable
        and not own_semantic
        and node_type not in CLICKABLE_HINT_TYPES
        and node_type not in EDITABLE_TYPES
        and not ((info["clickable"] or info["long_clickable"]) and node_type == "Image")
    )

    effective_text = info["effective_text"]
    hoisted = False
    desc = info["desc"]
    if is_interactive and not is_wrapper_container and bounds is not None and has_children:
        if not effective_text and not desc:
            if is_compound_owner:
                effective_text = " | ".join(owned_texts)
                hoisted = True
            else:
                child_texts = _collect_descendant_text(node, limit=12)
                if child_texts:
                    effective_text = " | ".join(child_texts)
                    hoisted = True
        elif not editable and interactive_desc_count < 2:
            base_blob = f"{effective_text} {desc}".lower()
            extra_texts = [t for t in _collect_descendant_text(node, limit=12) if t.lower() not in base_blob]
            if extra_texts:
                merged = ([effective_text] if effective_text else []) + extra_texts
                effective_text = " | ".join(merged[:12])

    info["hoisted"] = hoisted
    in_status_bar = bool(
        bounds is not None
        and screen_h >= 1000
        and (
            (bounds.bottom <= int(screen_h * 0.04) and (not (info["clickable"] or editable) or info["node_bundle"] == "com.ohos.systemui"))
            or (bounds.center[1] <= int(screen_h * 0.036) and bounds.bottom <= int(screen_h * 0.048) and not editable)
            or (node_type == "__Common__" and bounds.center[1] <= int(screen_h * 0.055) and bounds.bottom <= int(screen_h * 0.075) and not editable)
            or "长按时间切换显示格式" in effective_text
            or effective_text.lower() in SYSTEM_OVERLAY_TEXTS
        )
    )
    is_multi_tab = node_type in {"TabBar", "Tabs"} and has_children and _has_interactive_descendant(node)
    is_multi_action = (
        has_children
        and not editable
        and not is_compound_owner
        and hoisted
        and node_type in LAYOUT_CONTAINER_TYPES
        and _count_interactive_descendants(node, max_count=2) >= 2
    )
    eligible = bool(
        bounds is not None
        and (editable or (bounds.width >= 12 and bounds.height >= 12))
        and not in_status_bar
        and not is_multi_tab
        and not is_multi_action
        and not is_wrapper_container
        and not is_redundant_nested
    )
    return eligible, is_wrapper_container, effective_text, in_status_bar


def evaluate_candidate_slot(
    info: dict[str, Any],
    *,
    eligible: bool,
    effective_text: str,
    bounds: Bounds | None,
    screen_area: int,
    inside_clickable_parent: bool,
    include_non_interactive_text: bool,
    seen_clickable_bounds: dict[tuple[int, int, int, int], int],
    candidates: list[dict[str, Any]],
) -> tuple[bool, int | None]:
    """Determine whether node should be emitted (`should_emit`) or replace an outer wrapper (`replace_idx`)."""
    if not eligible or bounds is None:
        return False, None
    node_type = info["node_type"]
    editable = info["editable"]
    is_fullscreen_wrapper = bounds.area >= screen_area * 0.80 and not editable and node_type in LAYOUT_CONTAINER_TYPES
    is_redundant_icon = (
        inside_clickable_parent
        and node_type == "Image"
        and not info["own_text"]
        and not info["clickable"]
        and not info["long_clickable"]
    )
    has_label = bool(effective_text or info["desc"] or info.get("hint"))
    is_unnamed_scroll_only = (
        info["scrollable"]
        and not (info["clickable"] or info["long_clickable"] or editable)
        and not has_label
    )
    is_leaf_icon_button = (
        (info["clickable"] or info["long_clickable"])
        and not info["scrollable"]
        and not editable
        and info["interactive_desc_count"] == 0
        and bounds.area < screen_area * 0.04
        and bool(info.get("has_leaf_icon_descendant"))
    )
    is_unnamed_container_wrapper = (
        info["has_children"]
        and not editable
        and node_type in LAYOUT_CONTAINER_TYPES
        and not has_label
        and not info["el_id"]
        and not is_leaf_icon_button
    )
    if (
        info["is_interactive"]
        and not is_fullscreen_wrapper
        and not is_redundant_icon
        and not is_unnamed_scroll_only
        and not is_unnamed_container_wrapper
    ):
        bkey = (bounds.left, bounds.top, bounds.right, bounds.bottom)
        existing_idx = seen_clickable_bounds.get(bkey)
        if existing_idx is None:
            seen_clickable_bounds[bkey] = len(candidates)
            return True, None
        prev = candidates[existing_idx]
        prefer_explicit_clickable_leaf = bool(
            info["clickable"]
            and not info["has_children"]
            and not prev.get("editable")
            and (
                not prev.get("_is_leaf", True)
                or not prev.get("_explicit_clickable", True)
                or prev.get("node_type") in LAYOUT_CONTAINER_TYPES
            )
        )
        if (
            (editable and not prev["editable"])
            or prefer_explicit_clickable_leaf
            or (
                not prev["raw_text"]
                and not prev["raw_desc"]
                and not prev.get("raw_hint")
                and has_label
            )
        ):
            return False, existing_idx
        return False, None
    if (
        include_non_interactive_text
        and not inside_clickable_parent
        and not is_fullscreen_wrapper
        and has_label
        and node_type not in {"RootNode", "root"}
    ):
        return True, None
    return False, None
