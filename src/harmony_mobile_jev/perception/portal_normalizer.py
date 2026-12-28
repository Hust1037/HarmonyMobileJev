"""Normalization for pre-pruned multi-window payloads from `hm_portal`."""

from __future__ import annotations

from typing import Any

from ..core.models import Bounds, NormalizedScreen, SanitizerAlert, UIElement
from .sanitizer import _as_bool, parse_bounds, sanitize_ui_text
from .tree_pruner import (
    _compute_screen_fingerprint,
    _most_inside,
    _sample_candidates,
    filter_unnamed_indicator_clusters,
)

DEFAULT_MAX_ELEMENTS = 120


def _filter_portal_wrappers(
    candidates: list[dict[str, Any]],
    *,
    screen_w: int,
    screen_h: int,
) -> list[dict[str, Any]]:
    """Best-effort flat-list wrapper removal for pre-pruned portal payloads."""
    screen_area = max(1, screen_w * screen_h)
    clickable_pos = [
        i
        for i, cand in enumerate(candidates)
        if (cand["clickable"] or cand["editable"]) and not cand["editable"]
    ]
    dropped: set[int] = set()
    for i, cand in enumerate(candidates):
        if not (cand["clickable"] or cand["editable"]) or cand["editable"]:
            continue
        bounds = cand["bounds"]
        ratio = bounds.area / float(screen_area)
        has_label = bool(
            str(cand.get("raw_text") or "").strip()
            or str(cand.get("raw_desc") or "").strip()
            or str(cand.get("raw_hint") or "").strip()
        )
        if not has_label:
            if ratio >= 0.08 or (
                bounds.width >= int(screen_w * 0.85) and bounds.height >= int(screen_h * 0.02)
            ):
                dropped.add(i)
                continue
            contained = [
                j for j in clickable_pos if j != i and _most_inside(bounds, candidates[j]["bounds"])
            ]
            if len(contained) >= 2:
                dropped.add(i)
        elif ratio >= 0.35:
            contained = [
                j for j in clickable_pos if j != i and _most_inside(bounds, candidates[j]["bounds"])
            ]
            if len(contained) >= 2:
                dropped.add(i)
    return [cand for idx, cand in enumerate(candidates) if idx not in dropped]


def normalize_portal_state(
    portal_payload: dict[str, Any],
    foreground_bundle: str = "",
    foreground_ability: str = "",
    max_elements: int = DEFAULT_MAX_ELEMENTS,
) -> NormalizedScreen:
    """Convert pre-pruned multi-window JSON from `hm_portal` into a NormalizedScreen."""
    scr_dims = portal_payload.get("screen") or [1260, 2844]
    screen_w = int(scr_dims[0]) if isinstance(scr_dims, (list, tuple)) and len(scr_dims) >= 2 else 1260
    screen_h = int(scr_dims[1]) if isinstance(scr_dims, (list, tuple)) and len(scr_dims) >= 2 else 2844

    fg_bundle = str(portal_payload.get("fg_bundle") or foreground_bundle or "")
    fg_ability = str(portal_payload.get("fg_ability") or foreground_ability or "")
    ime_visible = bool(portal_payload.get("ime_visible", False))
    overlay_visible = bool(portal_payload.get("overlay_visible", False))
    windows = portal_payload.get("windows") or []
    window_ids: set[str] = set()
    for w in windows:
        if isinstance(w, dict):
            wid = str(w.get("id") or "").strip()
            if wid:
                window_ids.add(wid)
            wkind = str(w.get("kind") or "").lower()
            if wkind == "ime":
                ime_visible = True
            elif wkind in {"permission", "overlay"}:
                overlay_visible = True

    all_alerts: list[SanitizerAlert] = []
    elements: list[UIElement] = []
    raw_els = portal_payload.get("elements") or []
    raw_candidates: list[dict[str, Any]] = []
    for raw_el in raw_els:
        if not isinstance(raw_el, dict):
            continue
        rb = raw_el.get("bounds")
        if isinstance(rb, (list, tuple)) and len(rb) == 4:
            try:
                l_i, t_i, r_i, b_i = int(rb[0]), int(rb[1]), int(rb[2]), int(rb[3])
            except (TypeError, ValueError):
                continue
            if r_i <= l_i or b_i <= t_i:
                continue
            bounds = Bounds(l_i, t_i, r_i, b_i)
        else:
            parsed_b = parse_bounds(str(rb) if rb is not None else None)
            if parsed_b is None:
                continue
            bounds = parsed_b
        is_editable = _as_bool(raw_el.get("editable"), default=False)
        if not is_editable and (bounds.width < 12 or bounds.height < 12):
            continue
        raw_candidates.append(
            {
                "node_type": str(raw_el.get("type") or raw_el.get("node_type") or "Unknown"),
                "raw_text": str(raw_el.get("text") or ""),
                "raw_desc": str(raw_el.get("desc") or raw_el.get("description") or ""),
                "raw_hint": str(raw_el.get("hint") or raw_el.get("hintText") or raw_el.get("placeholder") or ""),
                "element_id": str(raw_el.get("id") or raw_el.get("element_id") or ""),
                "bounds": bounds,
                "clickable": _as_bool(raw_el.get("clickable"), default=False),
                "scrollable": _as_bool(raw_el.get("scrollable"), default=False),
                "editable": _as_bool(raw_el.get("editable"), default=False),
                "enabled": _as_bool(raw_el.get("enabled"), default=True),
                "checked": _as_bool(raw_el.get("checked"), default=False),
                "selected": _as_bool(raw_el.get("selected"), default=False),
                "bundle_name": str(raw_el.get("bundle") or raw_el.get("bundle_name") or fg_bundle),
                "window_id": str(raw_el.get("window_id") or ""),
            }
        )
    filtered = _filter_portal_wrappers(raw_candidates, screen_w=screen_w, screen_h=screen_h)
    filtered = filter_unnamed_indicator_clusters(filtered, screen_w=screen_w, screen_h=screen_h)
    sampled = _sample_candidates(filtered, max_elements)
    for raw_el in sampled:
        idx = len(elements)
        clean_text, san1, alerts1 = sanitize_ui_text(str(raw_el.get("raw_text") or ""), element_index=idx)
        clean_desc, san2, alerts2 = sanitize_ui_text(str(raw_el.get("raw_desc") or ""), element_index=idx)
        clean_hint, san3, alerts3 = sanitize_ui_text(str(raw_el.get("raw_hint") or ""), element_index=idx)
        all_alerts.extend(alerts1)
        all_alerts.extend(alerts2)
        all_alerts.extend(alerts3)
        elements.append(
            UIElement(
                index=idx,
                node_type=str(raw_el.get("node_type") or "Unknown"),
                text=clean_text,
                element_id=str(raw_el.get("element_id") or ""),
                description=clean_desc,
                bounds=raw_el["bounds"],
                clickable=bool(raw_el.get("clickable", False)),
                scrollable=bool(raw_el.get("scrollable", False)),
                editable=bool(raw_el.get("editable", False)),
                enabled=bool(raw_el.get("enabled", True)),
                checked=bool(raw_el.get("checked", False)),
                selected=bool(raw_el.get("selected", False)),
                bundle_name=str(raw_el.get("bundle_name") or fg_bundle),
                window_id=str(raw_el.get("window_id") or ""),
                raw_text_sanitized=(san1 or san2 or san3),
                hint=clean_hint,
            )
        )

    visual_reasons = [str(r) for r in (portal_payload.get("visual_reasons") or []) if str(r)]
    raw_nodes = int(portal_payload.get("raw_nodes") or len(raw_els) or len(elements))
    interactive_count = sum(1 for e in elements if e.clickable or e.editable)
    if raw_nodes > 0 and interactive_count == 0 and not visual_reasons:
        visual_reasons.append("No interactive elements found in portal payload")
    needs_visual = bool(portal_payload.get("visual_blind_spot", False)) or bool(visual_reasons)
    fingerprint = _compute_screen_fingerprint(fg_bundle, fg_ability, elements)

    return NormalizedScreen(
        elements=elements,
        fingerprint=fingerprint,
        foreground_bundle=fg_bundle,
        foreground_ability=fg_ability,
        screen_width=screen_w,
        screen_height=screen_h,
        needs_visual_fallback=needs_visual,
        visual_fallback_reasons=visual_reasons,
        sanitizer_alerts=all_alerts,
        total_raw_nodes=raw_nodes,
        window_count=max(1, len(window_ids)),
        ime_window_visible=ime_visible,
        overlay_window_visible=overlay_visible,
    )
