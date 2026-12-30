"""HarmonyOS NEXT `uitest dumpLayout` UI tree normalizer & L1 anti-injection sanitizer."""

from __future__ import annotations

from typing import Any

from ..core.models import Bounds, NormalizedScreen, SanitizerAlert, UIElement
from .portal_normalizer import DEFAULT_MAX_ELEMENTS, _filter_portal_wrappers, normalize_portal_state
from .sanitizer import (
    LAYOUT_CONTAINER_TYPES,
    SYSTEM_OVERLAY_TYPES,
    VISUAL_FALLBACK_TYPES,
    _as_bool,
    _dedup_nested_same_label_candidates,
    _infer_screen_size,
    parse_bounds,
    sanitize_ui_text,
)
from .tree_pruner import (
    _compute_screen_fingerprint,
    _head_mid_tail_sample,
    _is_modal_container_type,
    _max_visible_child_area_ratio,
    _most_inside,
    _sample_candidates,
    evaluate_candidate_slot,
    evaluate_node_emission,
    extract_node_info,
    filter_unnamed_indicator_clusters,
    make_candidate_dict,
)
from .window_filter import (
    _is_5pt_occluded_by,
    _is_ime_bundle,
    detect_window_overlays,
    prune_occluded_candidates,
    resolve_foreground_bundle,
    select_primary_window,
    suppress_top_banners,
)


def _collect_layout_candidates(
    layout_tree: dict[str, Any],
    *,
    screen_w: int,
    screen_h: int,
    foreground_bundle: str,
    foreground_ability: str,
    include_non_interactive_text: bool,
) -> dict[str, Any]:
    """Walk an ArkUI dumpLayout JSON tree and collect pruned candidate dicts + window metadata."""
    screen_area = max(1, screen_w * screen_h)
    state: dict[str, Any] = {
        "raw_nodes_count": 0,
        "visual_fallback_reasons": [],
        "all_alerts": [],
        "candidates": [],
        "inferred_bundle": "",
        "inferred_ability": "",
        "bundle_counts": {},
        "ability_by_bundle": {},
        "window_ids_seen": set(),
        "window_node_counts": {},
        "window_min_top": {},
        "window_ime_hits": set(),
        "window_overlay_bundles": set(),
        "window_perm_ids": set(),
        "same_window_occs": [],
        "parent_uid_chain": {},
    }
    seen_clickable_bounds: dict[tuple[int, int, int, int], int] = {}
    dfs_seq = 0

    def _walk(
        node: dict[str, Any],
        inside_clickable_parent: bool = False,
        parent_cand_uid: int | None = None,
    ) -> None:
        nonlocal dfs_seq
        if not isinstance(node, dict):
            return
        dfs_seq += 1
        pre_seq = dfs_seq
        state["raw_nodes_count"] += 1
        attrs = node.get("attributes") or {}

        node_type = str(attrs.get("type") or "Unknown")
        raw_bundle = str(attrs.get("bundleName") or "")
        raw_ability = str(attrs.get("abilityName") or "")
        wid = str(attrs.get("hostWindowId") or "").strip()
        if wid:
            state["window_ids_seen"].add(wid)
            state["window_node_counts"][wid] = state["window_node_counts"].get(wid, 0) + 1
        if _is_ime_bundle(raw_bundle):
            state["window_ime_hits"].add(wid or raw_bundle)
        elif raw_bundle and any(tok in raw_bundle.lower() for tok in ("permissionmanager", "shell_assistant")):
            state["window_overlay_bundles"].add(raw_bundle)
            if wid:
                state["window_perm_ids"].add(wid)

        if not _as_bool(attrs.get("visible"), default=True):
            hidden_text = (attrs.get("text") or attrs.get("description") or "").strip()
            if hidden_text:
                _, _, hidden_alerts = sanitize_ui_text(hidden_text, element_index=None)
                for alert in hidden_alerts:
                    alert.reason += "（隐藏不可见节点）"
                state["all_alerts"].extend(hidden_alerts)
            return

        if node_type in SYSTEM_OVERLAY_TYPES:
            return
        if (
            raw_bundle
            and raw_bundle not in {"com.ohos.systemui", "com.huawei.shell_assistant"}
            and "permissionmanager" not in raw_bundle.lower()
            and not _is_ime_bundle(raw_bundle)
        ):
            state["bundle_counts"][raw_bundle] = state["bundle_counts"].get(raw_bundle, 0) + 1
            if raw_ability and raw_bundle not in state["ability_by_bundle"]:
                state["ability_by_bundle"][raw_bundle] = raw_ability
            if not state["inferred_bundle"]:
                state["inferred_bundle"] = raw_bundle
        if not foreground_ability and not state["inferred_ability"] and raw_ability:
            state["inferred_ability"] = raw_ability

        bounds = parse_bounds(attrs.get("bounds"))
        if wid and bounds is not None:
            prev_top = state["window_min_top"].get(wid)
            if prev_top is None or bounds.top < prev_top:
                state["window_min_top"][wid] = bounds.top

        if node_type in VISUAL_FALLBACK_TYPES and bounds:
            coverage = bounds.area / screen_area
            if coverage >= 0.25:
                reason = f"Detected large {node_type} region ({int(coverage * 100)}% of screen)"
                if reason not in state["visual_fallback_reasons"]:
                    state["visual_fallback_reasons"].append(reason)

        if bounds is not None and (
            bounds.right <= 0 or bounds.bottom <= 0 or bounds.left >= screen_w or bounds.top >= screen_h
        ):
            return

        info = extract_node_info(node, attrs, foreground_bundle=foreground_bundle)
        eligible, is_wrapper, effective_text, in_status_bar = evaluate_node_emission(
            node,
            info,
            bounds=bounds,
            screen_w=screen_w,
            screen_h=screen_h,
            inside_clickable_parent=inside_clickable_parent,
            include_non_interactive_text=include_non_interactive_text,
        )
        should_emit, replace_idx = evaluate_candidate_slot(
            info,
            eligible=eligible,
            effective_text=effective_text,
            bounds=bounds,
            screen_area=screen_area,
            inside_clickable_parent=inside_clickable_parent,
            include_non_interactive_text=include_non_interactive_text,
            seen_clickable_bounds=seen_clickable_bounds,
            candidates=state["candidates"],
        )

        candidates = state["candidates"]
        tracked_idx: int | None = None
        child_parent_uid = parent_cand_uid
        if replace_idx is not None and bounds is not None:
            prev = candidates[replace_idx]
            eff_uid = int(prev.get("_cand_uid") or pre_seq)
            eff_parent_uid = prev.get("_parent_uid")
            is_leaf_now = not info["has_children"]
            drop_prev_hoisted = bool(
                prev.get("_hoisted_text")
                and (
                    prev.get("_long_clickable_only")
                    or not prev.get("_is_leaf", True)
                    or prev.get("node_type") in LAYOUT_CONTAINER_TYPES
                )
            )
            leaf_replaces_container = bool(
                info["clickable"] and is_leaf_now and not prev.get("_is_leaf", True)
            )
            eff_raw_text = effective_text if drop_prev_hoisted else (effective_text or prev["raw_text"])
            eff_hoisted = (
                bool(info.get("hoisted"))
                if drop_prev_hoisted
                else bool(info.get("hoisted") or (not effective_text and prev.get("_hoisted_text")))
            )
            candidates[replace_idx] = make_candidate_dict(
                node_type=node_type,
                raw_text=eff_raw_text,
                raw_desc=info["desc"] or prev["raw_desc"],
                raw_hint=info.get("hint", "") or prev.get("raw_hint", ""),
                element_id=info["el_id"] or prev["element_id"],
                bounds=bounds,
                clickable=True if leaf_replaces_container else (info["clickable"] or info["long_clickable"] or prev["clickable"]),
                scrollable=info["scrollable"] if leaf_replaces_container else (info["scrollable"] or prev["scrollable"]),
                editable=info["editable"] or prev["editable"],
                enabled=info["enabled"],
                checked=info["checked"] or prev["checked"],
                selected=info["selected"] or prev.get("selected", False),
                bundle_name=info["node_bundle"] or prev["bundle_name"],
                window_id=wid or prev.get("window_id", ""),
                post_seq=pre_seq,
                cand_uid=eff_uid,
                parent_uid=eff_parent_uid,
                explicit_clickable=info["clickable"],
                is_leaf=is_leaf_now,
                hoisted_text=eff_hoisted,
                long_clickable_only=bool(info["long_clickable"] and not info["clickable"] and not info["editable"]),
            )
            state["parent_uid_chain"].setdefault(eff_uid, eff_parent_uid)
            tracked_idx = replace_idx
            child_parent_uid = eff_uid
        elif should_emit and bounds is not None:
            tracked_idx = len(candidates)
            candidates.append(
                make_candidate_dict(
                    node_type=node_type,
                    raw_text=effective_text,
                    raw_desc=info["desc"],
                    raw_hint=info.get("hint", ""),
                    element_id=info["el_id"],
                    bounds=bounds,
                    clickable=info["clickable"] or info["long_clickable"],
                    scrollable=info["scrollable"],
                    editable=info["editable"],
                    enabled=info["enabled"],
                    checked=info["checked"],
                    selected=info["selected"],
                    bundle_name=info["node_bundle"],
                    window_id=wid,
                    post_seq=pre_seq,
                    cand_uid=pre_seq,
                    parent_uid=parent_cand_uid,
                    explicit_clickable=info["clickable"],
                    is_leaf=not info["has_children"],
                    hoisted_text=bool(info.get("hoisted")),
                    long_clickable_only=bool(info["long_clickable"] and not info["clickable"] and not info["editable"]),
                )
            )
            state["parent_uid_chain"][pre_seq] = parent_cand_uid
            child_parent_uid = pre_seq

        child_inside = inside_clickable_parent or (
            should_emit
            and not is_wrapper
            and (info["clickable"] or info["long_clickable"])
            and (
                bool(effective_text or info["desc"] or info.get("hint"))
                or node_type in {"GridItem", "ListItem", "Button", "MenuItem", "TabBar"}
            )
        )
        for child in node.get("children") or []:
            _walk(child, inside_clickable_parent=child_inside, parent_cand_uid=child_parent_uid)
        if tracked_idx is not None and tracked_idx < len(candidates):
            candidates[tracked_idx]["_post_seq"] = dfs_seq

        if bounds is not None and not in_status_bar and node_type not in {"RootNode", "root"}:
            bounds_ratio = bounds.area / screen_area
            explicit_modal = _is_modal_container_type(node_type) and bounds.width >= 100 and bounds.height >= 80
            blocking_scrim = bool(
                info["clickable"] and not info["editable"] and node_type in LAYOUT_CONTAINER_TYPES and bounds_ratio >= 0.35
            )
            solid_floating_panel = bool(
                node_type in LAYOUT_CONTAINER_TYPES
                and not info["scrollable"]
                and bounds_ratio < 0.72
                and bounds.width >= int(screen_w * 0.30)
                and bounds.height >= 60
                and (
                    info["clickable"]
                    or (info["interactive_desc_count"] >= 2 and (info["own_semantic"] or info["has_descendant_text"]))
                )
            )
            explicit_tab_bar = bool(
                node_type == "TabBar"
                and bounds.width >= int(screen_w * 0.60)
                and bounds.height >= 60
            )
            if explicit_modal or blocking_scrim or solid_floating_panel or explicit_tab_bar:
                state["same_window_occs"].append((bounds, pre_seq, wid))

    _walk(layout_tree, inside_clickable_parent=False)
    return state


def normalize_harmony_layout(
    layout_tree: dict[str, Any],
    foreground_bundle: str = "",
    foreground_ability: str = "",
    include_non_interactive_text: bool = True,
    max_elements: int = DEFAULT_MAX_ELEMENTS,
) -> NormalizedScreen:
    """Convert raw HarmonyOS `uitest dumpLayout` JSON (or `hm_portal` state) into NormalizedScreen."""
    if isinstance(layout_tree, dict) and layout_tree.get("portal") is True:
        return normalize_portal_state(
            layout_tree,
            foreground_bundle=foreground_bundle,
            foreground_ability=foreground_ability,
            max_elements=max_elements,
        )
    screen_w, screen_h = _infer_screen_size(layout_tree)
    screen_area = max(1, screen_w * screen_h)
    collected = _collect_layout_candidates(
        layout_tree,
        screen_w=screen_w,
        screen_h=screen_h,
        foreground_bundle=foreground_bundle,
        foreground_ability=foreground_ability,
        include_non_interactive_text=include_non_interactive_text,
    )
    all_alerts: list[SanitizerAlert] = collected["all_alerts"]
    visual_fallback_reasons: list[str] = collected["visual_fallback_reasons"]
    candidates = _dedup_nested_same_label_candidates(collected["candidates"])

    resolved_fg_bundle, resolved_fg_ability = resolve_foreground_bundle(
        collected["bundle_counts"],
        collected["ability_by_bundle"],
        foreground_bundle,
        foreground_ability,
        collected["inferred_bundle"],
        collected["inferred_ability"],
    )
    primary_wid = select_primary_window(
        collected["window_node_counts"],
        collected["window_ime_hits"],
        collected["window_perm_ids"],
        resolved_fg_bundle,
        candidates,
    )
    candidates, suppressed_top_banner = suppress_top_banners(
        candidates,
        resolved_fg_bundle=resolved_fg_bundle,
        screen_h=screen_h,
        window_ids_seen=collected["window_ids_seen"],
        primary_wid=primary_wid,
        window_ime_hits=collected["window_ime_hits"],
    )
    candidates = prune_occluded_candidates(
        candidates,
        window_ids_seen=collected["window_ids_seen"],
        window_ime_hits=collected["window_ime_hits"],
        window_perm_ids=collected["window_perm_ids"],
        primary_wid=primary_wid,
        same_window_occs=collected["same_window_occs"],
        screen_area=screen_area,
    )
    candidates = filter_unnamed_indicator_clusters(
        candidates,
        screen_w=screen_w,
        screen_h=screen_h,
    )

    candidates.sort(key=lambda c: (c["bounds"].top // 24, c["bounds"].left))
    candidates = _sample_candidates(candidates, max_elements)

    uid_chain: dict[int, int | None] = collected["parent_uid_chain"]
    uid_to_idx = {
        int(c["_cand_uid"]): idx for idx, c in enumerate(candidates) if c.get("_cand_uid")
    }

    def _resolve_parent_index(cand: dict[str, Any], my_idx: int) -> int | None:
        cur_p = cand.get("_parent_uid")
        seen: set[int] = set()
        if cand.get("_cand_uid"):
            seen.add(int(cand["_cand_uid"]))
        while cur_p is not None and cur_p not in seen:
            seen.add(cur_p)
            hit = uid_to_idx.get(cur_p)
            if hit is not None and hit != my_idx:
                return hit
            cur_p = uid_chain.get(cur_p)
        return None

    elements: list[UIElement] = []
    for idx, cand in enumerate(candidates):
        clean_text, san1, alerts1 = sanitize_ui_text(cand["raw_text"], element_index=idx)
        clean_desc, san2, alerts2 = sanitize_ui_text(cand["raw_desc"], element_index=idx)
        clean_hint, san3, alerts3 = sanitize_ui_text(cand.get("raw_hint", ""), element_index=idx)
        all_alerts.extend(alerts1)
        all_alerts.extend(alerts2)
        all_alerts.extend(alerts3)
        elements.append(
            UIElement(
                index=idx,
                node_type=cand["node_type"],
                text=clean_text,
                element_id=cand["element_id"],
                description=clean_desc,
                bounds=cand["bounds"],
                clickable=cand["clickable"],
                scrollable=cand["scrollable"],
                editable=cand["editable"],
                enabled=cand["enabled"],
                checked=cand["checked"],
                selected=cand.get("selected", False),
                bundle_name=cand["bundle_name"],
                window_id=cand.get("window_id", ""),
                raw_text_sanitized=(san1 or san2 or san3),
                hint=clean_hint,
                parent_index=_resolve_parent_index(cand, idx),
            )
        )

    ime_visible, overlay_visible = detect_window_overlays(
        collected["window_ids_seen"],
        collected["window_node_counts"],
        collected["window_ime_hits"],
        collected["window_overlay_bundles"],
        suppressed_top_banner,
        collected["window_min_top"],
        screen_h,
        elements,
        primary_wid=primary_wid,
    )

    raw_nodes_count = collected["raw_nodes_count"]
    interactive_count = sum(1 for e in elements if e.clickable or e.editable)
    if raw_nodes_count > 0 and interactive_count == 0 and not visual_fallback_reasons:
        visual_fallback_reasons.append("No interactive ArkUI elements found in dumpLayout")
    elif interactive_count >= 4 and visual_fallback_reasons:
        visual_fallback_reasons = []

    fingerprint = _compute_screen_fingerprint(resolved_fg_bundle, resolved_fg_ability, elements)
    return NormalizedScreen(
        elements=elements,
        fingerprint=fingerprint,
        foreground_bundle=resolved_fg_bundle,
        foreground_ability=resolved_fg_ability,
        screen_width=screen_w,
        screen_height=screen_h,
        needs_visual_fallback=bool(visual_fallback_reasons),
        visual_fallback_reasons=visual_fallback_reasons,
        sanitizer_alerts=all_alerts,
        total_raw_nodes=raw_nodes_count,
        window_count=max(1, len(collected["window_ids_seen"])),
        ime_window_visible=ime_visible,
        overlay_window_visible=overlay_visible,
    )


__all__ = [
    "DEFAULT_MAX_ELEMENTS",
    "_compute_screen_fingerprint",
    "_filter_portal_wrappers",
    "_head_mid_tail_sample",
    "_is_5pt_occluded_by",
    "_is_modal_container_type",
    "_max_visible_child_area_ratio",
    "_most_inside",
    "_sample_candidates",
    "normalize_harmony_layout",
    "normalize_portal_state",
]
