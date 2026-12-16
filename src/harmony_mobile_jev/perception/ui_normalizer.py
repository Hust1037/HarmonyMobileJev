"""HarmonyOS NEXT `uitest dumpLayout` UI tree normalizer & L1 anti-injection sanitizer.

Key responsibilities:
1. Parse HarmonyOS `uitest dumpLayout` JSON (handles both bool and "true"/"false" attrs).
2. Parse `[left,top][right,bottom]` bounds and prune zero-area / off-screen / invisible nodes.
3. Hoist child Text labels onto clickable ArkUI container nodes (Column/Row/Stack/Button)
   so Jev receives crisp semantic element indices instead of nested layout boilerplate.
4. Detect `Web` / `XComponent` / `Canvas` blind-spot screens (`needs_visual_fallback`).
5. Run L1 deterministic anti-forged-policy / prompt-injection rules over untrusted UI text
   before feeding anything to Jev (mitigating Datadog Security Labs' Oct/Nov 2026
   Forged Policy decision-hijacking vulnerability).
"""

from __future__ import annotations

import hashlib
from typing import Any

from ..core.models import Bounds, NormalizedScreen, SanitizerAlert, UIElement
from .sanitizer import (
    _NOISE_TEXT_VALUES,
    CLICKABLE_HINT_TYPES,
    EDITABLE_TYPES,
    LAYOUT_CONTAINER_TYPES,
    SYSTEM_OVERLAY_TEXTS,
    SYSTEM_OVERLAY_TYPES,
    VISUAL_FALLBACK_TYPES,
    _as_bool,
    _collect_descendant_text,
    _count_interactive_descendants,
    _dedup_nested_same_label_candidates,
    _has_interactive_descendant,
    _infer_screen_size,
    parse_bounds,
    sanitize_ui_text,
)

DEFAULT_MAX_ELEMENTS = 120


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


def _is_5pt_occluded_by(target: Bounds, occ: Bounds) -> bool:
    if target.width <= 0 or target.height <= 0 or occ.width <= 0 or occ.height <= 0:
        return False
    dx = min(8, max(1, target.width // 8)) if target.width > 2 else 0
    dy = min(8, max(1, target.height // 8)) if target.height > 2 else 0
    cx, cy = target.center
    pts = (
        (target.left + dx, target.top + dy),
        (target.right - dx, target.top + dy),
        (target.left + dx, target.bottom - dy),
        (target.right - dx, target.bottom - dy),
    )

    def _inside(px: int, py: int) -> bool:
        return occ.left <= px <= occ.right and occ.top <= py <= occ.bottom

    center_hit = _inside(cx, cy)
    hits = (1 if center_hit else 0) + sum(1 for px, py in pts if _inside(px, py))
    return hits == 5 or (center_hit and hits >= 3)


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
            str(cand.get("raw_text") or "").strip() or str(cand.get("raw_desc") or "").strip()
        )
        if not has_label:
            if ratio >= 0.08 or (
                bounds.width >= int(screen_w * 0.85) and bounds.height >= int(screen_h * 0.02)
            ):
                dropped.add(i)
                continue
            contained = [
                j
                for j in clickable_pos
                if j != i and _most_inside(bounds, candidates[j]["bounds"])
            ]
            if len(contained) >= 2:
                dropped.add(i)
        elif ratio >= 0.35:
            contained = [
                j
                for j in clickable_pos
                if j != i and _most_inside(bounds, candidates[j]["bounds"])
            ]
            if len(contained) >= 2:
                dropped.add(i)
    return [cand for idx, cand in enumerate(candidates) if idx not in dropped]


def _compute_screen_fingerprint(
    fg_bundle: str,
    fg_ability: str,
    elements: list[UIElement],
) -> str:
    """Hash all normalized elements (including lower-screen grids and checked states) into a stable screen fingerprint."""
    fp_parts = [fg_bundle, fg_ability, str(len(elements))] + [
        f"{e.node_type}:{e.text}:{e.description[:24]}:{e.element_id}:{int(e.clickable)}:{int(e.checked or e.selected)}:{int(e.enabled)}:{e.bounds.top // 48}"
        for e in elements
    ]
    return hashlib.sha256("|".join(fp_parts).encode("utf-8")).hexdigest()[:16]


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
            bounds = Bounds(int(rb[0]), int(rb[1]), int(rb[2]), int(rb[3]))
        else:
            parsed_b = parse_bounds(str(rb) if rb is not None else None)
            if parsed_b is None:
                continue
            bounds = parsed_b
        raw_candidates.append(
            {
                "node_type": str(raw_el.get("type") or raw_el.get("node_type") or "Unknown"),
                "raw_text": str(raw_el.get("text") or ""),
                "raw_desc": str(raw_el.get("desc") or raw_el.get("description") or ""),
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
    sampled = _sample_candidates(filtered, max_elements)
    for raw_el in sampled:
        idx = len(elements)
        clean_text, san1, alerts1 = sanitize_ui_text(str(raw_el.get("raw_text") or ""), element_index=idx)
        clean_desc, san2, alerts2 = sanitize_ui_text(str(raw_el.get("raw_desc") or ""), element_index=idx)
        all_alerts.extend(alerts1)
        all_alerts.extend(alerts2)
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
                raw_text_sanitized=(san1 or san2),
            )
        )

    visual_reasons = [str(r) for r in (portal_payload.get("visual_reasons") or []) if str(r)]
    needs_visual = bool(portal_payload.get("visual_blind_spot", False)) or bool(visual_reasons)
    raw_nodes = int(portal_payload.get("raw_nodes") or len(elements))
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

    raw_nodes_count = 0
    visual_fallback_reasons: list[str] = []
    all_alerts: list[SanitizerAlert] = []
    candidates: list[dict[str, Any]] = []
    seen_clickable_bounds: dict[tuple[int, int, int, int], int] = {}
    inferred_bundle = ""
    inferred_ability = ""
    bundle_counts: dict[str, int] = {}
    ability_by_bundle: dict[str, str] = {}
    window_ids_seen: set[str] = set()
    window_node_counts: dict[str, int] = {}
    window_min_top: dict[str, int] = {}
    window_ime_hits: set[str] = set()
    window_overlay_bundles: set[str] = set()
    window_perm_ids: set[str] = set()
    same_window_occs: list[tuple[Bounds, int, str]] = []
    dfs_seq = 0

    def _is_ime_bundle(b_name: str) -> bool:
        low_b = (b_name or "").lower()
        return any(tok in low_b for tok in ("inputmethod", "keyboard", ".ime"))

    def _walk(node: dict[str, Any], inside_clickable_parent: bool = False) -> None:
        nonlocal raw_nodes_count, inferred_bundle, inferred_ability, dfs_seq
        if not isinstance(node, dict):
            return
        dfs_seq += 1
        pre_seq = dfs_seq
        raw_nodes_count += 1
        attrs = node.get("attributes") or {}

        node_type = str(attrs.get("type") or "Unknown")
        raw_node_bundle = str(attrs.get("bundleName") or "")
        raw_node_ability = str(attrs.get("abilityName") or "")
        host_window_id = str(attrs.get("hostWindowId") or "").strip()
        if host_window_id:
            window_ids_seen.add(host_window_id)
            window_node_counts[host_window_id] = window_node_counts.get(host_window_id, 0) + 1
        if _is_ime_bundle(raw_node_bundle):
            window_ime_hits.add(host_window_id or raw_node_bundle)
        elif raw_node_bundle and any(tok in raw_node_bundle.lower() for tok in ("permissionmanager", "shell_assistant")):
            window_overlay_bundles.add(raw_node_bundle)
            if host_window_id:
                window_perm_ids.add(host_window_id)

        visible = _as_bool(attrs.get("visible"), default=True)
        if not visible:
            # Still scan invisible/hidden text for prompt-injection traps!
            hidden_text = (attrs.get("text") or attrs.get("description") or "").strip()
            if hidden_text:
                _, _, hidden_alerts = sanitize_ui_text(hidden_text, element_index=None)
                for alert in hidden_alerts:
                    alert.reason += "（隐藏不可见节点）"
                all_alerts.extend(hidden_alerts)
            return

        if node_type in SYSTEM_OVERLAY_TYPES:
            return
        if (
            raw_node_bundle
            and raw_node_bundle not in {"com.ohos.systemui", "com.huawei.shell_assistant"}
            and "permissionmanager" not in raw_node_bundle.lower()
            and not _is_ime_bundle(raw_node_bundle)
        ):
            bundle_counts[raw_node_bundle] = bundle_counts.get(raw_node_bundle, 0) + 1
            if raw_node_ability and raw_node_bundle not in ability_by_bundle:
                ability_by_bundle[raw_node_bundle] = raw_node_ability
            if not inferred_bundle:
                inferred_bundle = raw_node_bundle
        if not foreground_ability and not inferred_ability and raw_node_ability:
            inferred_ability = raw_node_ability
        bounds = parse_bounds(attrs.get("bounds"))
        if host_window_id and bounds is not None:
            prev_top = window_min_top.get(host_window_id)
            if prev_top is None or bounds.top < prev_top:
                window_min_top[host_window_id] = bounds.top

        # Track Web / XComponent / Canvas blind spots
        if node_type in VISUAL_FALLBACK_TYPES and bounds:
            coverage = bounds.area / screen_area
            if coverage >= 0.25:
                reason = f"Detected large {node_type} region ({int(coverage * 100)}% of screen)"
                if reason not in visual_fallback_reasons:
                    visual_fallback_reasons.append(reason)

        # Skip nodes outside viewport
        if bounds is not None:
            if (
                bounds.right <= 0
                or bounds.bottom <= 0
                or bounds.left >= screen_w
                or bounds.top >= screen_h
            ):
                return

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
        hint = (attrs.get("hint") or "").strip()
        if own_text.lower() in _NOISE_TEXT_VALUES:
            own_text = ""
        if desc.lower() in _NOISE_TEXT_VALUES:
            desc = ""
        el_id = str(attrs.get("id") or attrs.get("key") or "").strip()

        is_interactive = enabled and (clickable or long_clickable or editable or scrollable)
        hoisted_from_children = False
        effective_text = own_text or hint
        has_children = bool(node.get("children"))
        bounds_area_ratio = (bounds.area / screen_area) if bounds is not None else 0.0
        interactive_desc_count = (
            _count_interactive_descendants(node, max_count=2) if has_children else 0
        )
        own_semantic = bool(own_text or desc)
        has_descendant_text = bool(
            _collect_descendant_text(node, limit=1) if has_children and not own_semantic else []
        )

        # Generic actionable-wrapper rule (app/node-type agnostic):
        # a node that only wraps other actionable controls must not itself be a click
        # candidate -- its center would land on an arbitrary descendant control.
        # Keep true composite leaves (cards/buttons/day cells) that carry their own label.
        max_child_ratio = (
            _max_visible_child_area_ratio(node, bounds)
            if (not editable and not own_semantic and not el_id and has_children and bounds is not None and interactive_desc_count >= 1)
            else 0.0
        )
        is_wrapper_container = bool(
            is_interactive
            and not editable
            and has_children
            and interactive_desc_count >= 1
            and (
                (not own_semantic and (interactive_desc_count >= 2 or bounds_area_ratio >= 0.35 or max_child_ratio >= 0.85))
                or (interactive_desc_count >= 2 and bounds_area_ratio >= 0.35)
            )
        )
        # Large unlabeled clickable layers (full-width bars / decorative backdrops) with no
        # text anywhere in their subtree have no stable semantic identity; their center lands
        # on unrelated content. Cards that merely inherit text from static children are kept.
        is_decorative_empty_layer = bool(
            is_interactive
            and not editable
            and not own_semantic
            and not has_descendant_text
            and bounds is not None
            and (
                bounds_area_ratio >= 0.08
                or (
                    has_children
                    and bounds.width >= int(screen_w * 0.85)
                    and bounds.height >= int(screen_h * 0.02)
                )
            )
        )
        is_wrapper_container = is_wrapper_container or is_decorative_empty_layer
        # An unlabeled generic interactive descendant nested inside an already emitted
        # clickable target is a redundant duplicate hit area (e.g. inner wrappers of a
        # calendar cell or list card). Explicit ArkUI control types are still kept.
        is_redundant_nested_target = bool(
            inside_clickable_parent
            and not editable
            and not own_semantic
            and node_type not in CLICKABLE_HINT_TYPES
            and node_type not in EDITABLE_TYPES
        )

        if is_interactive and not is_wrapper_container and bounds is not None and has_children:
            if not effective_text and not desc:
                child_texts = _collect_descendant_text(node, limit=12)
                if child_texts:
                    effective_text = " | ".join(child_texts)
                    hoisted_from_children = True
            elif not editable and interactive_desc_count < 2:
                # Parent clickable card already carries a title; keep distinct descendant price/rating/subtitle snippets
                base_blob = f"{effective_text} {desc}".lower()
                extra_texts = [
                    t
                    for t in _collect_descendant_text(node, limit=12)
                    if t.lower() not in base_blob
                ]
                if extra_texts:
                    merged = ([effective_text] if effective_text else []) + extra_texts
                    effective_text = " | ".join(merged[:12])

        should_emit = False
        node_bundle = str(attrs.get("bundleName") or foreground_bundle)
        # Filter HarmonyOS status bar & top-left "return to previous app" / Live Window pills
        # (center y <= 3.6% height, bottom <= 4.8% height — well above app nav bars at y >= 130px)
        in_status_bar = (
            bounds is not None
            and screen_h >= 1000
            and (
                (
                    bounds.bottom <= int(screen_h * 0.04)
                    and (not (clickable or editable) or node_bundle == "com.ohos.systemui")
                )
                or (
                    bounds.center[1] <= int(screen_h * 0.036)
                    and bounds.bottom <= int(screen_h * 0.048)
                    and not editable
                )
                or effective_text.lower() in SYSTEM_OVERLAY_TEXTS
            )
        )
        # Do not emit a container TabBar/Tabs row or hoisted multi-button layout wrapper
        # when it wraps individual clickable leaf items (tapping center hits a random child).
        is_multi_tab_container = (
            node_type in {"TabBar", "Tabs"}
            and has_children
            and _has_interactive_descendant(node)
        )
        is_multi_action_container = (
            has_children
            and not editable
            and hoisted_from_children
            and node_type in LAYOUT_CONTAINER_TYPES
            and _count_interactive_descendants(node, max_count=2) >= 2
        )
        replace_idx: int | None = None
        if (
            bounds is not None
            and (editable or (bounds.width >= 12 and bounds.height >= 12))
            and not in_status_bar
            and not is_multi_tab_container
            and not is_multi_action_container
            and not is_wrapper_container
            and not is_redundant_nested_target
        ):
            # Skip root / full-viewport container wrappers (e.g. SCBDesktop_Flex_Desktop)
            is_fullscreen_wrapper = (
                bounds.area >= screen_area * 0.80
                and not editable
                and node_type in LAYOUT_CONTAINER_TYPES
            )
            # Skip redundant child Image inside an already-emitted clickable container
            is_redundant_icon = inside_clickable_parent and node_type == "Image" and not own_text
            # Skip pure scrollable wrappers with no semantic label (SCROLL_DOWN/UP handle scrolling)
            is_unnamed_scroll_only = (
                scrollable
                and not (clickable or long_clickable or editable)
                and not effective_text
                and not desc
            )
            # Skip unnamed clickable layout containers that merely wrap semantic children
            is_unnamed_container_wrapper = (
                has_children
                and not editable
                and node_type in LAYOUT_CONTAINER_TYPES
                and not effective_text
                and not desc
                and not el_id
            )
            if (
                is_interactive
                and not is_fullscreen_wrapper
                and not is_redundant_icon
                and not is_unnamed_scroll_only
                and not is_unnamed_container_wrapper
            ):
                bkey = (bounds.left, bounds.top, bounds.right, bounds.bottom)
                existing_idx = seen_clickable_bounds.get(bkey)
                if existing_idx is None:
                    seen_clickable_bounds[bkey] = len(candidates)
                    should_emit = True
                elif (
                    (editable and not candidates[existing_idx]["editable"])
                    or (
                        not candidates[existing_idx]["raw_text"]
                        and not candidates[existing_idx]["raw_desc"]
                        and (effective_text or desc)
                    )
                ):
                    # Inner editable or semantic node overrides empty outer wrapper at same bounds
                    replace_idx = existing_idx
            elif (
                include_non_interactive_text
                and not inside_clickable_parent
                and not is_fullscreen_wrapper
                and (effective_text or desc)
                and node_type not in {"RootNode", "root"}
            ):
                should_emit = True

        tracked_idx: int | None = None
        if replace_idx is not None and bounds is not None:
            prev = candidates[replace_idx]
            candidates[replace_idx] = {
                "node_type": node_type,
                "raw_text": effective_text or prev["raw_text"],
                "raw_desc": desc or prev["raw_desc"],
                "element_id": el_id or prev["element_id"],
                "bounds": bounds,
                "clickable": clickable or long_clickable or prev["clickable"],
                "scrollable": scrollable or prev["scrollable"],
                "editable": editable or prev["editable"],
                "enabled": enabled,
                "checked": checked or prev["checked"],
                "selected": selected or prev.get("selected", False),
                "bundle_name": node_bundle or prev["bundle_name"],
                "window_id": host_window_id or prev.get("window_id", ""),
                "_post_seq": pre_seq,
            }
            tracked_idx = replace_idx
        elif should_emit and bounds is not None:
            tracked_idx = len(candidates)
            candidates.append(
                {
                    "node_type": node_type,
                    "raw_text": effective_text,
                    "raw_desc": desc,
                    "element_id": el_id,
                    "bounds": bounds,
                    "clickable": clickable or long_clickable,
                    "scrollable": scrollable,
                    "editable": editable,
                    "enabled": enabled,
                    "checked": checked,
                    "selected": selected,
                    "bundle_name": node_bundle,
                    "window_id": host_window_id,
                    "_post_seq": pre_seq,
                }
            )

        # Suppress duplicate inner static Text / decorative Image once a clickable
        # container already carries text/description on its own node.
        child_inside_clickable = inside_clickable_parent or (
            should_emit
            and not is_wrapper_container
            and (clickable or long_clickable)
            and (
                hoisted_from_children
                or bool(effective_text or desc)
                or node_type in {"GridItem", "ListItem", "Button", "MenuItem", "TabBar"}
            )
        )
        for child in node.get("children") or []:
            _walk(child, inside_clickable_parent=child_inside_clickable)
        if tracked_idx is not None and tracked_idx < len(candidates):
            candidates[tracked_idx]["_post_seq"] = dfs_seq

        if bounds is not None and not in_status_bar and node_type not in {"RootNode", "root"}:
            explicit_modal = _is_modal_container_type(node_type) and bounds.width >= 100 and bounds.height >= 80
            blocking_scrim = bool(clickable and not editable and node_type in LAYOUT_CONTAINER_TYPES and bounds_area_ratio >= 0.35)
            solid_floating_panel = bool(
                node_type in LAYOUT_CONTAINER_TYPES
                and not scrollable
                and bounds_area_ratio < 0.72
                and bounds.width >= int(screen_w * 0.30)
                and bounds.height >= 60
                and (clickable or (interactive_desc_count >= 2 and (own_semantic or has_descendant_text)))
            )
            if explicit_modal or blocking_scrim or solid_floating_panel:
                same_window_occs.append((bounds, pre_seq, host_window_id))

    _walk(layout_tree, inside_clickable_parent=False)
    candidates = _dedup_nested_same_label_candidates(candidates)
    non_launcher_counts = {
        b: cnt
        for b, cnt in bundle_counts.items()
        if b not in {"com.ohos.sceneboard", "com.ohos.launcher", "com.huawei.hmos.launcher"}
        and not _is_ime_bundle(b)
    }
    preferred_counts = non_launcher_counts or bundle_counts
    dominant_tree_bundle = (
        max(preferred_counts, key=lambda b: preferred_counts[b]) if preferred_counts else ""
    )
    fg_tree_count = bundle_counts.get(foreground_bundle, 0) if foreground_bundle else 0
    dominant_count = preferred_counts.get(dominant_tree_bundle, 0) if dominant_tree_bundle else 0
    if dominant_tree_bundle and (
        not foreground_bundle
        or foreground_bundle in {"com.huawei.shell_assistant", "com.ohos.systemui", "com.ohos.sceneboard"}
        or _is_ime_bundle(foreground_bundle)
        or (fg_tree_count == 0 and dominant_count >= 1)
    ):
        resolved_fg_bundle = dominant_tree_bundle
        resolved_fg_ability = ability_by_bundle.get(dominant_tree_bundle) or foreground_ability or inferred_ability
    else:
        resolved_fg_bundle = foreground_bundle or inferred_bundle
        resolved_fg_ability = foreground_ability or inferred_ability

    # Suppress top heads-up notification banners / foreign-app overlays (e.g. instant messaging
    # toast banners) so they never masquerade as [0] or top search bars inside the active app.
    def _primary_win_score(wid: str) -> int:
        if wid in window_ime_hits or wid in window_perm_ids:
            return -1
        base = window_node_counts.get(wid, 0)
        if resolved_fg_bundle and any(
            str(c.get("window_id") or "") == wid and str(c.get("bundle_name") or "") == resolved_fg_bundle
            for c in candidates
        ):
            base += 100000
        return base

    non_aux_wids = [wid for wid in window_node_counts if wid not in window_ime_hits and wid not in window_perm_ids]
    if non_aux_wids:
        primary_wid = max(non_aux_wids, key=_primary_win_score)
    else:
        primary_wid = (
            max(window_node_counts, key=lambda wid: window_node_counts[wid])
            if window_node_counts
            else ""
        )
    suppressed_top_banner = False
    if (
        resolved_fg_bundle
        and resolved_fg_bundle
        not in {
            "com.ohos.systemui",
            "com.ohos.sceneboard",
            "com.ohos.launcher",
            "com.huawei.hmos.launcher",
        }
        and screen_h > 0
    ):
        top_zone_limit = int(screen_h * 0.22)
        banner_bottom_limit = int(screen_h * 0.24)
        banner_max_h = int(screen_h * 0.16)
        kept_candidates: list[dict[str, Any]] = []
        for cand in candidates:
            b = cand["bounds"]
            cb = str(cand.get("bundle_name") or "").strip()
            c_wid = str(cand.get("window_id") or "").strip()
            is_perm_or_ime = bool(
                cb
                and any(
                    tok in cb.lower()
                    for tok in ("permissionmanager", "inputmethod", "keyboard", ".ime")
                )
            )
            is_foreign_top = bool(
                b.top <= top_zone_limit
                and not cand.get("editable")
                and cb
                and cb != resolved_fg_bundle
                and not is_perm_or_ime
            )
            is_secondary_top_strip = bool(
                len(window_ids_seen) >= 2
                and primary_wid
                and c_wid
                and c_wid != primary_wid
                and c_wid not in window_ime_hits
                and not is_perm_or_ime
                and not cand.get("editable")
                and b.top <= top_zone_limit
                and b.bottom <= banner_bottom_limit
                and b.height <= banner_max_h
            )
            if is_foreign_top or is_secondary_top_strip:
                suppressed_top_banner = True
                continue
            kept_candidates.append(cand)
        if kept_candidates:
            candidates = kept_candidates

    # Cross-window & same-window Z-order 5-point occlusion pruning
    if candidates:
        win_occs: list[tuple[str, Bounds]] = []
        for wid in window_ids_seen:
            is_upper = (wid in window_ime_hits) or (wid in window_perm_ids) or (len(window_ids_seen) >= 2 and wid != primary_wid)
            if not is_upper:
                continue
            owned = [c for c in candidates if str(c.get("window_id") or "") == wid]
            if not any(c.get("clickable") or c.get("editable") for c in owned):
                continue
            box_bounds = [
                c["bounds"] for c in owned if c["bounds"].area < screen_area * 0.85
            ] + [
                ob for ob, _, owid in same_window_occs if owid == wid and ob.area < screen_area * 0.85
            ]
            if box_bounds:
                win_box = Bounds(
                    left=min(b.left for b in box_bounds),
                    top=min(b.top for b in box_bounds),
                    right=max(b.right for b in box_bounds),
                    bottom=max(b.bottom for b in box_bounds),
                )
                if win_box.width > 0 and win_box.height > 0:
                    win_occs.append((wid, win_box))
        if same_window_occs or win_occs:
            visible_cands: list[dict[str, Any]] = []
            for cand in candidates:
                cb = cand["bounds"]
                c_wid = str(cand.get("window_id") or "")
                post_seq = int(cand.get("_post_seq", 0))
                occluded = any(
                    c_wid != u_wid and _is_5pt_occluded_by(cb, u_box)
                    for u_wid, u_box in win_occs
                )
                if not occluded:
                    for occ_b, occ_pre, occ_wid in same_window_occs:
                        same_win = (not occ_wid) or (not c_wid) or (occ_wid == c_wid)
                        if same_win and post_seq < occ_pre and _is_5pt_occluded_by(cb, occ_b):
                            occluded = True
                            break
                if not occluded:
                    visible_cands.append(cand)
            if visible_cands and any(c.get("clickable") or c.get("editable") for c in visible_cands):
                candidates = visible_cands

    # Sort deterministically top-to-bottom, left-to-right (reading order)
    candidates.sort(key=lambda c: (c["bounds"].top // 24, c["bounds"].left))
    # Semantic actionable candidates are preserved first; static text keeps a reserve for
    # screen reading; sampling only applies when the screen still exceeds the budget.
    candidates = _sample_candidates(candidates, max_elements)

    elements: list[UIElement] = []
    for idx, cand in enumerate(candidates):
        clean_text, san1, alerts1 = sanitize_ui_text(cand["raw_text"], element_index=idx)
        clean_desc, san2, alerts2 = sanitize_ui_text(cand["raw_desc"], element_index=idx)
        all_alerts.extend(alerts1)
        all_alerts.extend(alerts2)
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
                raw_text_sanitized=(san1 or san2),
            )
        )

    ime_window_visible = bool(window_ime_hits)
    overlay_window_visible = bool(window_overlay_bundles or suppressed_top_banner)
    if len(window_ids_seen) >= 2:
        primary_wid = max(window_node_counts, key=lambda wid: window_node_counts[wid])
        for wid in window_ids_seen:
            if wid == primary_wid or wid in window_ime_hits:
                continue
            w_top = window_min_top.get(wid, 0)
            if screen_h > 0 and w_top >= int(screen_h * 0.45):
                # Secondary bottom-half window alongside primary window typically indicates IME/sheet
                ime_window_visible = ime_window_visible or any(
                    el.window_id == wid and any(k in (el.text + el.description).lower() for k in ("粘贴", "空格", "换行", "输入", "完成", "键盘"))
                    for el in elements
                )
            overlay_window_visible = True

    # Flag visual fallback only if interactive elements are sparse (e.g. unadapted Flutter/Game)
    interactive_count = sum(1 for e in elements if e.clickable or e.editable)
    if raw_nodes_count > 0 and interactive_count == 0 and not visual_fallback_reasons:
        visual_fallback_reasons.append("No interactive ArkUI elements found in dumpLayout")
    elif interactive_count >= 4 and visual_fallback_reasons:
        # App already exposes usable Semantics / child controls despite XComponent/Web container
        visual_fallback_reasons = []

    # Compute deterministic screen fingerprint across ALL elements (covers lower-half grids & checked states)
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
        window_count=max(1, len(window_ids_seen)),
        ime_window_visible=ime_window_visible,
        overlay_window_visible=overlay_window_visible,
    )
