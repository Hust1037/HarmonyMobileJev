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
import re
from typing import Any

from ..core.models import Bounds, NormalizedScreen, SanitizerAlert, UIElement
from .sanitizer import (
    BOUNDS_RE,
    CLICKABLE_HINT_TYPES,
    EDITABLE_TYPES,
    INJECTION_PATTERNS,
    LAYOUT_CONTAINER_TYPES,
    SYSTEM_OVERLAY_TEXTS,
    SYSTEM_OVERLAY_TYPES,
    VISUAL_FALLBACK_TYPES,
    _NOISE_TEXT_VALUES,
    _as_bool,
    _collect_descendant_text,
    _count_interactive_descendants,
    _dedup_nested_same_label_candidates,
    _has_interactive_descendant,
    _infer_screen_size,
    parse_bounds,
    sanitize_ui_text,
)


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
    max_elements: int = 80,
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
    for raw_el in raw_els[:max_elements]:
        if not isinstance(raw_el, dict):
            continue
        rb = raw_el.get("bounds")
        if isinstance(rb, (list, tuple)) and len(rb) == 4:
            bounds = Bounds(int(rb[0]), int(rb[1]), int(rb[2]), int(rb[3]))
        else:
            parsed_b = parse_bounds(rb)
            if parsed_b is None:
                continue
            bounds = parsed_b

        idx = len(elements)
        clean_text, san1, alerts1 = sanitize_ui_text(str(raw_el.get("text") or ""), element_index=idx)
        clean_desc, san2, alerts2 = sanitize_ui_text(str(raw_el.get("desc") or raw_el.get("description") or ""), element_index=idx)
        all_alerts.extend(alerts1)
        all_alerts.extend(alerts2)
        elements.append(
            UIElement(
                index=idx,
                node_type=str(raw_el.get("type") or raw_el.get("node_type") or "Unknown"),
                text=clean_text,
                element_id=str(raw_el.get("id") or raw_el.get("element_id") or ""),
                description=clean_desc,
                bounds=bounds,
                clickable=bool(raw_el.get("clickable", False)),
                scrollable=bool(raw_el.get("scrollable", False)),
                editable=bool(raw_el.get("editable", False)),
                enabled=bool(raw_el.get("enabled", True)),
                checked=bool(raw_el.get("checked", False)),
                selected=bool(raw_el.get("selected", False)),
                bundle_name=str(raw_el.get("bundle") or raw_el.get("bundle_name") or fg_bundle),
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
    max_elements: int = 80,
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

    def _is_ime_bundle(b_name: str) -> bool:
        low_b = (b_name or "").lower()
        return any(tok in low_b for tok in ("inputmethod", "keyboard", ".ime"))

    def _walk(node: dict[str, Any], inside_clickable_parent: bool = False) -> None:
        nonlocal raw_nodes_count, inferred_bundle, inferred_ability
        if not isinstance(node, dict):
            return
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

        if is_interactive and bounds is not None and has_children:
            if not effective_text and not desc:
                child_texts = _collect_descendant_text(node, limit=12)
                if child_texts:
                    effective_text = " | ".join(child_texts)
                    hoisted_from_children = True
            elif not editable and _count_interactive_descendants(node, max_count=2) < 2:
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
            }
        elif should_emit and bounds is not None:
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
                }
            )

        # Suppress duplicate inner static Text / decorative Image once a clickable
        # container already carries text/description on its own node.
        child_inside_clickable = inside_clickable_parent or (
            should_emit
            and (clickable or long_clickable)
            and (
                hoisted_from_children
                or bool(effective_text or desc)
                or node_type in {"GridItem", "ListItem", "Button", "MenuItem", "TabBar"}
            )
        )
        for child in node.get("children") or []:
            _walk(child, inside_clickable_parent=child_inside_clickable)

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

    # Sort deterministically top-to-bottom, left-to-right (reading order)
    candidates.sort(key=lambda c: (c["bounds"].top // 24, c["bounds"].left))

    # Head + mid + tail sampling keeps top entries, bottom nav/confirm buttons, and footer summaries
    if len(candidates) > max_elements:
        def _head_mid_tail_idx(pool: list[int], cap: int) -> list[int]:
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
                    out.extend(mid_pool[int(i * step)] for i in range(mid_n))
            if tail_n > 0:
                out.extend(pool[-tail_n:])
            return out

        interactive_pos = [
            i for i, c in enumerate(candidates) if c["clickable"] or c["editable"]
        ]
        static_pos = [
            i
            for i, c in enumerate(candidates)
            if not (c["clickable"] or c["editable"]) and (c["raw_text"] or c["raw_desc"])
        ]
        static_reserve = min(len(static_pos), max(4, max_elements // 6)) if static_pos else 0
        interactive_cap = max(1, max_elements - static_reserve)
        chosen_pos = set(_head_mid_tail_idx(interactive_pos, interactive_cap))
        for i in _head_mid_tail_idx(static_pos, max_elements - len(chosen_pos)):
            if len(chosen_pos) >= max_elements:
                break
            chosen_pos.add(i)
        for i in range(len(candidates)):
            if len(chosen_pos) >= max_elements:
                break
            chosen_pos.add(i)
        candidates = [candidates[i] for i in sorted(chosen_pos)]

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
