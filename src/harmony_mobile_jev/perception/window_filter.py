"""Cross-window Z-order occlusion pruning and foreground window resolution."""

from __future__ import annotations

from typing import Any

from ..core.models import Bounds, UIElement

SYSTEM_DEPRIORITIZED_BUNDLES = frozenset({
    "com.ohos.sceneboard",
    "com.ohos.launcher",
    "com.huawei.hmos.launcher",
})


def _is_ime_bundle(b_name: str) -> bool:
    low_b = (b_name or "").lower()
    return any(tok in low_b for tok in ("inputmethod", "keyboard", ".ime"))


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


def resolve_foreground_bundle(
    bundle_counts: dict[str, int],
    ability_by_bundle: dict[str, str],
    foreground_bundle: str,
    foreground_ability: str,
    inferred_bundle: str,
    inferred_ability: str,
) -> tuple[str, str]:
    """Infer the active foreground app bundle/ability from layout node frequency."""
    non_launcher_counts = {
        b: cnt
        for b, cnt in bundle_counts.items()
        if b not in SYSTEM_DEPRIORITIZED_BUNDLES and not _is_ime_bundle(b)
    }
    fg_is_system = (
        not foreground_bundle
        or foreground_bundle in {"com.huawei.shell_assistant", "com.ohos.systemui", "com.ohos.sceneboard"}
        or _is_ime_bundle(foreground_bundle)
    )
    preferred_counts = non_launcher_counts if (non_launcher_counts or fg_is_system) else {}
    if not preferred_counts and fg_is_system:
        preferred_counts = bundle_counts
    dominant_tree_bundle = (
        max(preferred_counts, key=lambda b: preferred_counts[b]) if preferred_counts else ""
    )
    fg_tree_count = bundle_counts.get(foreground_bundle, 0) if foreground_bundle else 0
    dominant_count = preferred_counts.get(dominant_tree_bundle, 0) if dominant_tree_bundle else 0
    if dominant_tree_bundle and (
        fg_is_system
        or (fg_tree_count == 0 and dominant_count >= 1)
    ):
        resolved_bundle = dominant_tree_bundle
        resolved_ability = ability_by_bundle.get(dominant_tree_bundle) or foreground_ability or inferred_ability
    else:
        resolved_bundle = foreground_bundle or inferred_bundle
        resolved_ability = foreground_ability or inferred_ability
    return resolved_bundle, resolved_ability


def select_primary_window(
    window_node_counts: dict[str, int],
    window_ime_hits: set[str],
    window_perm_ids: set[str],
    resolved_fg_bundle: str,
    candidates: list[dict[str, Any]],
) -> str:
    """Pick the main app window ID, excluding IME and permission overlays."""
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

    non_aux_wids = [
        wid for wid in window_node_counts if wid not in window_ime_hits and wid not in window_perm_ids
    ]
    if non_aux_wids:
        return max(non_aux_wids, key=_primary_win_score)
    return max(window_node_counts, key=lambda wid: window_node_counts[wid]) if window_node_counts else ""


def suppress_top_banners(
    candidates: list[dict[str, Any]],
    *,
    resolved_fg_bundle: str,
    screen_h: int,
    window_ids_seen: set[str],
    primary_wid: str,
    window_ime_hits: set[str],
) -> tuple[list[dict[str, Any]], bool]:
    """Suppress top heads-up notification banners / foreign-app overlays."""
    suppressed_top_banner = False
    if (
        resolved_fg_bundle
        and resolved_fg_bundle
        not in {"com.ohos.systemui", *SYSTEM_DEPRIORITIZED_BUNDLES}
        and screen_h > 0
    ):
        top_zone_limit = int(screen_h * 0.22)
        banner_bottom_limit = int(screen_h * 0.24)
        banner_max_h = int(screen_h * 0.16)
        kept: list[dict[str, Any]] = []
        for cand in candidates:
            b = cand["bounds"]
            cb = str(cand.get("bundle_name") or "").strip()
            c_wid = str(cand.get("window_id") or "").strip()
            is_perm_or_ime = bool(
                cb and any(tok in cb.lower() for tok in ("permissionmanager", "inputmethod", "keyboard", ".ime"))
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
            kept.append(cand)
        if kept:
            return kept, suppressed_top_banner
    return candidates, suppressed_top_banner


def prune_occluded_candidates(
    candidates: list[dict[str, Any]],
    *,
    window_ids_seen: set[str],
    window_ime_hits: set[str],
    window_perm_ids: set[str],
    primary_wid: str,
    same_window_occs: list[tuple[Bounds, int, str]],
    screen_area: int,
) -> list[dict[str, Any]]:
    """Cross-window & same-window Z-order 5-point occlusion pruning."""
    if not candidates:
        return candidates
    win_occs: list[tuple[str, Bounds]] = []
    for wid in window_ids_seen:
        is_upper = (
            (wid in window_ime_hits)
            or (wid in window_perm_ids)
            or (len(window_ids_seen) >= 2 and wid != primary_wid)
        )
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
    if not (same_window_occs or win_occs):
        return candidates
    visible: list[dict[str, Any]] = []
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
            visible.append(cand)
    visible_out = visible if visible else ([] if (same_window_occs or win_occs) else candidates)
    # Drop unnamed/chrome soft-keyboard (IME) toolbar nodes while keeping explicit action keys
    # (e.g. 粘贴/确认/搜索/完成) and preserving `ime_window_visible=True`.
    _KEEP_IME_ACTIONS = (
        "粘贴", "确认", "确定", "搜索", "完成", "前往", "发送", "回车",
        "paste", "confirm", "search", "done", "go", "send", "enter",
    )
    if window_ime_hits and visible_out:
        filtered: list[dict[str, Any]] = []
        for c in visible_out:
            is_ime_node = (
                str(c.get("window_id") or "") in window_ime_hits
                or _is_ime_bundle(str(c.get("bundle_name") or ""))
            )
            if not is_ime_node:
                filtered.append(c)
                continue
            txt = f"{c.get('raw_text') or ''} {c.get('raw_desc') or ''}".strip().lower()
            if txt and any(tok in txt for tok in _KEEP_IME_ACTIONS):
                filtered.append(c)
        if filtered:
            visible_out = filtered
    return visible_out


def detect_window_overlays(
    window_ids_seen: set[str],
    window_node_counts: dict[str, int],
    window_ime_hits: set[str],
    window_overlay_bundles: set[str],
    suppressed_top_banner: bool,
    window_min_top: dict[str, int],
    screen_h: int,
    elements: list[UIElement],
    *,
    primary_wid: str = "",
) -> tuple[bool, bool]:
    """Detect whether an IME or secondary overlay window is visible on screen."""
    ime_visible = bool(window_ime_hits)
    overlay_visible = bool(window_overlay_bundles or suppressed_top_banner)
    if len(window_ids_seen) >= 2:
        eff_primary = primary_wid or (
            max(window_node_counts, key=lambda wid: window_node_counts[wid])
            if window_node_counts
            else ""
        )
        for wid in window_ids_seen:
            if wid == eff_primary or wid in window_ime_hits:
                continue
            w_top = window_min_top.get(wid, 0)
            if screen_h > 0 and w_top >= int(screen_h * 0.45):
                ime_visible = ime_visible or any(
                    el.window_id == wid
                    and any(k in (el.text + el.description).lower() for k in ("粘贴", "空格", "换行", "输入", "完成", "键盘"))
                    for el in elements
                )
            overlay_visible = True
    return ime_visible, overlay_visible
