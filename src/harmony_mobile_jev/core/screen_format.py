"""Screen formatting, spatial zoning, and compact signature helpers."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .screen import NormalizedScreen, UIElement

_SIG_NUM_NORMALIZE_RE = re.compile(r"\d+")
_PUA_GLYPH_RE = re.compile(r"[\ue000-\uf8ff]+")
_SYNTHETIC_ARKUI_ID_RE = re.compile(
    r"^(?:(?:View|Text|Paragraph|Span|Image|Button|Custom|Row|Column|Flex|Stack|webx_capi_\w+)\([^)]*\)(?:@0x[0-9a-f]+)?)$",
    re.IGNORECASE,
)


def is_horizontal_tab_like(screen: NormalizedScreen, el: UIElement) -> bool:
    """Detect top-header horizontal tab/filter chips shared across search/feed pages."""
    if (
        not el.clickable
        or el.editable
        or screen.screen_height <= 0
        or screen.screen_width <= 0
        or el.bounds.top > int(screen.screen_height * 0.24)
        or el.bounds.height > int(screen.screen_height * 0.065)
        or el.bounds.width >= int(screen.screen_width * 0.35)
    ):
        return False
    el_cy = el.bounds.center[1]
    row_tol = max(45, el.bounds.height)
    peers = sum(
        1
        for other in screen.elements
        if other.index != el.index
        and other.clickable
        and not other.editable
        and other.bounds.width < int(screen.screen_width * 0.35)
        and abs(other.bounds.center[1] - el_cy) <= row_tol
    )
    return peers >= 2


def horizontal_row_slot(screen: NormalizedScreen, el: UIElement) -> tuple[int, int] | None:
    """Return 1-based `(rank, total)` left-to-right position among horizontal clickable peers."""
    if (
        not el.clickable
        or el.editable
        or screen.screen_width <= 0
        or screen.screen_height <= 0
        or el.bounds.width >= int(screen.screen_width * 0.45)
    ):
        return None
    el_cy = el.bounds.center[1]
    row_tol = max(45, el.bounds.height)
    row_items = [
        other
        for other in screen.elements
        if other.clickable
        and not other.editable
        and other.bounds.width < int(screen.screen_width * 0.45)
        and abs(other.bounds.center[1] - el_cy) <= row_tol
    ]
    if len(row_items) < 2:
        return None
    row_items.sort(key=lambda item: (item.bounds.center[0], item.index))
    for idx, item in enumerate(row_items, start=1):
        if item.index == el.index:
            return idx, len(row_items)
    return None


def _duplicate_interactive_labels(screen: NormalizedScreen) -> set[str]:
    """Return normalized labels shared by >=2 clickable/editable controls on screen."""
    counts: dict[str, int] = {}
    for el in screen.elements:
        if not (el.clickable or el.editable):
            continue
        raw = (el.text or el.hint or el.description).strip().lower()
        if not raw:
            continue
        counts[raw] = counts.get(raw, 0) + 1
    return {lbl for lbl, cnt in counts.items() if cnt >= 2}


def _is_bottom_nav_item(screen: NormalizedScreen, el: UIElement) -> bool:
    """True only when `el` sits inside a real horizontal bottom-nav row (3–6 non-grid items)."""
    if (
        not el.clickable
        or el.editable
        or screen.screen_height <= 0
        or screen.screen_width <= 0
        or el.bounds.bottom < int(screen.screen_height * 0.86)
        or el.bounds.width >= int(screen.screen_width * 0.45)
        or el.bounds.height > int(screen.screen_height * 0.11)
    ):
        return False
    el_cy = el.bounds.center[1]
    row_tol = min(
        max(36, int(el.bounds.height * 0.45)),
        max(36, int(screen.screen_height * 0.04)),
    )
    adj_max_dy = max(int(el.bounds.height * 1.6), int(screen.screen_height * 0.12))
    width_tol = max(24, int(el.bounds.width * 0.25))
    peers = 0
    adjacent_row_similar = 0
    for other in screen.elements:
        if (
            other.index == el.index
            or not other.clickable
            or other.editable
            or other.bounds.width >= int(screen.screen_width * 0.45)
        ):
            continue
        dy = abs(other.bounds.center[1] - el_cy)
        if dy <= row_tol and other.bounds.bottom >= int(screen.screen_height * 0.86):
            peers += 1
        elif (
            row_tol < dy <= adj_max_dy
            and abs(other.bounds.width - el.bounds.width) <= width_tol
        ):
            adjacent_row_similar += 1
    if adjacent_row_similar >= 2:
        return False
    return 2 <= peers <= 5


def element_zone_tag(
    screen: NormalizedScreen,
    el: UIElement,
    *,
    compact_for_jev: bool = False,
    dup_labels: set[str] | None = None,
) -> str:
    """Concise vertical + horizontal/row-slot cue for spatial disambiguation."""
    if screen.screen_height <= 0:
        return ""
    raw_lbl = _PUA_GLYPH_RE.sub("", (el.text or el.hint or el.description)).strip(" ,，|/·•")
    has_label = bool(raw_lbl) and not bool(_SYNTHETIC_ARKUI_ID_RE.match(raw_lbl))
    is_dup = bool(
        has_label
        and (el.clickable or el.editable)
        and (
            raw_lbl.lower() in dup_labels
            if dup_labels is not None
            else raw_lbl.lower() in _duplicate_interactive_labels(screen)
        )
    )
    x_pct = (
        max(0, min(99, int(round(el.bounds.center[0] * 100 / screen.screen_width))))
        if screen.screen_width > 0
        else 50
    )
    y_pct = max(0, min(99, int(round(el.bounds.center[1] * 100 / screen.screen_height))))
    need_spatial = (not has_label) or is_dup
    slot = (
        horizontal_row_slot(screen, el)
        if (el.clickable or el.editable)
        and (need_spatial or (12 <= y_pct <= 85))
        else None
    )
    row_pair = bool(slot is not None and 2 <= slot[1] <= 3 and 12 <= y_pct <= 85)
    if row_pair:
        need_spatial = True
    slot_tag = ""
    if slot is not None:
        rank, total = slot
        edge = "L" if rank == 1 else ("R" if rank == total else "")
        slot_tag = f"{rank}/{total}{edge}"

    if compact_for_jev:
        if is_horizontal_tab_like(screen, el):
            if slot_tag:
                return f"[tab {slot_tag}]"
            return f"[tab @{x_pct}%]" if is_dup else "[tab]"
        if _is_bottom_nav_item(screen, el):
            if slot_tag:
                return f"[nav {slot_tag}]"
            return f"[nav @{x_pct}%]" if need_spatial else "[nav]"
        if need_spatial and (el.clickable or el.editable):
            return f"[@{x_pct}%,{y_pct}% {slot_tag}]" if slot_tag else f"[@{x_pct}%,{y_pct}%]"
        return ""
    if is_horizontal_tab_like(screen, el):
        if need_spatial:
            return f"@{x_pct}%,{y_pct}%,tab({slot_tag})" if slot_tag else f"@{x_pct}%,{y_pct}%,tab"
        return f"@{y_pct}%,tab"
    if _is_bottom_nav_item(screen, el):
        if need_spatial:
            return f"@{x_pct}%,{y_pct}%,nav({slot_tag})" if slot_tag else f"@{x_pct}%,{y_pct}%,nav"
        return f"@{y_pct}%,nav"
    if need_spatial and (el.clickable or el.editable):
        return f"@{x_pct}%,{y_pct}%({slot_tag})" if slot_tag else f"@{x_pct}%,{y_pct}%"
    if (
        screen.screen_width > 0
        and el.bounds.width >= int(screen.screen_width * 0.50)
        and el.bounds.height >= int(screen.screen_height * 0.055)
        and el.bounds.top >= int(screen.screen_height * 0.16)
    ):
        return f"@{y_pct}%,card"
    return f"@{y_pct}%"


def _pick_head_mid_tail(items: list[UIElement], cap: int) -> list[UIElement]:
    if len(items) <= cap:
        return list(items)
    if cap <= 2:
        return list(items[:cap])
    tail_n = min(max(2, cap // 5), len(items) // 3)
    head_n = min(max(2, cap // 3), len(items) - tail_n)
    mid_n = max(0, cap - head_n - tail_n)
    chosen = list(items[:head_n])
    if mid_n > 0:
        mid_pool = items[head_n : len(items) - tail_n]
        if len(mid_pool) <= mid_n:
            chosen.extend(mid_pool)
        else:
            step = len(mid_pool) / float(mid_n)
            chosen.extend(mid_pool[int(i * step)] for i in range(mid_n))
    if tail_n > 0:
        chosen.extend(items[-tail_n:])
    return chosen


_CONSENT_ROW_RE = re.compile(
    r"(?:阅读并同意|已阅读|请阅读|同意.*(?:协议|隐私|条款)|(?:用户协议|隐私政策|隐私协议))"
)


def _format_borrowed_tag(btxt: str) -> str:
    if btxt.startswith("checkbox:"):
        return f"checkbox({btxt[9:]})"
    return f"icon({btxt})"


def _infer_left_consent_checkboxes(
    screen: NormalizedScreen,
    unlabelled: list[UIElement],
    out: dict[int, str],
) -> None:
    """Label small unnamed squares immediately left of consent/agreement text as `checkbox(...)`."""
    sw = max(1, screen.screen_width or 1080)
    sh = max(1, screen.screen_height or 2400)
    max_w, max_h = int(sw * 0.18), int(sh * 0.08)
    consent_els = [
        el for el in screen.elements
        if (el.text or el.description) and _CONSENT_ROW_RE.search(f"{el.text} {el.description}")
    ]
    if not consent_els:
        return
    for target in unlabelled:
        if target.index in out:
            continue
        tb = target.bounds
        if tb.width < 8 or tb.height < 8 or tb.width > max_w or tb.height > max_h:
            continue
        ratio = tb.width / max(1, tb.height)
        if not (0.45 <= ratio <= 2.2):
            continue
        tcx, tcy = tb.center
        row_tol = max(48, tb.height)
        for other in consent_els:
            if other.index == target.index:
                continue
            if target.window_id and other.window_id and target.window_id != other.window_id:
                continue
            ob = other.bounds
            if abs(ob.center[1] - tcy) > row_tol:
                continue
            right_peer = ob.center[0] > tcx and ob.left <= tb.right + int(sw * 0.35)
            enclosing_row = (
                ob.left - 8 <= tcx <= ob.right + 8
                and ob.width >= tb.width * 2
                and tcx <= ob.left + int(ob.width * 0.35)
            )
            if right_peer or enclosing_row:
                raw = " ".join((other.text or other.description or "").split())
                snippet = raw.split("|", 1)[0].strip()[:14] or "同意协议"
                out[target.index] = f"checkbox:{snippet}"
                break


def infer_borrowed_text_map(screen: NormalizedScreen) -> dict[int, str]:
    """Borrow nearby caption text labels for unnamed icon/button targets (ArkUI sibling/overlay cards)."""
    unlabelled = [
        el
        for el in screen.elements
        if (el.clickable or el.editable)
        and not _PUA_GLYPH_RE.sub("", (el.text or el.hint or el.description or "")).strip(" ,，|/·•")
        and el.bounds.width > 0
        and el.bounds.height > 0
    ]
    if not unlabelled:
        return {}
    out: dict[int, str] = {}
    _infer_left_consent_checkboxes(screen, unlabelled, out)

    text_nodes = [
        el
        for el in screen.elements
        if not el.editable
        and (el.text or el.description or "").strip()
        and el.bounds.width > 0
        and el.bounds.height > 0
        and (
            not el.clickable
            or (
                el.node_type == "Text"
                and len(" ".join((el.text or el.description or "").split())) <= 10
            )
        )
    ]
    if not text_nodes:
        return out

    interactive_all = [el for el in screen.elements if el.clickable or el.editable]
    screen_h = screen.screen_height or 2400
    screen_w = screen.screen_width or 1080
    screen_area = max(1, screen_w * screen_h)
    gap_tol = max(48, int(screen_h * 0.045))

    # Pass 1 (Mobilerun-style): borrow non-interactive descendant text via real `parent_index` hierarchy.
    by_idx = {el.index: el for el in screen.elements}
    if any(el.parent_index is not None for el in screen.elements):
        unlabelled_ids = {el.index for el in unlabelled}
        hier_snippets: dict[int, list[str]] = {}
        for txt_el in screen.elements:
            if txt_el.clickable or txt_el.editable or txt_el.parent_index is None:
                continue
            val = " ".join((txt_el.text or txt_el.description or "").split())[:20]
            if not val or _SYNTHETIC_ARKUI_ID_RE.match(val):
                continue
            cur_pid = txt_el.parent_index
            visited = {txt_el.index}
            while cur_pid is not None and cur_pid not in visited:
                visited.add(cur_pid)
                anc = by_idx.get(cur_pid)
                if anc is None:
                    break
                if anc.clickable or anc.editable:
                    if (
                        anc.index in unlabelled_ids
                        and not anc.editable
                        and anc.bounds.area <= int(screen_area * 0.35)
                        and (not anc.window_id or not txt_el.window_id or anc.window_id == txt_el.window_id)
                    ):
                        bucket = hier_snippets.setdefault(anc.index, [])
                        if val not in bucket and len(bucket) < 2:
                            bucket.append(val)
                    break
                cur_pid = anc.parent_index
        for oid, snippets in hier_snippets.items():
            if snippets:
                out[oid] = " ".join(snippets)[:24]

    # Pass 2: geometric proximity fallback for flat payloads or unnamed sibling cards.
    for target in unlabelled:
        if target.index in out:
            continue
        tb = target.bounds
        tcx, tcy = tb.center
        matches: list[tuple[tuple[int, int, int, int], str]] = []
        for txt_el in text_nodes:
            if txt_el.index == target.index:
                continue
            if target.window_id and txt_el.window_id and target.window_id != txt_el.window_id:
                continue
            xb = txt_el.bounds
            cx, cy = xb.center
            horiz_overlap = min(tb.right, xb.right) - max(tb.left, xb.left)
            aligned_x = (
                horiz_overlap >= max(10, min(tb.width, xb.width) * 0.35)
                or abs(cx - tcx) <= max(tb.width * 0.65, 72)
            )
            if not aligned_x:
                continue
            inside = (
                tb.left - 6 <= cx <= tb.right + 6
                and tb.top - 6 <= cy <= tb.bottom + 6
                and xb.area <= max(1, int(tb.area * 1.25))
            )
            below_or_lower = (
                cy >= tcy - int(tb.height * 0.15)
                and xb.top <= tb.bottom + gap_tol
            )
            if not inside and not below_or_lower:
                continue
            if inside and any(
                other.index != target.index
                and other.bounds.area < tb.area
                and other.bounds.left - 4 <= cx <= other.bounds.right + 4
                and other.bounds.top - 4 <= cy <= other.bounds.bottom + 4
                for other in interactive_all
            ):
                continue
            # If another unnamed clickable peer in the same row is strictly closer horizontally, defer to it.
            if any(
                peer.index != target.index
                and abs(peer.bounds.center[1] - tcy) <= max(45, tb.height)
                and abs(peer.bounds.center[0] - cx) + 8 < abs(tcx - cx)
                for peer in unlabelled
            ):
                continue
            val = " ".join((txt_el.text or txt_el.description or "").split())[:20]
            if not val:
                continue
            # Prioritize bottom-aligned caption text over top-corner promo badges.
            is_caption = 0 if (cy >= tcy - int(tb.height * 0.15) and below_or_lower) else 1
            rank_key = (is_caption, abs(cx - tcx), max(0, xb.top - tb.bottom), abs(cy - tcy))
            matches.append((rank_key, val))
        if matches:
            matches.sort(key=lambda item: item[0])
            snippets: list[str] = []
            for _, val in matches:
                if val not in snippets:
                    snippets.append(val)
                if len(snippets) >= 2:
                    break
            if snippets:
                out[target.index] = " ".join(snippets)[:24]
    return out


_CAMERA_SCAN_CUE_RE = re.compile(
    r"(?:camera|scan|photo|qr|拍立淘|拍照|扫一扫|扫码|识图|相机)",
    re.IGNORECASE,
)
_SEARCH_BAR_TEXT_CUE_RE = re.compile(
    r"(?:search|query|搜索|搜一搜|找商品|大家都在搜)",
    re.IGNORECASE,
)
_NON_SEARCH_BAR_CUE_RE = re.compile(
    r"(?::|：|消息|通知|发来|撤回|登录|注册|同意|跳过|确定|取消)"
)


def is_wide_search_input_box(screen: NormalizedScreen, el: UIElement) -> bool:
    """Return True when `el` is a top wide search input bar (excluding camera/scan icons)."""
    if not (el.clickable or el.editable):
        return False
    sw = screen.screen_width or 1080
    sh = screen.screen_height or 2400
    if sw <= 0 or sh <= 0:
        return False
    meta_blob = f"{el.text} {el.description} {el.element_id}"
    if _CAMERA_SCAN_CUE_RE.search(meta_blob):
        return False
    b = el.bounds
    if b.width <= 0 or b.height <= 0:
        return False
    if not (int(sh * 0.03) <= b.top <= int(sh * 0.16)):
        return False
    if b.width < int(sw * 0.42) or b.height > int(sh * 0.08):
        return False
    if b.width / max(1, b.height) < 3.2:
        return False
    txt = (el.text or "").strip()
    if len(txt) > 20 or _NON_SEARCH_BAR_CUE_RE.search(txt):
        return False
    if el.editable:
        return True
    full_meta = f"{el.element_id} {el.text} {el.hint} {el.description}"
    if _SEARCH_BAR_TEXT_CUE_RE.search(full_meta):
        return True
    raw_lbl = _PUA_GLYPH_RE.sub("", (el.text or el.hint or el.description)).strip(" ,，|/·•")
    is_unnamed_or_synth = (not raw_lbl) or bool(_SYNTHETIC_ARKUI_ID_RE.match(raw_lbl))
    if is_unnamed_or_synth:
        return True
    cy = b.center[1]
    row_tol = max(50, b.height)
    for other in screen.elements:
        if other.index == el.index:
            continue
        if abs(other.bounds.center[1] - cy) > row_tol:
            continue
        other_meta = f"{other.text} {other.description} {other.element_id}"
        if (
            _SEARCH_BAR_TEXT_CUE_RE.search(other_meta)
            or _CAMERA_SCAN_CUE_RE.search(other_meta)
            or "searchbox" in other_meta.lower()
        ):
            return True
    return False


def wide_search_input_indices(screen: NormalizedScreen) -> set[int]:
    """Return indices of all top wide search input boxes on `screen`."""
    return {el.index for el in screen.elements if is_wide_search_input_box(screen, el)}


def is_search_row_auxiliary_icon(
    screen: NormalizedScreen,
    el: UIElement,
    wide_search_ids: set[int],
) -> bool:
    """True for unnamed narrow icons (e.g. `searchBoxPos0`) sharing a row with a wide search bar."""
    if not wide_search_ids or el.index in wide_search_ids:
        return False
    if not (el.clickable and not el.editable):
        return False
    sw = screen.screen_width or 1080
    if el.bounds.width >= int(sw * 0.16):
        return False
    raw_lbl = _PUA_GLYPH_RE.sub("", (el.text or el.hint or el.description)).strip(" ,，|/·•")
    if raw_lbl and not _SYNTHETIC_ARKUI_ID_RE.match(raw_lbl):
        return False
    cy = el.bounds.center[1]
    row_tol = max(60, el.bounds.height)
    return any(
        other.index in wide_search_ids and abs(other.bounds.center[1] - cy) <= row_tol
        for other in screen.elements
    )


def apply_wide_search_label(
    label: str,
    el: UIElement,
    screen: NormalizedScreen,
    wide_search_ids: set[int] | None = None,
) -> str:
    """Normalize wide search input boxes to `搜索输入框` and prevent aux icons from masquerading as search."""
    ws_ids = wide_search_ids if wide_search_ids is not None else wide_search_input_indices(screen)
    if el.index in ws_ids:
        if "搜索输入框" in label:
            return label
        has_in_prefix = label.startswith("in:")
        core = label[3:] if has_in_prefix else label
        own_text = _PUA_GLYPH_RE.sub("", (el.text or el.hint or el.description)).strip(" ,，|/·•")
        is_generic = (
            core in {"(icon)", "(unnamed)"}
            or core.startswith("icon(")
            or (not own_text and bool(el.element_id) and core == el.element_id)
        )
        if is_generic:
            return "in:搜索输入框" if has_in_prefix else "搜索输入框"
        return f"in:搜索输入框({core})" if has_in_prefix else f"搜索输入框({core})"
    if is_search_row_auxiliary_icon(screen, el, ws_ids) and label.startswith("icon(search"):
        return "(icon)"
    return label


def apply_borrowed_jev_label(
    label: str,
    el: UIElement,
    borrowed_map: dict[int, str] | None,
) -> str:
    """Apply borrowed caption text to unnamed `(icon)` / `Button:(icon)` / `element_id` labels."""
    if not borrowed_map or el.index not in borrowed_map:
        return label
    btxt = borrowed_map[el.index]
    if (
        label in {"(icon)", "(unnamed)"}
        or label.endswith(":(icon)")
        or label.startswith("icon(")
        or (bool(el.element_id) and label == el.element_id)
    ):
        return _format_borrowed_tag(btxt)
    return label


def format_prompt_state(
    screen: NormalizedScreen,
    max_elements: int = 40,
    *,
    include_bounds: bool = False,
    include_id: bool = False,
    max_text_len: int = 42,
    prioritize_interactive: bool = True,
    deduplicate_pipe: bool = False,
    include_zone: bool = True,
) -> str:
    """Format screen elements into a budgeted prompt listing for LLM/hybrid reasoning."""
    if len(screen.elements) <= max_elements or not prioritize_interactive:
        selected = screen.elements[:max_elements]
    else:
        interactive = [el for el in screen.elements if el.clickable or el.editable]
        static_ctx = [
            el for el in screen.elements
            if not (el.clickable or el.editable) and (el.text or el.hint or el.description)
        ]
        static_reserve = min(len(static_ctx), max(0, max_elements // 6)) if static_ctx else 0
        interactive_cap = max(1, max_elements - static_reserve)

        def _has_digits(el: UIElement) -> bool:
            return bool(re.search(r"\d", f"{el.text} {el.description}"))

        def _is_state_control(el: UIElement) -> bool:
            return bool(el.selected or el.checked or el.editable)

        state_els = [el for el in interactive if _is_state_control(el)]
        digit_els = [el for el in interactive if not _is_state_control(el) and _has_digits(el)]
        rest_els = [
            el for el in interactive
            if not _is_state_control(el) and not _has_digits(el)
        ]
        hard_budget = min(len(state_els), max(1, interactive_cap // 2)) if state_els else 0
        rest_quota = max(1, interactive_cap // 4) if rest_els else 0
        digit_budget = (
            min(len(digit_els), max(0, interactive_cap - hard_budget - rest_quota))
            if digit_els
            else 0
        )
        selected = []
        if state_els and hard_budget > 0:
            selected.extend(_pick_head_mid_tail(state_els, hard_budget))
        if digit_els and digit_budget > 0:
            selected.extend(_pick_head_mid_tail(digit_els, digit_budget))
        seen_selected = {el.index for el in selected}
        remaining = max(0, interactive_cap - len(selected))
        if remaining > 0:
            others = [el for el in rest_els if el.index not in seen_selected]
            selected.extend(_pick_head_mid_tail(others, remaining))
            if len(selected) < interactive_cap:
                extra = [
                    el for el in interactive
                    if el.index not in {e.index for e in selected}
                ]
                selected.extend(_pick_head_mid_tail(extra, interactive_cap - len(selected)))
        selected = selected[:interactive_cap]
        chosen_ids = {el.index for el in selected}
        for el in _pick_head_mid_tail(static_ctx, max_elements - len(selected)):
            if len(selected) >= max_elements:
                break
            if el.index not in chosen_ids:
                selected.append(el)
                chosen_ids.add(el.index)
        for el in screen.elements:
            if len(selected) >= max_elements:
                break
            if el.index not in chosen_ids:
                selected.append(el)
                chosen_ids.add(el.index)
        selected.sort(key=lambda el: el.index)

    lines = [
        f"Foreground: {screen.foreground_bundle or 'unknown'}",
        f"Screen: {screen.screen_width}x{screen.screen_height} | Elements: {len(selected)}/{len(screen.elements)}",
    ]
    if screen.needs_visual_fallback:
        lines.append(
            f"VisualFallbackHint: {', '.join(screen.visual_fallback_reasons)}"
        )
    lines.append("Elements:")
    borrowed_map = infer_borrowed_text_map(screen)
    dup_labels = _duplicate_interactive_labels(screen)
    wide_search_ids = wide_search_input_indices(screen)
    for el in selected:
        zone_hint = (
            element_zone_tag(screen, el, dup_labels=dup_labels)
            if (include_zone and not include_bounds)
            else ""
        )
        rendered = el.to_compact_str(
            include_bounds=include_bounds,
            include_id=include_id,
            max_text_len=max_text_len,
            deduplicate_pipe=deduplicate_pipe,
            zone_hint=zone_hint,
        )
        if el.index in borrowed_map and '"(unnamed)"' in rendered:
            rendered = rendered.replace('"(unnamed)"', f'"{_format_borrowed_tag(borrowed_map[el.index])}"', 1)
        if el.index in wide_search_ids:
            m_lbl = re.search(r'"([^"]*)"', rendered)
            if m_lbl is not None and "搜索输入框" not in m_lbl.group(1):
                cur_lbl = m_lbl.group(1)
                new_lbl = apply_wide_search_label(cur_lbl, el, screen, wide_search_ids)
                rendered = rendered[: m_lbl.start(1)] + new_lbl + rendered[m_lbl.end(1) :]
        elif is_search_row_auxiliary_icon(screen, el, wide_search_ids):
            m_lbl = re.search(r'"([^"]*)"', rendered)
            if m_lbl is not None and "search" in m_lbl.group(1).lower():
                rendered = rendered[: m_lbl.start(1)] + "(icon)" + rendered[m_lbl.end(1) :]
        lines.append("  " + rendered)
    return "\n".join(lines)


def _extract_jev_page_landmarks(screen: NormalizedScreen) -> str:
    """Summarize top/bottom nav tabs and editable inputs for Jev whole-page grounding."""
    from .screen import compact_pipe_text

    h = screen.screen_height or 2400
    nav_labels: list[str] = []
    field_labels: list[str] = []
    for el in screen.elements:
        if len(nav_labels) >= 6 and len(field_labels) >= 3:
            break
        raw = compact_pipe_text(el.text or el.hint or el.description or "", max_len=12)
        if not raw or raw == "(icon)":
            continue
        if el.editable and len(field_labels) < 3:
            if raw not in field_labels:
                field_labels.append(raw)
            continue
        if (el.clickable or el.selected) and len(nav_labels) < 6:
            w = screen.screen_width or 1080
            is_nav = (
                is_horizontal_tab_like(screen, el)
                or el.selected
                or _is_bottom_nav_item(screen, el)
                or (
                    h > 0
                    and el.bounds.top <= int(h * 0.14)
                    and el.bounds.width < int(w * 0.45)
                )
            )
            if is_nav:
                tag = f"*{raw}" if el.selected else raw
                if tag not in nav_labels and raw not in nav_labels:
                    nav_labels.append(tag)
    bits: list[str] = []
    if nav_labels:
        bits.append("Nav: " + " / ".join(nav_labels[:6]))
    if field_labels:
        bits.append("Fields: " + " / ".join(field_labels[:3]))
    return " | ".join(bits)


def compute_jev_row_layout(
    screen: NormalizedScreen,
    elements: list[UIElement] | None = None,
) -> tuple[list[list[UIElement]], dict[int, str], dict[int, tuple[int, int]]]:
    """Group elements into visual horizontal rows and assign generic regions (`Top`/`Body`/`BottomNav`)."""
    pool = elements if elements is not None else screen.elements
    h = screen.screen_height or 2400
    row_tol = max(24, int(h * 0.02))
    rows: list[tuple[int, list[UIElement]]] = []
    for el in sorted(pool, key=lambda e: (e.bounds.center[1], e.bounds.center[0])):
        cy = el.bounds.center[1]
        placed = False
        for r_idx, (r_cy, members) in enumerate(rows):
            if abs(cy - r_cy) <= row_tol:
                members.append(el)
                rows[r_idx] = (int((r_cy * (len(members) - 1) + cy) / len(members)), members)
                placed = True
                break
        if not placed:
            rows.append((cy, [el]))

    ordered_rows: list[list[UIElement]] = []
    regions: dict[int, str] = {}
    row_pos: dict[int, tuple[int, int]] = {}
    for r_cy, members in rows:
        members.sort(key=lambda e: (e.bounds.center[0], e.index))
        ordered_rows.append(members)
        y_pct = int(round(r_cy * 100.0 / max(1, h)))
        interactive_n = sum(1 for m in members if m.clickable or m.editable)
        if y_pct >= 86 and interactive_n >= 3:
            region = "BottomNav"
        elif y_pct <= 15:
            region = "Top"
        else:
            region = "Body"
        rlen = len(members)
        for pos, m in enumerate(members):
            regions[m.index] = region
            row_pos[m.index] = (pos, rlen)
    return ordered_rows, regions, row_pos


def compute_jev_row_anchors(
    ordered_rows: list[list[UIElement]],
    *,
    max_len: int = 12,
) -> dict[int, str]:
    """Map unnamed controls to their nearest labelled sibling text in the same visual row."""
    from .screen import compact_pipe_text

    anchors: dict[int, str] = {}
    for row in ordered_rows:
        if len(row) < 2:
            continue
        labelled_peers: list[tuple[int, str]] = []
        for m in row:
            raw = (m.text or m.hint or m.description or "").strip()
            if not raw or _SYNTHETIC_ARKUI_ID_RE.match(raw):
                continue
            clean = compact_pipe_text(
                _PUA_GLYPH_RE.sub("", raw).strip(" ,，|/·•"), max_len=max_len
            )
            if clean and clean not in {"(icon)", "(unnamed)"}:
                labelled_peers.append((m.bounds.center[0], clean))
        if not labelled_peers:
            continue
        for m in row:
            raw_m = _PUA_GLYPH_RE.sub("", (m.text or m.hint or m.description or "")).strip(
                " ,，|/·•"
            )
            if raw_m and not _SYNTHETIC_ARKUI_ID_RE.match(raw_m):
                continue
            mcx = m.bounds.center[0]
            _, nearest = min(labelled_peers, key=lambda pair: abs(pair[0] - mcx))
            anchors[m.index] = nearest
    return anchors


def compute_jev_row_unnamed_slots(
    ordered_rows: list[list[UIElement]],
) -> dict[int, tuple[int, int]]:
    """Assign 1-based left-to-right `(pos, count)` when >=2 unnamed controls share one row."""
    slots: dict[int, tuple[int, int]] = {}
    for row in ordered_rows:
        unnamed = []
        for m in row:
            if not (m.clickable or m.editable):
                continue
            raw_m = _PUA_GLYPH_RE.sub("", (m.text or m.hint or m.description or "")).strip(
                " ,，|/·•"
            )
            if raw_m and not _SYNTHETIC_ARKUI_ID_RE.match(raw_m):
                continue
            unnamed.append(m)
        if len(unnamed) >= 2:
            unnamed.sort(key=lambda m: (m.bounds.center[0], m.index))
            total = len(unnamed)
            for pos, m in enumerate(unnamed, start=1):
                slots[m.index] = (pos, total)
    return slots


def jev_region_slot_tag(
    screen: NormalizedScreen,
    el: UIElement,
    *,
    label: str = "",
    regions: dict[int, str] | None = None,
    row_pos: dict[int, tuple[int, int]] | None = None,
    dup_labels: set[str] | None = None,
    row_anchors: dict[int, str] | None = None,
    row_unnamed_slots: dict[int, tuple[int, int]] | None = None,
) -> str:
    """Return a concise semantic region/role tag aligned with structured `format_jev_state`.

    Emits tags only where they add disambiguation: top-left icons, `Top`/`BottomNav`
    regions, multi-element horizontal rows (`left`/`right`), unnamed icons (with
    same-row anchor text and `pos/total` when >=2 unnamed icons share a row), and
    duplicate labels stacked across rows. Unique single-column labelled `Body` rows
    stay clean without noisy `[Body wide]`.
    """
    w = screen.screen_width or 1080
    h = screen.screen_height or 2400
    if regions is None or row_pos is None:
        ordered_rows, regions, row_pos = compute_jev_row_layout(screen)
        if row_anchors is None:
            row_anchors = compute_jev_row_anchors(ordered_rows)
        if row_unnamed_slots is None:
            row_unnamed_slots = compute_jev_row_unnamed_slots(ordered_rows)
    region = regions.get(el.index, "Body")
    _, rlen = row_pos.get(el.index, (0, 1))
    cx, cy = el.bounds.center
    x_pct = int(round(cx * 100.0 / max(1, w)))
    y_pct = int(round(cy * 100.0 / max(1, h)))
    is_unnamed = label in {"(icon)", "(unnamed)"} or label.endswith(":(icon)")
    row_anchor = (row_anchors or {}).get(el.index, "") if is_unnamed else ""
    uslot = (row_unnamed_slots or {}).get(el.index) if is_unnamed else None
    uslot_txt = f" {uslot[0]}/{uslot[1]}" if uslot is not None else ""
    if is_unnamed and x_pct < 18 and y_pct < 14 and el.clickable and not el.editable:
        head = f"Top left icon{uslot_txt}"
        return f"[{head}, row:{row_anchor}]" if row_anchor else f"[{head}]"
    raw_lbl = _PUA_GLYPH_RE.sub("", (el.text or el.hint or el.description)).strip(" ,，|/·•")
    is_dup = bool(dup_labels and raw_lbl and raw_lbl.lower() in dup_labels)
    if region == "Body" and rlen < 2 and not is_unnamed and not is_dup:
        return ""
    bits = [region]
    has_side = False
    if region != "BottomNav" and (rlen >= 2 or is_unnamed):
        if x_pct <= 35:
            bits.append("left")
            has_side = True
        elif x_pct >= 65:
            bits.append("right")
            has_side = True
    if region == "Body" and is_dup and not is_unnamed and not has_side:
        if y_pct <= 40:
            bits.append("upper")
        elif y_pct >= 65:
            bits.append("lower")
        else:
            bits.append("mid")
    if is_unnamed:
        bits.append("icon")
    tag_body = " ".join(bits) + uslot_txt
    if row_anchor:
        return f"[{tag_body}, row:{row_anchor}]"
    return f"[{tag_body}]"


def _jev_inline_role_suffix(
    screen: NormalizedScreen,
    el: UIElement,
    lbl: str,
    *,
    allow_wide: bool = True,
) -> str:
    w = screen.screen_width or 1080
    h = screen.screen_height or 2400
    cx, cy = el.bounds.center
    x_pct = int(round(cx * 100.0 / max(1, w)))
    y_pct = int(round(cy * 100.0 / max(1, h)))
    is_unnamed = lbl in {"(icon)", "(unnamed)"} or lbl.endswith(":(icon)")
    tags: list[str] = []
    if is_unnamed and x_pct < 18 and y_pct < 14 and el.clickable and not el.editable:
        tags.append("top-left icon")
    elif (
        allow_wide
        and el.clickable
        and not el.editable
        and el.bounds.width >= int(w * 0.55)
        and el.bounds.height <= int(h * 0.12)
    ):
        tags.append("wide")
    return f" ({', '.join(tags)})" if tags else ""


def format_jev_state(
    screen: NormalizedScreen,
    *,
    max_elements: int = 11,
    max_text_len: int = 16,
    priority_indices: set[int] | list[int] | None = None,
    exclude_indices: set[int] | list[int] | None = None,
) -> str:
    """Structured region+row screen summary for Jev `/v1/systemone` (Top / Body / BottomNav)."""
    from .screen import compact_pipe_text

    header = f"App: {screen.foreground_bundle or 'unknown'}"
    if screen.ime_window_visible:
        header += " [IME]"
    elif screen.overlay_window_visible:
        header += " [Overlay]"
    if screen.needs_visual_fallback:
        header += " [VisualFallbackHint]"

    rich_context = max_elements >= 20
    if rich_context:
        landmark_line = _extract_jev_page_landmarks(screen)
        if landmark_line:
            header += f" | {landmark_line}"

    prio = set(priority_indices or ())
    excl = set(exclude_indices or ())
    if excl and screen.screen_height > 0:
        top_cut = int(screen.screen_height * 0.16)
        status_bits: list[str] = []
        for el in screen.elements:
            if el.index in excl and el.bounds.top <= top_cut:
                txt = compact_pipe_text(el.text or el.hint or el.description or "", max_len=16)
                if txt and txt not in status_bits and txt != "(icon)":
                    status_bits.append(txt)
                    if len(status_bits) >= 2:
                        break
        if status_bits:
            header += f" | Status: {' / '.join(status_bits)}"
    chosen: list[UIElement] = []
    chosen_ids: set[int] = set()

    def _add(el: UIElement) -> None:
        if el.index not in chosen_ids and len(chosen) < max_elements:
            chosen_ids.add(el.index)
            chosen.append(el)

    static_els = [
        el
        for el in screen.elements
        if not (el.clickable or el.editable) and (el.text or el.hint or el.description)
    ]
    if rich_context:
        static_budget = min(16, max(8, max_elements // 2))
        for el in _pick_head_mid_tail(static_els, static_budget):
            _add(el)
    else:
        static_budget = min(4, max(1, max_elements // 3))
        for el in static_els[:static_budget]:
            _add(el)

    for el in screen.elements:
        if el.editable:
            _add(el)
    for el in screen.elements:
        if el.index in prio and el.index not in excl:
            _add(el)

    borrowed_map = infer_borrowed_text_map(screen)
    for el in screen.elements:
        if len(chosen) >= max_elements:
            break
        if el.index in excl:
            continue
        if (el.clickable or el.editable) and (
            el.text or el.hint or el.description or el.element_id or el.index in borrowed_map
        ):
            _add(el)
    for el in screen.elements:
        if len(chosen) >= max_elements:
            break
        if el.index in excl:
            continue
        if el.text or el.hint or el.description or el.element_id or el.index in borrowed_map:
            _add(el)

    w_scr = screen.screen_width or 1080
    h_scr = screen.screen_height or 2400
    wide_count = sum(
        1
        for el in chosen
        if el.clickable
        and not el.editable
        and el.bounds.width >= int(w_scr * 0.55)
        and el.bounds.height <= int(h_scr * 0.12)
    )
    allow_wide = wide_count <= 3
    ordered_rows, regions, _ = compute_jev_row_layout(screen, chosen)
    wide_search_ids = wide_search_input_indices(screen)
    section_rows: dict[str, list[tuple[list[UIElement], str]]] = {
        "Top": [],
        "Body": [],
        "BottomNav": [],
    }
    for row in ordered_rows:
        region = regions.get(row[0].index, "Body")
        tokens: list[str] = []
        for el in row:
            lbl = apply_borrowed_jev_label(
                el.to_jev_label(max_text_len=max_text_len), el, borrowed_map
            )
            lbl = apply_wide_search_label(lbl, el, screen, wide_search_ids)
            tag = "|in" if el.editable else ""
            parent_ref = (
                f" in:#{el.parent_index}"
                if el.parent_index is not None and el.parent_index in chosen_ids
                else ""
            )
            role_suffix = _jev_inline_role_suffix(screen, el, lbl, allow_wide=allow_wide)
            tokens.append(f"[{el.index}{tag}]{parent_ref} {lbl}{role_suffix}")
        section_rows.setdefault(region, []).append((row, " | ".join(tokens)))

    non_empty = [sec for sec in ("Top", "Body", "BottomNav") if section_rows.get(sec)]
    show_headers = len(non_empty) >= 2 or len(chosen) >= 8
    lines = [header]
    indent = "  " if show_headers else ""
    for sec in non_empty:
        if show_headers:
            lines.append(f"[{sec}]")
        sec_items = section_rows[sec]
        gaps: list[int] = []
        if rich_context and len(sec_items) >= 3:
            for idx_r in range(1, len(sec_items)):
                prev_bot = max(m.bounds.bottom for m in sec_items[idx_r - 1][0])
                cur_top = min(m.bounds.top for m in sec_items[idx_r][0])
                gaps.append(cur_top - prev_bot)
        pos_gaps = sorted(g for g in gaps if g > 0)
        median_gap = pos_gaps[len(pos_gaps) // 2] if pos_gaps else 0
        gap_threshold = max(24, int(h_scr * 0.035), int(median_gap * 1.8))
        for idx_r, (_, rline) in enumerate(sec_items):
            if gaps and idx_r > 0 and gaps[idx_r - 1] >= gap_threshold:
                lines.append(f"{indent}---")
            lines.append(f"{indent}{rline}")
    return "\n".join(lines)


def _is_synthetic_element_id(el_id: str) -> bool:
    """Return True for auto-generated ArkUI/numeric IDs rather than stable developer IDs."""
    clean = (el_id or "").strip()
    if not clean or clean.isdigit():
        return True
    return bool(_SYNTHETIC_ARKUI_ID_RE.match(clean))


def _extract_signature_token(el: UIElement) -> str | None:
    from .screen import compact_pipe_text

    el_id = (el.element_id or "").strip()
    raw = "" if _is_synthetic_element_id(el_id) else el_id
    if not raw:
        raw = (el.text or el.description or "").strip()
    if not raw:
        return None
    cleaned = _SIG_NUM_NORMALIZE_RE.sub("#", compact_pipe_text(raw, max_len=14))
    return cleaned if re.sub(r"[#\W_]+", "", cleaned) else None


def compute_page_signature(screen: NormalizedScreen) -> str:
    """Build a stable compact signature from top/bottom structural elements."""
    if not screen.elements:
        return "empty"
    h = screen.screen_height or 2720
    top_cut = int(h * 0.18)
    bot_cut = int(h * 0.84)
    tokens: list[str] = []
    for el in screen.elements:
        if el.bounds.top <= top_cut or el.bounds.bottom >= bot_cut:
            cleaned = _extract_signature_token(el)
            if cleaned and cleaned not in tokens:
                tokens.append(cleaned)
                if len(tokens) >= 4:
                    break
    if not tokens:
        for el in screen.elements[:8]:
            cleaned = _extract_signature_token(el)
            if cleaned and cleaned not in tokens:
                tokens.append(cleaned)
                if len(tokens) >= 4:
                    break
    return "|".join(tokens) if tokens else "generic"
