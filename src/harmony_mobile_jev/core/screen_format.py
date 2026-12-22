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
        if el.clickable and not el.editable and el.bounds.bottom >= int(screen.screen_height * 0.86):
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
    if el.clickable and not el.editable and el.bounds.bottom >= int(screen.screen_height * 0.86):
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


def infer_borrowed_text_map(screen: NormalizedScreen) -> dict[int, str]:
    """Borrow nearby caption text labels for unnamed icon/button targets (ArkUI sibling/overlay cards)."""
    unlabelled = [
        el
        for el in screen.elements
        if (el.clickable or el.editable)
        and not (el.text or el.hint or el.description or "").strip()
        and el.bounds.width > 0
        and el.bounds.height > 0
    ]
    if not unlabelled:
        return {}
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
        return {}

    interactive_all = [el for el in screen.elements if el.clickable or el.editable]
    screen_h = screen.screen_height or 2400
    gap_tol = max(48, int(screen_h * 0.045))
    out: dict[int, str] = {}
    for target in unlabelled:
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
        return f"icon({btxt})"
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
            rendered = rendered.replace('"(unnamed)"', f'"icon({borrowed_map[el.index]})"', 1)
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
            is_nav = (
                is_horizontal_tab_like(screen, el)
                or el.selected
                or (h > 0 and el.bounds.bottom >= int(h * 0.86))
                or (h > 0 and el.bounds.top <= int(h * 0.14))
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


def format_jev_state(
    screen: NormalizedScreen,
    *,
    max_elements: int = 11,
    max_text_len: int = 16,
    priority_indices: set[int] | list[int] | None = None,
    exclude_indices: set[int] | list[int] | None = None,
) -> str:
    """Ultra-compact single-pass screen summary for Jev `/v1/systemone`."""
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

    chosen.sort(key=lambda el: el.index)
    dup_labels = _duplicate_interactive_labels(screen)
    lines = [header]
    for el in chosen:
        lbl = apply_borrowed_jev_label(
            el.to_jev_label(max_text_len=max_text_len), el, borrowed_map
        )
        tag = "|in" if el.editable else ""
        zone_tag = element_zone_tag(screen, el, dup_labels=dup_labels)
        zone_suffix = f" {zone_tag}" if zone_tag else ""
        lines.append(f"[{el.index}{tag}] {lbl}{zone_suffix}")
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
