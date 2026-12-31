"""Jev candidate ranking helpers, ordinals, environment caps, and concise label builders."""

from __future__ import annotations

import os
import re

from ..core.intent import extract_target_literals, literal_matches_text
from ..core.models import NormalizedScreen, UIElement

_NAV_CONCEPT_GROUPS: tuple[tuple[str, ...], ...] = (
    ("个人中心", "个人", "账号", "账户", "我的", "我", "profile", "account", "mine", "me"),
    ("搜索", "查找", "搜", "search", "query", "find"),
    ("设置", "系统", "关于本机", "关于手机", "关于", "settings", "about"),
    ("新建", "添加", "创建", "记事", "笔记", "create", "add", "new"),
    ("确认", "确定", "提交", "保存", "完成", "ok", "confirm", "submit", "save", "done"),
    ("返回", "上一页", "关闭", "back", "close"),
    ("消息", "通知", "私信", "message", "notification"),
)

_ORDINAL_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"第\s*[一1]\s*[条个项位篇]|(?:首个|首条|首项)|\b(?:first|1st)\b", re.IGNORECASE), 1),
    (re.compile(r"第\s*[二2]\s*[条个项位篇]|\b(?:second|2nd)\b", re.IGNORECASE), 2),
    (re.compile(r"第\s*[三3]\s*[条个项位篇]|\b(?:third|3rd)\b", re.IGNORECASE), 3),
)

JEV_MAX_CANDIDATES: int = 50
JEV_MAX_CANDIDATES_CEILING: int = 256
JEV_MAX_ELEMENTS_CEILING: int = 256


def _expand_nav_concepts(goal: str, terms: set[str], *, include_search: bool = True) -> set[str]:
    expanded = set(terms)
    low = goal.lower()
    for group in _NAV_CONCEPT_GROUPS:
        if not include_search and "搜索" in group:
            continue
        if any(tok in low or tok in expanded for tok in group):
            expanded.update(group)
    return expanded


def _pattern_key(el: UIElement) -> str:
    raw = (el.text or el.hint or el.description or "").strip().lower()
    if not raw:
        return "(unnamed)"
    return re.sub(r"\d+", "#", raw[:18])


def is_top_search_candidate(el: UIElement, screen: NormalizedScreen) -> bool:
    if el.editable:
        return True
    if el.bundle_name and screen.foreground_bundle and el.bundle_name != screen.foreground_bundle:
        return False
    if (
        el.bounds.width > 0
        and screen.screen_width > 0
        and el.bounds.width < int(screen.screen_width * 0.16)
    ):
        el_cy = el.bounds.center[1]
        row_tol = max(60, el.bounds.height)
        has_wide_bar_in_row = any(
            other.index != el.index
            and (other.clickable or other.editable)
            and other.bounds.width >= int(screen.screen_width * 0.30)
            and abs(other.bounds.center[1] - el_cy) <= row_tol
            for other in screen.elements
        )
        if has_wide_bar_in_row:
            return False

    low_meta = f"{el.element_id} {el.description} {el.hint}".lower()
    if any(k in low_meta for k in ("search", "query", "搜索")):
        return True
    txt = (el.text or "").strip()
    if len(txt) > 20 or any(tok in txt for tok in (":", "：", "消息", "通知", "发来", "撤回", "\n")):
        return False
    return (
        el.clickable
        and el.bounds.top >= int(screen.screen_height * 0.04)
        and el.bounds.top <= int(screen.screen_height * 0.12)
        and el.bounds.width >= int(screen.screen_width * 0.45)
        and el.bounds.height <= int(screen.screen_height * 0.08)
    )


def extract_goal_ordinal(goal: str) -> int | None:
    """Return the 1-based list ordinal requested by the goal ("打开第2个搜索结果" -> 2)."""
    if not goal:
        return None
    best: int | None = None
    best_pos = len(goal) + 1
    for pattern, ordinal in _ORDINAL_PATTERNS:
        m = pattern.search(goal)
        if m is not None and m.start() < best_pos:
            best, best_pos = ordinal, m.start()
    return best


def compute_body_ordinals(
    screen: NormalizedScreen,
    *,
    max_ordinal: int = 3,
    min_items: int = 3,
) -> dict[int, int]:
    """Assign 1-based reading-order ordinals to the dominant body-zone list group."""
    if screen.screen_height <= 0:
        return {}
    top_cut = int(screen.screen_height * 0.18)
    bottom_cut = int(screen.screen_height * 0.84)
    min_card_h = int(screen.screen_height * 0.05) if min_items < 3 else 0

    groups: dict[str, list[UIElement]] = {}
    for el in screen.elements:
        if not el.clickable or el.editable:
            continue
        if el.bounds.width <= 0 or el.bounds.height <= 0 or el.bounds.height < min_card_h:
            continue
        if not (top_cut < el.bounds.center[1] < bottom_cut):
            continue
        groups.setdefault(el.node_type, []).append(el)
    if not groups:
        return {}

    _, members = max(groups.items(), key=lambda kv: (len(kv[1]), -kv[1][0].index))
    if len(members) < min_items:
        return {}

    widths = sorted(el.bounds.width for el in members)
    median_w = widths[len(widths) // 2]
    if median_w > 0:
        members = [el for el in members if 0.5 * median_w <= el.bounds.width <= 1.5 * median_w]
    if len(members) < min_items:
        return {}

    members.sort(key=lambda el: (el.bounds.top, el.bounds.left))
    return {el.index: i + 1 for i, el in enumerate(members[:max_ordinal])}


def compute_goal_ordinals(screen: NormalizedScreen, goal: str) -> dict[int, int]:
    """Compute ordinals for criteria builders, falling back to a single wide body card for ordinal=1."""
    goal_ordinal = extract_goal_ordinal(goal)
    ordinals = compute_body_ordinals(screen, min_items=2 if goal_ordinal is not None else 3)
    if ordinals or goal_ordinal != 1 or screen.screen_height <= 0 or screen.screen_width <= 0:
        return ordinals
    top_cut = int(screen.screen_height * 0.18)
    bottom_cut = int(screen.screen_height * 0.84)
    min_card_h = int(screen.screen_height * 0.05)
    min_card_w = int(screen.screen_width * 0.45)
    wide_cards = [
        el
        for el in screen.elements
        if el.clickable
        and not el.editable
        and not screen.is_horizontal_tab_like(el)
        and el.bounds.width >= min_card_w
        and el.bounds.height >= min_card_h
        and top_cut < el.bounds.center[1] < bottom_cut
    ]
    if not wide_cards:
        return {}
    wide_cards.sort(key=lambda el: (el.bounds.top, el.bounds.left))
    return {wide_cards[0].index: 1}


def resolve_jev_max_candidates(
    override: int | None = None,
    *,
    default: int = JEV_MAX_CANDIDATES,
) -> int:
    """Return Jev single-batch candidate cap (default 50, env `HMJEV_JEV_MAX_CANDIDATES`, max 256)."""
    if override is not None:
        return max(1, min(int(override), JEV_MAX_CANDIDATES_CEILING))
    raw = (os.getenv("HMJEV_JEV_MAX_CANDIDATES") or "").strip()
    if raw:
        try:
            return max(1, min(int(raw), JEV_MAX_CANDIDATES_CEILING))
        except ValueError:
            pass
    return max(1, min(int(default), JEV_MAX_CANDIDATES_CEILING))


def resolve_jev_max_elements(
    override: int | None = None,
    *,
    default: int = 12,
) -> int:
    """Return Jev `to_jev_state` screen element cap (env `HMJEV_JEV_MAX_ELEMENTS`, max 256)."""
    if override is not None:
        return max(1, min(int(override), JEV_MAX_ELEMENTS_CEILING))
    raw = (os.getenv("HMJEV_JEV_MAX_ELEMENTS") or "").strip()
    if raw:
        try:
            return max(1, min(int(raw), JEV_MAX_ELEMENTS_CEILING))
        except ValueError:
            pass
    return max(1, min(int(default), JEV_MAX_ELEMENTS_CEILING))


def _is_visited_element(el: UIElement, visited_set: set[str]) -> bool:
    return (
        el.to_brief_label(max_text_len=24) in visited_set
        or el.to_brief_label(max_text_len=28) in visited_set
        or el.to_jev_label(max_text_len=14) in visited_set
        or el.to_jev_label(max_text_len=16) in visited_set
        or el.to_jev_label(max_text_len=22) in visited_set
        or el.to_jev_label(max_text_len=24) in visited_set
    )


from ..core.screen_format import (
    _duplicate_interactive_labels,
    apply_borrowed_jev_label,
    apply_wide_search_label,
    compute_jev_row_anchors,
    compute_jev_row_layout,
    compute_jev_row_unnamed_slots,
    infer_borrowed_text_map,
    jev_region_slot_tag,
    wide_search_input_indices,
)


def _format_jev_candidate_label(
    el: UIElement,
    screen: NormalizedScreen,
    *,
    ordinals: dict[int, int],
    visited_set: set[str],
    max_text_len: int = 36,
    compact: bool = True,
    borrowed_map: dict[int, str] | None = None,
    regions: dict[int, str] | None = None,
    row_pos: dict[int, tuple[int, int]] | None = None,
    dup_labels: set[str] | None = None,
    row_anchors: dict[int, str] | None = None,
    row_unnamed_slots: dict[int, tuple[int, int]] | None = None,
    wide_search_ids: set[int] | None = None,
) -> str:
    label = (
        el.to_jev_label(max_text_len=max_text_len)
        if compact
        else el.to_brief_label(max_text_len=max_text_len)
    )
    label = apply_borrowed_jev_label(label, el, borrowed_map)
    label = apply_wide_search_label(label, el, screen, wide_search_ids)
    if el.index in ordinals:
        label = f"{label} [#{ordinals[el.index]}]"
    if _is_visited_element(el, visited_set) or el.to_jev_label(max_text_len=max_text_len) in visited_set:
        label = f"{label} [visited]"
    if compact and screen.screen_height > 0:
        rtag = jev_region_slot_tag(
            screen,
            el,
            label=label,
            regions=regions,
            row_pos=row_pos,
            dup_labels=dup_labels,
            row_anchors=row_anchors,
            row_unnamed_slots=row_unnamed_slots,
        )
        if rtag and rtag not in label:
            label = f"{label} {rtag}"
    return label


_PUA_GLYPH_RE = re.compile(r"[\ue000-\uf8ff\U000f0000-\U000ffffd\U00100000-\U0010fffd]+")


def _is_center_blocked_by_inner_clickable(screen: NormalizedScreen, target: UIElement) -> bool:
    """True when `target`'s tap center lands inside a strictly smaller named clickable control."""
    if target.editable:
        return False
    cx, cy = target.bounds.center
    target_area = max(1, target.bounds.area)
    for other in screen.elements:
        if other.index == target.index or not other.enabled or not (other.clickable or other.editable):
            continue
        if other.window_id and target.window_id and other.window_id != target.window_id:
            continue
        if other.bounds.area >= int(target_area * 0.75):
            continue
        clean_lbl = _PUA_GLYPH_RE.sub("", f"{other.text or ''} {other.description or ''}").strip()
        if not (clean_lbl or other.editable):
            continue
        if other.bounds.left <= cx <= other.bounds.right and other.bounds.top <= cy <= other.bounds.bottom:
            return True
    return False


def _is_redundant_row_radio(screen: NormalizedScreen, el: UIElement) -> bool:
    """True when an unnamed Radio/Checkbox duplicates a labeled same-row clickable with the same checked state."""
    if el.editable or el.node_type.split(".")[-1] not in {"Radio", "Checkbox"}:
        return False
    el_lbl = _PUA_GLYPH_RE.sub("", f"{el.text or ''} {el.hint or ''} {el.description or ''}").strip()
    if el_lbl:
        return False
    cx, cy = el.bounds.center
    wide_row_min = int(screen.screen_width * 0.35) if screen.screen_width > 0 else 0
    for other in screen.elements:
        if other.index == el.index or not other.enabled or not other.clickable or other.editable:
            continue
        if other.checked != el.checked:
            continue
        other_lbl = _PUA_GLYPH_RE.sub("", f"{other.text or ''} {other.hint or ''} {other.description or ''}").strip()
        if not other_lbl:
            continue
        row_tol = max(36, int(max(other.bounds.height, el.bounds.height) * 0.6))
        if abs(other.bounds.center[1] - cy) > row_tol:
            continue
        encloses_center = (
            other.bounds.left <= cx <= other.bounds.right
            and other.bounds.top <= cy <= other.bounds.bottom
        )
        is_wide_row = wide_row_min > 0 and other.bounds.width >= wide_row_min
        if encloses_center or is_wide_row:
            return True
    return False


def build_jev_candidates(
    screen: NormalizedScreen,
    *,
    goal: str = "",
    max_items: int | None = None,
    excluded_indices: set[int] | None = None,
    visited_targets: list[str] | None = None,
    compact: bool = True,
    max_text_len: int = 36,
) -> dict[str, str]:
    """Non-heuristic Jev candidate builder (full clean leaves up to `max_items`, default 50)."""
    cap = resolve_jev_max_candidates(max_items)
    excl = excluded_indices or set()
    interactive = [
        el for el in screen.elements
        if (el.clickable or el.editable) and el.index not in excl
    ]
    if not interactive:
        return {}
    if len(interactive) > 1:
        deduped = [el for el in interactive if not _is_redundant_row_radio(screen, el)]
        if deduped:
            interactive = deduped
    wants_long_press = bool(goal and re.search(r"(?:长按|long[\s_-]*press)", goal, re.IGNORECASE))
    if not wants_long_press and len(interactive) > 1:
        unblocked = [el for el in interactive if not _is_center_blocked_by_inner_clickable(screen, el)]
        if unblocked:
            interactive = unblocked

    goal_ordinal = extract_goal_ordinal(goal)
    ordinals = compute_goal_ordinals(screen, goal) if goal_ordinal is not None else {}
    visited_set = set(visited_targets or ())

    if len(interactive) <= cap:
        selected = interactive
    else:
        literal_tokens = [tok.lower() for tok in extract_target_literals(goal)] if goal else []
        picked: list[UIElement] = []
        picked_ids: set[int] = set()
        if literal_tokens:
            for el in interactive:
                meta = f"{el.text} {el.hint} {el.description} {el.element_id}"
                if any(literal_matches_text(tok, meta) for tok in literal_tokens):
                    picked.append(el)
                    picked_ids.add(el.index)
                    if len(picked) >= cap:
                        break
        for el in interactive:
            if len(picked) >= cap:
                break
            if el.index not in picked_ids:
                picked.append(el)
                picked_ids.add(el.index)
        selected = sorted(picked, key=lambda el: el.index)

    borrowed_map = infer_borrowed_text_map(screen) if compact else None
    ordered_rows, regions, row_pos = compute_jev_row_layout(screen) if compact else ([], {}, {})
    row_anchors = compute_jev_row_anchors(ordered_rows) if compact else None
    row_unnamed_slots = compute_jev_row_unnamed_slots(ordered_rows) if compact else None
    dup_labels = _duplicate_interactive_labels(screen) if compact else None
    wide_search_ids = wide_search_input_indices(screen)
    return {
        str(el.index): _format_jev_candidate_label(
            el,
            screen,
            ordinals=ordinals,
            visited_set=visited_set,
            max_text_len=max_text_len,
            compact=compact,
            borrowed_map=borrowed_map,
            regions=regions,
            row_pos=row_pos,
            dup_labels=dup_labels,
            row_anchors=row_anchors,
            row_unnamed_slots=row_unnamed_slots,
            wide_search_ids=wide_search_ids,
        )
        for el in selected
    }


def select_focused_max_items(
    screen: NormalizedScreen,
    goal: str,
    *,
    base_max: int = 32,
    excluded_indices: set[int] | None = None,
    need_input: bool = False,
    boost_search_ui: bool = False,
    warning: bool = False,
) -> int:
    """Narrow candidate count on high-signal screens while allowing up to 32 candidates on lists."""
    if warning:
        return max(base_max, 32)
    excl = excluded_indices or set()
    interactive = [
        el for el in screen.elements
        if (el.clickable or el.editable) and el.index not in excl
    ]
    if len(interactive) <= 8:
        return min(base_max, len(interactive) or base_max)
    if need_input and sum(1 for el in interactive if el.editable) <= 2:
        return min(base_max, 8)
    from ..core.intent import extract_goal_terms, goal_relevance_score

    raw_terms = extract_goal_terms(goal) if goal else set()
    if raw_terms:
        strong_hits = sum(
            1
            for el in interactive
            if goal_relevance_score(f"{el.text} {el.hint} {el.description} {el.element_id}", raw_terms) >= 2
            or (boost_search_ui and is_top_search_candidate(el, screen))
        )
        if 1 <= strong_hits <= 3:
            return min(base_max, 12)
    return base_max
