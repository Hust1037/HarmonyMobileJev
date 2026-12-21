"""Jev Choice criteria builders, single-pass diverse pruning, and 32K budget compaction."""

from __future__ import annotations

import os
import re
from typing import Any

from ..core.intent import (
    BILINGUAL_SYNONYMS,
    SYSTEM_APP_HINTS,
    extract_goal_terms,
    extract_target_app_names,
    extract_target_literals,
    goal_relevance_score,
    literal_matches_text,
)
from ..core.models import NormalizedScreen, UIElement

# Universal UI navigation concept expansion for single-pass dense screens
_NAV_CONCEPT_GROUPS: tuple[tuple[str, ...], ...] = (
    ("个人中心", "个人", "账号", "账户", "我的", "我", "profile", "account", "mine", "me"),
    ("搜索", "查找", "搜", "search", "query", "find"),
    ("设置", "系统", "关于本机", "关于手机", "关于", "settings", "about"),
    ("新建", "添加", "创建", "记事", "笔记", "create", "add", "new"),
    ("确认", "确定", "提交", "保存", "完成", "ok", "confirm", "submit", "save", "done"),
    ("返回", "上一页", "关闭", "back", "close"),
    ("消息", "通知", "私信", "message", "notification"),
)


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
    raw = (el.text or el.description or "").strip().lower()
    if not raw:
        return "(unnamed)"
    # Normalize numbers so repeated feed items like "板块_00..39" share one pattern bucket
    return re.sub(r"\d+", "#", raw[:18])


def is_top_search_candidate(el: UIElement, screen: NormalizedScreen) -> bool:
    if el.editable:
        return True
    if el.bundle_name and screen.foreground_bundle and el.bundle_name != screen.foreground_bundle:
        return False
    # Universal UI geometry prior: a narrow non-editable icon sitting in the same horizontal
    # row as a wide search bar (>= 30% screen width) is an auxiliary action icon (scan/camera/voice),
    # NOT the primary search input trigger — even if its element_id contains "search".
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

    low_meta = f"{el.element_id} {el.description}".lower()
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


_ORDINAL_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    (
        re.compile(
            r"第\s*[一1]\s*[条个项位篇]|(?:首个|首条|首项)|\b(?:first|1st)\b",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        re.compile(
            r"第\s*[二2]\s*[条个项位篇]|\b(?:second|2nd)\b",
            re.IGNORECASE,
        ),
        2,
    ),
    (
        re.compile(
            r"第\s*[三3]\s*[条个项位篇]|\b(?:third|3rd)\b",
            re.IGNORECASE,
        ),
        3,
    ),
)


def extract_goal_ordinal(goal: str) -> int | None:
    """Return the 1-based list ordinal requested by the goal ("打开第2个搜索结果" -> 2).

    Only list-item units are recognised; "第一句话" (a sentence inside content) is not an
    ordinal over screen elements and returns None.
    """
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
    """Assign 1-based reading-order ordinals to the dominant body-zone list group.

    The dominant group is the largest set of same-type clickable elements stacked in the
    body zone (header and bottom navigation excluded). Only the first `max_ordinal`
    members are tagged, so "第1个/第2个/第3个" can be resolved structurally without any
    app-specific knowledge.
    """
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

    # Keep only similarly sized items so a list is not diluted by unrelated controls
    widths = sorted(el.bounds.width for el in members)
    median_w = widths[len(widths) // 2]
    if median_w > 0:
        members = [el for el in members if 0.5 * median_w <= el.bounds.width <= 1.5 * median_w]
    if len(members) < min_items:
        return {}

    members.sort(key=lambda el: (el.bounds.top, el.bounds.left))
    return {el.index: i + 1 for i, el in enumerate(members[:max_ordinal])}


JEV_MAX_CANDIDATES: int = 50
JEV_MAX_CANDIDATES_CEILING: int = 256
JEV_MAX_ELEMENTS_CEILING: int = 256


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


def _format_jev_candidate_label(
    el: UIElement,
    screen: NormalizedScreen,
    *,
    ordinals: dict[int, int],
    visited_set: set[str],
    max_text_len: int = 36,
    compact: bool = True,
) -> str:
    label = (
        el.to_jev_label(max_text_len=max_text_len)
        if compact
        else el.to_brief_label(max_text_len=max_text_len)
    )
    if el.index in ordinals:
        label = f"{label} [#{ordinals[el.index]}]"
    is_vis = (
        el.to_brief_label(max_text_len=24) in visited_set
        or el.to_jev_label(max_text_len=16) in visited_set
        or el.to_jev_label(max_text_len=22) in visited_set
        or el.to_jev_label(max_text_len=max_text_len) in visited_set
    )
    if is_vis:
        label = f"{label} [visited]"
    if compact and screen.screen_height > 0:
        ztag = screen.element_zone_tag(el, compact_for_jev=True)
        if ztag and ztag not in label:
            label = f"{label} {ztag}"
    return label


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
    """Non-heuristic Jev candidate builder (Option A: full clean leaves up to 50).

    - When clean interactive leaves <= max_items (default 50): includes ALL leaves in reading order.
    - When > max_items: preserves exact goal literal matches first, then fills remaining slots
      in pure reading order (no keyword scoring, negative penalties, or spatial zone quotas).
    """
    cap = resolve_jev_max_candidates(max_items)
    excl = excluded_indices or set()
    interactive = [
        el for el in screen.elements
        if (el.clickable or el.editable) and el.index not in excl
    ]
    if not interactive:
        return {}

    goal_ordinal = extract_goal_ordinal(goal)
    ordinals = compute_body_ordinals(
        screen,
        min_items=2 if goal_ordinal is not None else 3,
    )
    visited_set = set(visited_targets or ())

    if len(interactive) <= cap:
        selected = interactive
    else:
        literal_tokens = [tok.lower() for tok in extract_target_literals(goal)] if goal else []
        picked: list[UIElement] = []
        picked_ids: set[int] = set()
        if literal_tokens:
            for el in interactive:
                meta = f"{el.text} {el.description} {el.element_id}"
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

    return {
        str(el.index): _format_jev_candidate_label(
            el,
            screen,
            ordinals=ordinals,
            visited_set=visited_set,
            max_text_len=max_text_len,
            compact=compact,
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
    raw_terms = extract_goal_terms(goal) if goal else set()
    if raw_terms:
        strong_hits = sum(
            1
            for el in interactive
            if goal_relevance_score(f"{el.text} {el.description} {el.element_id}", raw_terms) >= 2
            or (boost_search_ui and is_top_search_candidate(el, screen))
        )
        if 1 <= strong_hits <= 3:
            return min(base_max, 12)
    return base_max


def build_interactive_criteria(
    screen: NormalizedScreen,
    max_items: int = 12,
    *,
    goal: str = "",
    visited_targets: list[str] | None = None,
    excluded_indices: set[int] | None = None,
    boost_search_ui: bool = False,
    submit_pending: bool = False,
    compact: bool = True,
    query_subject: str = "",
) -> dict[str, str]:
    """Select up to max_items high-signal interactive elements in ONE single pass.

    Combines:
    1. Bilingual goal terms + universal UI navigation concept matching
    2. Input / top-search prioritization & `(unnamed)` icon demotion
    3. Repetitive feed/list pattern caps so boilerplate items cannot starve header/footer tabs
    4. Spatial zone representation (header + bottom navigation + middle body)
    """
    excl = excluded_indices or set()
    goal_ordinal = extract_goal_ordinal(goal)
    ordinals = compute_body_ordinals(
        screen,
        min_items=2 if goal_ordinal is not None else 3,
    )
    interactive = [
        el for el in screen.elements
        if (el.clickable or el.editable) and el.index not in excl
    ]
    if not interactive:
        return {}

    visited_set = set(visited_targets or ())
    score_goal = goal
    if not boost_search_ui:
        score_goal = re.sub(r"(?:搜索结果|search\s+results?)", " ", score_goal, flags=re.IGNORECASE)
    raw_terms = extract_goal_terms(score_goal) if score_goal else set()
    if not boost_search_ui:
        raw_terms.discard("搜索")
        raw_terms.discard("search")
    terms = _expand_nav_concepts(score_goal, raw_terms, include_search=boost_search_ui) if score_goal else set()
    literal_tokens = [tok.lower() for tok in extract_target_literals(score_goal)] if score_goal else []

    def _is_visited(el: UIElement) -> bool:
        return (
            el.to_brief_label(max_text_len=24) in visited_set
            or el.to_jev_label(max_text_len=16) in visited_set
            or el.to_jev_label(max_text_len=22) in visited_set
        )

    def _is_named(el: UIElement) -> bool:
        return bool(el.text or el.description or (
            el.element_id and any(k in el.element_id.lower() for k in ("search", "back", "close", "create", "add"))
        ))

    def _score_el(el: UIElement) -> int:
        if submit_pending:
            lbl_low = (el.text or el.description or "").strip().lower()
            is_submit_btn = (
                el.clickable
                and not el.editable
                and screen.screen_height > 0
                and screen.screen_width > 0
                and el.bounds.top <= int(screen.screen_height * 0.24)
                and el.bounds.width < int(screen.screen_width * 0.25)
                and lbl_low in {"搜索", "search", "提交", "submit", "发送", "send"}
            )
            if is_submit_btn:
                return 8
            if el.editable:
                return -5
            if is_top_search_candidate(el, screen):
                return -3
        if not boost_search_ui and (el.editable or is_top_search_candidate(el, screen)):
            # Do not let top search bars match query keywords on results pages and re-open input
            return -3
        if (
            not boost_search_ui
            and query_subject
            and el.clickable
            and not el.editable
            and screen.screen_height > 0
            and el.bounds.center[1] <= int(screen.screen_height * 0.14)
        ):
            q_sub = query_subject.strip().lower()
            el_lbl = (el.text or el.description or "").strip().lower()
            if q_sub and el_lbl and (el_lbl == q_sub or (q_sub in el_lbl and len(el_lbl) <= len(q_sub) + 6)):
                return -3
        meta = f"{el.text} {el.description} {el.element_id}"
        sc = goal_relevance_score(meta, raw_terms) * 2
        if sc == 0 and terms:
            sc += goal_relevance_score(meta, terms)
        if literal_tokens and any(literal_matches_text(tok, meta) for tok in literal_tokens):
            sc += 6
        if el.editable:
            sc += 5
        elif boost_search_ui and is_top_search_candidate(el, screen):
            sc += 3
        elif not boost_search_ui and screen.is_horizontal_tab_like(el):
            tab_txt = (el.text or el.description or "").strip().lower()
            if not tab_txt or tab_txt not in goal.lower():
                sc -= 1
        if not _is_named(el):
            sc -= 2
        if goal_ordinal is not None and ordinals.get(el.index) == goal_ordinal:
            # The goal asks for a specific list position: make sure that item survives pruning
            sc += 6
        return sc

    if len(interactive) > max_items:
        # Collapse repetitive list/grid patterns beyond 2 samples unless directly goal-relevant
        pat_counts: dict[str, int] = {}
        repeat_penalties: list[int] = []
        scores: list[int] = []
        visited_flags: list[int] = []
        for el in interactive:
            sc = _score_el(el)
            vis = 1 if _is_visited(el) else 0
            pk = _pattern_key(el)
            pat_counts[pk] = pat_counts.get(pk, 0) + 1
            rep_pen = 1 if (pk != "(unnamed)" and pat_counts[pk] > 2 and sc <= 0) else 0
            scores.append(sc)
            visited_flags.append(vis)
            repeat_penalties.append(rep_pen)

        top_cut = int(screen.screen_height * 0.18)
        bottom_cut = int(screen.screen_height * 0.84)

        def _rank_key(pos: int) -> tuple[int, int, int, int]:
            return (
                -scores[pos],
                visited_flags[pos],
                repeat_penalties[pos],
                pos,
            )

        chosen_pos: set[int] = set()
        ranked_all = sorted(range(len(interactive)), key=_rank_key)
        top_rel_cap = max(2, max_items // 3)
        top_rel_used = 0

        # First take strongly scored items (cap non-editable header matches so body cards stay visible)
        for pos in ranked_all:
            if len(chosen_pos) >= max_items:
                break
            if scores[pos] > 0:
                el = interactive[pos]
                if not el.editable and el.bounds.top <= top_cut:
                    if top_rel_used >= top_rel_cap:
                        continue
                    top_rel_used += 1
                chosen_pos.add(pos)

        # Reserve majority body-zone slots so search results / answer cards are never crowded out by tabs
        body_cands = [
            pos for pos in ranked_all
            if pos not in chosen_pos
            and top_cut < interactive[pos].bounds.center[1] < bottom_cut
        ]
        body_quota = max(2, max_items // 2)
        body_already = sum(
            1 for pos in chosen_pos if top_cut < interactive[pos].bounds.center[1] < bottom_cut
        )
        for pos in body_cands[: max(0, body_quota - body_already)]:
            if len(chosen_pos) >= max_items:
                break
            chosen_pos.add(pos)

        # Ensure bottom navigation/action bar coverage, sampling left + right + middle edges
        # so unnamed far-right tabs (e.g. Profile/Mine) are not crowded out by tie-break order.
        bottom_cands = sorted(
            (
                pos
                for pos in ranked_all
                if pos not in chosen_pos and interactive[pos].bounds.bottom >= bottom_cut
            ),
            key=lambda p: (interactive[p].bounds.center[0], p),
        )
        if bottom_cands:
            diverse_bottom: list[int] = []
            lo, hi = 0, len(bottom_cands) - 1
            while lo <= hi:
                diverse_bottom.append(bottom_cands[hi])
                if lo != hi:
                    diverse_bottom.append(bottom_cands[lo])
                lo += 1
                hi -= 1
            bottom_quota = min(6, max(2, max_items // 4))
            for pos in diverse_bottom[:bottom_quota]:
                if len(chosen_pos) >= max_items:
                    break
                chosen_pos.add(pos)

        # Ensure top navigation/search bar coverage
        top_cands = [
            pos for pos in ranked_all
            if pos not in chosen_pos and interactive[pos].bounds.top <= top_cut
        ]
        for pos in top_cands[: min(5, max(1, max_items // 4))]:
            if len(chosen_pos) >= max_items:
                break
            chosen_pos.add(pos)

        # Fill remaining budget across ranked candidates
        for pos in ranked_all:
            if len(chosen_pos) >= max_items:
                break
            chosen_pos.add(pos)

        selected = [interactive[pos] for pos in sorted(chosen_pos)]
    else:
        selected = interactive
    if literal_tokens:
        selected_ids = {el.index for el in selected}
        for el in interactive:
            if el.index in selected_ids:
                continue
            meta_low = f"{el.text} {el.description} {el.element_id}"
            if any(literal_matches_text(tok, meta_low) for tok in literal_tokens):
                selected.append(el)
                selected_ids.add(el.index)

    criteria: dict[str, str] = {}
    for el in selected:
        label = (
            el.to_jev_label(max_text_len=24)
            if compact
            else el.to_brief_label(max_text_len=28)
        )
        if el.index in ordinals:
            label = f"{label} [#{ordinals[el.index]}]"
        if boost_search_ui and not el.editable and is_top_search_candidate(el, screen) and "[search]" not in label:
            label = f"{label} [top-bar]"
        if _is_visited(el):
            label = f"{label} [visited]"
        if compact and screen.screen_height > 0:
            ztag = screen.element_zone_tag(el, compact_for_jev=True)
            if ztag and ztag not in label:
                label = f"{label} {ztag}"
        criteria[str(el.index)] = label
    return criteria


_APP_CRITERIA_STOP_TERMS = frozenset({
    "app",
    "apps",
    "application",
    "应用",
    "软件",
    "桌面",
    "图标",
    "列表",
    "打开",
    "启动",
    "进入",
    "search",
    "query",
    "find",
    "search_bar",
    "searchbox",
})


def build_app_criteria(
    installed_apps: list[str],
    goal: str,
    max_items: int = 25,
    *,
    compact: bool = True,
    require_match: bool = False,
) -> dict[str, str]:
    """Prioritize goal-matching & common system bundles within the single-pass cap."""
    explicit_terms: set[str] = set()
    for app_name in extract_target_app_names(goal):
        low_name = app_name.lower()
        if low_name and low_name not in _APP_CRITERIA_STOP_TERMS:
            explicit_terms.add(low_name)
        explicit_terms.update(extract_goal_terms(app_name) - _APP_CRITERIA_STOP_TERMS)
        for key, syns in BILINGUAL_SYNONYMS.items():
            if key == low_name or key in low_name or low_name in key:
                explicit_terms.update(s.lower() for s in syns if s.lower() not in _APP_CRITERIA_STOP_TERMS)

    fallback_terms = extract_goal_terms(goal) - _APP_CRITERIA_STOP_TERMS
    pool = (
        [b for b in installed_apps if not b.startswith("com.atomicservice.")]
        if require_match
        else installed_apps
    )
    ranked = sorted(
        pool,
        key=lambda b: (
            -goal_relevance_score(b, explicit_terms),
            -goal_relevance_score(b, fallback_terms),
            0 if any(h in b.lower() for h in SYSTEM_APP_HINTS) else 1,
            b,
        ),
    )
    if require_match:
        if explicit_terms:
            ranked = [b for b in ranked if goal_relevance_score(b, explicit_terms) > 0]
        elif fallback_terms:
            matched = [b for b in ranked if goal_relevance_score(b, fallback_terms) > 0]
            if matched:
                ranked = matched
    if compact:
        return {b: b for b in ranked[:max_items]}
    return {b: f"Launch HarmonyOS bundle {b}" for b in ranked[:max_items]}


def rank_installed_apps_for_llm(
    installed_apps: list[str] | None,
    goal: str,
    limit: int = 30,
) -> list[str] | None:
    if not installed_apps:
        return installed_apps
    filtered = [b for b in installed_apps if not b.startswith("com.atomicservice.")]
    if not filtered:
        filtered = list(installed_apps)
    return list(build_app_criteria(filtered, goal, max_items=limit).keys())


def shrink_for_token_budget(
    state_payload: str | dict[str, Any],
    questions: dict[str, dict[str, Any]],
) -> tuple[str | dict[str, Any], dict[str, dict[str, Any]]]:
    """Compact state and choice options when hitting a 32K gateway token budget."""
    if isinstance(state_payload, dict):
        compact_state: dict[str, Any] = {
            k: v
            for k, v in state_payload.items()
            if k in {"goal", "step", "screen", "last_action_warning", "privacy_button_geometry"}
        }
        scr = compact_state.get("screen")
        if isinstance(scr, str):
            scr_lines = scr.splitlines()
            if len(scr_lines) > 18:
                compact_state["screen"] = "\n".join(scr_lines[:18])
    elif isinstance(state_payload, str):
        lines = state_payload.splitlines()
        compact_state = "\n".join(lines[:18])
    else:
        compact_state = state_payload

    compact_qs: dict[str, dict[str, Any]] = {}
    for q_name, q_spec in questions.items():
        q_copy = dict(q_spec)
        if q_copy.get("type") == "choice" and isinstance(q_copy.get("criteria"), dict):
            crit = q_copy["criteria"]
            cap = 10 if q_name in {"target", "app"} else len(crit)
            if len(crit) > cap:
                q_copy["criteria"] = dict(list(crit.items())[:cap])
        compact_qs[q_name] = q_copy
    return compact_state, compact_qs
