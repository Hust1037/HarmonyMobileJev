"""Jev Choice criteria builders, single-pass diverse pruning, and 32K budget compaction."""

from __future__ import annotations

import re
from typing import Any

from ..core.intent import (
    BILINGUAL_SYNONYMS,
    SYSTEM_APP_HINTS,
    extract_goal_terms,
    extract_target_app_names,
    goal_relevance_score,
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
    return (
        el.clickable
        and el.bounds.top <= int(screen.screen_height * 0.12)
        and el.bounds.width >= int(screen.screen_width * 0.45)
        and el.bounds.height <= int(screen.screen_height * 0.08)
    )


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

        # Ensure bottom navigation/action bar coverage
        bottom_cands = [
            pos for pos in ranked_all
            if pos not in chosen_pos and interactive[pos].bounds.bottom >= bottom_cut
        ]
        for pos in bottom_cands[: min(2, max(1, max_items // 5))]:
            if len(chosen_pos) >= max_items:
                break
            chosen_pos.add(pos)

        # Ensure top navigation/search bar coverage
        top_cands = [
            pos for pos in ranked_all
            if pos not in chosen_pos and interactive[pos].bounds.top <= top_cut
        ]
        for pos in top_cands[: min(3, max(1, max_items // 4))]:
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

    criteria: dict[str, str] = {}
    for el in selected:
        label = (
            el.to_jev_label(max_text_len=18)
            if compact
            else el.to_brief_label(max_text_len=24)
        )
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
