"""Jev Choice criteria builders, single-pass diverse pruning, and 32K budget compaction."""

from __future__ import annotations

import math
import re
from typing import Any

from ..core.intent import SYSTEM_APP_HINTS, extract_goal_terms, goal_relevance_score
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


def _expand_nav_concepts(goal: str, terms: set[str]) -> set[str]:
    expanded = set(terms)
    low = goal.lower()
    for group in _NAV_CONCEPT_GROUPS:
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
    low_meta = f"{el.element_id} {el.description}".lower()
    if any(k in low_meta for k in ("search", "query", "搜索")):
        return True
    return (
        el.clickable
        and el.bounds.top <= int(screen.screen_height * 0.18)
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
    compact: bool = True,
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
    raw_terms = extract_goal_terms(goal) if goal else set()
    terms = _expand_nav_concepts(goal, raw_terms) if goal else set()

    def _is_visited(el: UIElement) -> bool:
        return (
            el.to_brief_label(max_text_len=24) in visited_set
            or el.to_jev_label(max_text_len=16) in visited_set
        )

    def _is_named(el: UIElement) -> bool:
        return bool(el.text or el.description or (
            el.element_id and any(k in el.element_id.lower() for k in ("search", "back", "close", "create", "add"))
        ))

    def _score_el(el: UIElement) -> int:
        meta = f"{el.text} {el.description} {el.element_id}"
        sc = goal_relevance_score(meta, raw_terms) * 2
        if sc == 0 and terms:
            sc += goal_relevance_score(meta, terms)
        if el.editable:
            sc += 5 if boost_search_ui else 3
        elif boost_search_ui and is_top_search_candidate(el, screen):
            sc += 3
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

        # First take any strongly scored (relevant/editable) or search hits
        for pos in ranked_all:
            if len(chosen_pos) >= max_items:
                break
            if scores[pos] > 0:
                chosen_pos.add(pos)

        # Ensure bottom navigation/action bar coverage (prevents header/feed starving bottom tabs)
        bottom_cands = [
            pos for pos in ranked_all
            if pos not in chosen_pos and interactive[pos].bounds.bottom >= bottom_cut
        ]
        for pos in bottom_cands[: min(3, max(1, max_items // 4))]:
            if len(chosen_pos) >= max_items:
                break
            chosen_pos.add(pos)

        # Ensure top navigation/search bar coverage
        top_cands = [
            pos for pos in ranked_all
            if pos not in chosen_pos and interactive[pos].bounds.top <= top_cut
        ]
        for pos in top_cands[: min(2, max(1, max_items // 5))]:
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
            el.to_jev_label(max_text_len=16)
            if compact
            else el.to_brief_label(max_text_len=24)
        )
        if boost_search_ui and not el.editable and is_top_search_candidate(el, screen) and "[search]" not in label:
            label = f"{label} [top-bar]"
        if _is_visited(el):
            label = f"{label} [visited]"
        criteria[str(el.index)] = label
    return criteria


def should_use_hierarchical_target(
    screen: NormalizedScreen,
    goal: str,
    *,
    max_flat_items: int = 18,
    warning: str | None = None,
    excluded_indices: set[int] | None = None,
    boost_search_ui: bool = False,
) -> bool:
    """Use jev-tree 2-stage bucketing when interactive controls exceed single-pass cap
    and keyword ranking has no strong hit (or previous action stalled).
    """
    excl = excluded_indices or set()
    interactive = [
        el for el in screen.elements
        if (el.clickable or el.editable) and el.index not in excl
    ]
    if len(interactive) <= max_flat_items:
        return False
    if warning:
        return True
    if boost_search_ui and any(is_top_search_candidate(el, screen) for el in interactive):
        return False
    terms = extract_goal_terms(goal) if goal else set()
    if not terms:
        return True
    return not any(
        goal_relevance_score(f"{el.text} {el.description} {el.element_id}", terms) > 0
        for el in interactive
    )


def build_interactive_buckets(
    screen: NormalizedScreen,
    *,
    visited_targets: list[str] | None = None,
    excluded_indices: set[int] | None = None,
    max_buckets: int = 6,
    target_bucket_size: int = 14,
) -> tuple[dict[str, str], dict[str, list[UIElement]]]:
    """Partition all interactive elements into spatial buckets (`jev-tree` Pass 1)."""
    excl = excluded_indices or set()
    interactive = [
        el for el in screen.elements
        if (el.clickable or el.editable) and el.index not in excl
    ]
    if not interactive:
        return {}, {}

    bucket_size = max(target_bucket_size, math.ceil(len(interactive) / max_buckets))
    band_names = ("Top", "Upper", "Middle", "Lower", "Bottom", "Footer")
    bucket_criteria: dict[str, str] = {}
    bucket_map: dict[str, list[UIElement]] = {}
    visited_set = set(visited_targets or ())

    for b_idx, start in enumerate(range(0, len(interactive), bucket_size)):
        chunk = interactive[start : start + bucket_size]
        key = f"B{b_idx}"
        bucket_map[key] = chunk
        avg_y = sum(el.bounds.center[1] for el in chunk) / max(1, len(chunk))
        band_i = min(len(band_names) - 1, int((avg_y / max(1, screen.screen_height)) * len(band_names)))
        previews: list[str] = []
        preview_chars = 0
        for el in chunk:
            txt = (el.text or el.description or el.element_id or "(icon)").strip()
            if len(txt) > 10:
                txt = txt[:8] + ".."
            if el.to_brief_label(max_text_len=24) in visited_set:
                txt += "*"
            if txt not in previews:
                if previews and preview_chars + len(txt) + 3 > 110:
                    continue
                previews.append(txt)
                preview_chars += len(txt) + 3
        bucket_criteria[key] = (
            f"{band_names[band_i]} region ({len(chunk)} items): {' | '.join(previews)}"
        )
    return bucket_criteria, bucket_map


def build_app_criteria(
    installed_apps: list[str],
    goal: str,
    max_items: int = 25,
    *,
    compact: bool = True,
) -> dict[str, str]:
    """Prioritize goal-matching & common system bundles within the single-pass cap."""
    app_focus = goal
    m_app = re.search(r"(?:打开|启动|进入|在|用)\s*([^\s，,。；;并然后去]+)", goal)
    if m_app:
        app_focus = m_app.group(1)
    terms = extract_goal_terms(app_focus) | (
        extract_goal_terms(goal)
        - {"search", "query", "find", "search_bar", "searchbox"}
    )
    ranked = sorted(
        installed_apps,
        key=lambda b: (
            -goal_relevance_score(b, terms),
            0 if any(h in b.lower() for h in SYSTEM_APP_HINTS) else 1,
            b,
        ),
    )
    if compact:
        return {b: f"Open {b}" for b in ranked[:max_items]}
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
