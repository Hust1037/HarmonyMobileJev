"""Jev Choice criteria builders, single-pass diverse pruning, and 32K budget compaction."""

from __future__ import annotations

import re
from typing import Any

from ..core.intent import (
    BILINGUAL_SYNONYMS,
    SYSTEM_APP_HINTS,
    extract_goal_terms,
    extract_target_app_names,
    extract_target_literals,
    filter_user_launchable_bundles,
    goal_relevance_score,
    is_internal_system_bundle,
    literal_matches_text,
)
from ..core.models import NormalizedScreen, UIElement
from .criteria_ranking import (
    JEV_MAX_CANDIDATES,
    JEV_MAX_CANDIDATES_CEILING,
    JEV_MAX_ELEMENTS_CEILING,
    _expand_nav_concepts,
    _format_jev_candidate_label,
    _is_visited_element,
    _pattern_key,
    build_jev_candidates,
    compute_body_ordinals,
    compute_goal_ordinals,
    extract_goal_ordinal,
    is_top_search_candidate,
    resolve_jev_max_candidates,
    resolve_jev_max_elements,
    select_focused_max_items,
)

_APP_CRITERIA_STOP_TERMS = frozenset({
    "app", "apps", "application", "应用", "软件", "桌面", "图标", "列表",
    "打开", "启动", "进入", "search", "query", "find", "search_bar", "searchbox",
})


def _score_interactive_element(
    el: UIElement,
    screen: NormalizedScreen,
    *,
    goal: str,
    raw_terms: set[str],
    terms: set[str],
    literal_tokens: list[str],
    boost_search_ui: bool,
    submit_pending: bool,
    query_subject: str,
    goal_ordinal: int | None,
    ordinals: dict[int, int],
) -> int:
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
    meta = f"{el.text} {el.hint} {el.description} {el.element_id}"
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
    is_named = bool(
        el.text
        or el.hint
        or el.description
        or (el.element_id and any(k in el.element_id.lower() for k in ("search", "back", "close", "create", "add")))
    )
    if not is_named:
        sc -= 2
    if goal_ordinal is not None and ordinals.get(el.index) == goal_ordinal:
        sc += 6
    return sc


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
    """Select up to max_items high-signal interactive elements in ONE single pass."""
    excl = excluded_indices or set()
    goal_ordinal = extract_goal_ordinal(goal)
    ordinals = compute_goal_ordinals(screen, goal)
    interactive = [
        el for el in screen.elements
        if (el.clickable or el.editable) and el.index not in excl
    ]
    if not interactive:
        return {}

    visited_set = set(visited_targets or ())
    score_goal = goal if boost_search_ui else re.sub(r"(?:搜索结果|search\s+results?)", " ", goal, flags=re.IGNORECASE)
    raw_terms = extract_goal_terms(score_goal) if score_goal else set()
    if not boost_search_ui:
        raw_terms.discard("搜索")
        raw_terms.discard("search")
    terms = _expand_nav_concepts(score_goal, raw_terms, include_search=boost_search_ui) if score_goal else set()
    literal_tokens = [tok.lower() for tok in extract_target_literals(score_goal)] if score_goal else []

    if len(interactive) > max_items:
        pat_counts: dict[str, int] = {}
        repeat_penalties: list[int] = []
        scores: list[int] = []
        visited_flags: list[int] = []
        for el in interactive:
            sc = _score_interactive_element(
                el,
                screen,
                goal=goal,
                raw_terms=raw_terms,
                terms=terms,
                literal_tokens=literal_tokens,
                boost_search_ui=boost_search_ui,
                submit_pending=submit_pending,
                query_subject=query_subject,
                goal_ordinal=goal_ordinal,
                ordinals=ordinals,
            )
            vis = 1 if _is_visited_element(el, visited_set) else 0
            pk = _pattern_key(el)
            pat_counts[pk] = pat_counts.get(pk, 0) + 1
            rep_pen = 1 if (pk != "(unnamed)" and pat_counts[pk] > 2 and sc <= 0) else 0
            scores.append(sc)
            visited_flags.append(vis)
            repeat_penalties.append(rep_pen)

        top_cut = int(screen.screen_height * 0.18)
        bottom_cut = int(screen.screen_height * 0.84)
        ranked_all = sorted(
            range(len(interactive)),
            key=lambda pos: (-scores[pos], visited_flags[pos], repeat_penalties[pos], pos),
        )
        chosen_pos: set[int] = set()
        top_rel_cap = max(2, max_items // 3)
        top_rel_used = 0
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

        body_cands = [
            pos for pos in ranked_all
            if pos not in chosen_pos and top_cut < interactive[pos].bounds.center[1] < bottom_cut
        ]
        body_quota = max(2, max_items // 2)
        body_already = sum(1 for pos in chosen_pos if top_cut < interactive[pos].bounds.center[1] < bottom_cut)
        for pos in body_cands[: max(0, body_quota - body_already)]:
            if len(chosen_pos) >= max_items:
                break
            chosen_pos.add(pos)

        bottom_cands = sorted(
            (pos for pos in ranked_all if pos not in chosen_pos and interactive[pos].bounds.bottom >= bottom_cut),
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
            for pos in diverse_bottom[: min(6, max(2, max_items // 4))]:
                if len(chosen_pos) >= max_items:
                    break
                chosen_pos.add(pos)

        top_cands = [pos for pos in ranked_all if pos not in chosen_pos and interactive[pos].bounds.top <= top_cut]
        for pos in top_cands[: min(5, max(1, max_items // 4))]:
            if len(chosen_pos) >= max_items:
                break
            chosen_pos.add(pos)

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
            meta_low = f"{el.text} {el.hint} {el.description} {el.element_id}"
            if any(literal_matches_text(tok, meta_low) for tok in literal_tokens):
                selected.append(el)
                selected_ids.add(el.index)

    from ..core.screen_format import apply_wide_search_label, wide_search_input_indices

    wide_search_ids = wide_search_input_indices(screen)
    criteria: dict[str, str] = {}
    for el in selected:
        label = el.to_jev_label(max_text_len=24) if compact else el.to_brief_label(max_text_len=28)
        label = apply_wide_search_label(label, el, screen, wide_search_ids)
        if goal_ordinal is not None and el.index in ordinals:
            label = f"{label} [#{ordinals[el.index]}]"
        if boost_search_ui and not el.editable and is_top_search_candidate(el, screen) and "[search]" not in label:
            label = f"{label} [top-bar]"
        if _is_visited_element(el, visited_set):
            label = f"{label} [visited]"
        if compact and screen.screen_height > 0:
            ztag = screen.element_zone_tag(el, compact_for_jev=True)
            if ztag and ztag not in label:
                label = f"{label} {ztag}"
        criteria[str(el.index)] = label
    return criteria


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
    pool = [b for b in installed_apps if not b.startswith("com.atomicservice.")] if require_match else installed_apps
    ranked = sorted(
        pool,
        key=lambda b: (
            -goal_relevance_score(b, explicit_terms),
            -goal_relevance_score(b, fallback_terms),
            1 if (is_internal_system_bundle(b) or b.lower().startswith(("com.huawei.", "com.ohos.", "ohos."))) else 0,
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
    limit: int = 80,
) -> list[str] | None:
    if not installed_apps:
        return installed_apps
    filtered = filter_user_launchable_bundles(installed_apps)
    return list(build_app_criteria(filtered, goal, max_items=limit).keys())


def shrink_for_token_budget(
    state_payload: str | dict[str, Any],
    questions: dict[str, dict[str, Any]],
) -> tuple[str | dict[str, Any], dict[str, dict[str, Any]]]:
    """Compact state and choice options when hitting a 32K gateway token budget."""
    goal_str = ""
    if isinstance(state_payload, dict):
        goal_str = str(state_payload.get("goal") or "")
        compact_state: dict[str, Any] = {
            k: v
            for k, v in state_payload.items()
            if k
            in {
                "goal",
                "overall_goal",
                "goal_constraints",
                "previous_action",
                "step",
                "screen",
                "last_action_warning",
                "privacy_button_geometry",
                "working_memory",
                "ui_mode",
                "candidate_note",
            }
        }
        for trim_key in ("overall_goal", "goal_constraints", "previous_action"):
            if isinstance(compact_state.get(trim_key), str) and len(compact_state[trim_key]) > 140:
                compact_state[trim_key] = compact_state[trim_key][:140]
        if isinstance(compact_state.get("working_memory"), str) and len(compact_state["working_memory"]) > 180:
            compact_state["working_memory"] = compact_state["working_memory"][:180]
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

    goal_terms = extract_goal_terms(goal_str) if goal_str else set()
    literal_toks = [t.lower() for t in extract_target_literals(goal_str)] if goal_str else []

    def _rank_score(text: Any) -> int:
        return (
            6 * int(any(literal_matches_text(tok, text) for tok in literal_toks))
            + goal_relevance_score(text, goal_terms)
        )

    def _is_elem_action_key(key: Any) -> bool:
        s = str(key)
        return ":" in s and s.split(":", 1)[1].isdigit()

    compact_qs: dict[str, dict[str, Any]] = {}
    for q_name, q_spec in questions.items():
        q_copy = dict(q_spec)
        if q_copy.get("type") == "choice" and isinstance(q_copy.get("criteria"), dict):
            crit = q_copy["criteria"]
            if q_name == "action" and len(crit) > 16 and any(_is_elem_action_key(k) for k in crit):
                elem_items = [(k, v) for k, v in crit.items() if _is_elem_action_key(k)]
                non_elem_items = [(k, v) for k, v in crit.items() if not _is_elem_action_key(k)]
                elem_cap = max(4, 16 - len(non_elem_items))
                if len(elem_items) > elem_cap:
                    if goal_terms or literal_toks:
                        elem_items = sorted(
                            elem_items,
                            key=lambda kv: (-_rank_score(kv[1]), int(str(kv[0]).split(":", 1)[1])),
                        )
                    q_copy["criteria"] = dict([*elem_items[:elem_cap], *non_elem_items])
            else:
                cap = 10 if q_name in {"target", "app"} else len(crit)
                if len(crit) > cap:
                    if q_name == "target" and (goal_terms or literal_toks):
                        ranked_items = sorted(
                            crit.items(),
                            key=lambda kv: (
                                -_rank_score(kv[1]),
                                int(kv[0]) if str(kv[0]).isdigit() else 999999,
                            ),
                        )
                        q_copy["criteria"] = dict(ranked_items[:cap])
                    else:
                        q_copy["criteria"] = dict(list(crit.items())[:cap])
        compact_qs[q_name] = q_copy
    return compact_state, compact_qs


__all__ = [
    "JEV_MAX_CANDIDATES",
    "JEV_MAX_CANDIDATES_CEILING",
    "JEV_MAX_ELEMENTS_CEILING",
    "_expand_nav_concepts",
    "_format_jev_candidate_label",
    "_pattern_key",
    "build_app_criteria",
    "build_interactive_criteria",
    "build_jev_candidates",
    "compute_body_ordinals",
    "extract_goal_ordinal",
    "is_top_search_candidate",
    "rank_installed_apps_for_llm",
    "resolve_jev_max_candidates",
    "resolve_jev_max_elements",
    "select_focused_max_items",
    "shrink_for_token_budget",
]
