"""Closed-world, deterministic checklist primitives for the Manager–Jev loop.

A checklist item (`PlanStep` with `tick_rule`) is only ticked by one of a small closed
set of machine-checkable rules, never by generated natural-language "done" prose:

- `text_visible(text)`            non-editable screen text contains `text`
- `state_flag(text, checked|selected)`  control labeled `text` has the flag set
- `input_filled(text)`            an editable field contains `text` (or typed since activation)
- `app_visited(bundle)`           foreground switched to `bundle`
- `left_screen`                   page signature differs from the baseline at activation

Rules are validated at creation time against grounded sources (goal text, bilingual
lexicon, *history* observations, WorkingMemory) and against the current screen so
that a rule cannot be trivially satisfied the moment it is created. Invalid rules
degrade to `None` (item then requires Manager final review) instead of being guessed.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from ..core.intent import (
    _NEEDS_PLAN_CUE_RE,
    BILINGUAL_SYNONYMS,
    extract_goal_terms,
    extract_input_text_from_goal,
    extract_target_app_names,
    is_multi_phase_goal,
)
from ..core.models import ActionType, AgentAction, NormalizedScreen, compute_page_signature
from .criteria import is_top_search_candidate
from .planner import PlanStep, StepKind

if TYPE_CHECKING:
    from ..runtime.run_state import RunState

TICK_RULE_TYPES: tuple[str, ...] = (
    "text_visible",
    "state_flag",
    "input_filled",
    "app_visited",
    "left_screen",
)

DEFAULT_BUDGET_WITH_RULE = 4
DEFAULT_BUDGET_WITHOUT_RULE = 2
MAX_TICK_TEXT_LEN = 60
MAX_OBSERVED_TEXTS = 200

PROGRESS_WORDS: tuple[str, ...] = (
    "确定",
    "完成",
    "搜索",
    "下一步",
    "允许",
    "拒绝",
    "返回",
    "关闭",
    "确认",
    "同意",
    "提交",
    "继续",
    "跳过",
)

_QUOTED_ENTITY_RE = re.compile(r'["“「『]([^"”」』]{1,30})["”」』]')

_SIMPLE_TASK_BLOCK_RE = re.compile(
    r"(?:开关|开启|关闭|切换|连接|断开|清理|清除|允许|拒绝|勾选|取消|"
    r"登录|注册|退出|发送|搜索|输入|填写|修改|删除|粘贴|复制|长按|分享|查看|记录|提取|对比|汇总)",
    re.IGNORECASE,
)

_SIMPLE_TASK_NON_ENTRY_WORDS = frozenset({"搜索", "search", "query", "find"})


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def _clean_text(value: Any, *, limit: int = MAX_TICK_TEXT_LEN) -> str:
    text = re.sub(r"\s+", " ", str(value or "").strip())
    if len(text) > limit:
        text = text[:limit]
    return text


def _clean_intent(value: Any, *, limit: int = 140) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip())[:limit]


def _element_label(el: Any) -> str:
    return _norm(f"{getattr(el, 'text', '')} {getattr(el, 'description', '')} {getattr(el, 'element_id', '')}")


def _lexicon_words() -> set[str]:
    words: set[str] = set()
    for key, synonyms in BILINGUAL_SYNONYMS.items():
        words.add(str(key))
        for syn in synonyms:
            words.add(str(syn))
    return {w for w in words if len(w.strip()) >= 2}


def _grounding_sources(
    state: RunState,
    goal: str,
    *,
    include_current_screen: bool = False,
    screen: NormalizedScreen | None = None,
) -> list[str]:
    raw: list[str] = [goal or ""]
    raw.extend(_lexicon_words())
    raw.extend(state.observed_texts or [])
    raw.extend(str(item) for item in (state.memory.items or []))
    raw.extend(str(v) for v in (state.memory.text_bindings or {}).values())
    if include_current_screen and screen is not None:
        for el in screen.elements:
            for value in (el.text, el.description, el.element_id):
                if value:
                    raw.append(str(value))
    return [_norm(s) for s in raw if str(s).strip()]


def _is_grounded(text: str, sources: list[str]) -> bool:
    needle = _norm(text)
    if not needle:
        return False
    return any(needle in src for src in sources)


def _find_visible_element(
    screen: NormalizedScreen,
    text: str,
    *,
    include_editable: bool = False,
) -> Any | None:
    needle = _norm(text)
    if not needle:
        return None
    for el in screen.elements:
        if getattr(el, "editable", False) and not include_editable:
            continue
        label = _norm(f"{getattr(el, 'text', '')} {getattr(el, 'description', '')}")
        if needle in label:
            return el
    return None


def _find_flag_element(screen: NormalizedScreen, text: str, flag: str) -> Any | None:
    needle = _norm(text)
    if not needle:
        return None
    for el in screen.elements:
        if needle in _element_label(el) and bool(getattr(el, flag, False)):
            return el
    return None


def step_budget_for_rule(rule: dict[str, Any] | None) -> int:
    return DEFAULT_BUDGET_WITH_RULE if isinstance(rule, dict) and rule.get("type") else DEFAULT_BUDGET_WITHOUT_RULE


def rule_signature(rule: dict[str, Any] | None) -> tuple[tuple[str, str], ...] | None:
    if not isinstance(rule, dict):
        return None
    return tuple(sorted((str(k), str(v)) for k, v in rule.items()))


def rule_summary(rule: dict[str, Any] | None) -> str:
    if not isinstance(rule, dict):
        return ""
    rtype = str(rule.get("type") or "")
    if rtype == "text_visible":
        return f'text_visible("{rule.get("text", "")}")'
    if rtype == "state_flag":
        return f'state_flag("{rule.get("text", "")}", {rule.get("flag", "")})'
    if rtype == "input_filled":
        return f'input_filled("{rule.get("text", "")}")'
    if rtype == "app_visited":
        return f'app_visited({rule.get("bundle", "")})'
    if rtype == "left_screen":
        return "left_screen"
    return ""


def validate_tick_rule(
    raw: Any,
    *,
    goal: str,
    screen: NormalizedScreen,
    state: RunState,
    installed_apps: list[str] | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate + normalize a Manager-emitted tick rule. Returns `(rule|None, reject_reason|None)`."""
    if raw is None:
        return None, None
    if not isinstance(raw, dict):
        return None, "rule_not_object"
    rtype = str(raw.get("type") or "").strip().lower()
    if rtype not in TICK_RULE_TYPES:
        return None, f"unknown_type:{rtype}"

    if rtype == "left_screen":
        return {"type": "left_screen"}, None

    if rtype == "app_visited":
        bundle = str(raw.get("bundle") or "").strip()
        if not bundle:
            return None, "empty_bundle"
        if not installed_apps or bundle not in set(installed_apps):
            return None, "bundle_not_installed"
        if state.initial_bundle and bundle == state.initial_bundle:
            return None, "initial_bundle"
        return {"type": "app_visited", "bundle": bundle}, None

    text = _clean_text(raw.get("text"))
    if not text:
        return None, "empty_text"

    if rtype == "text_visible":
        sources = _grounding_sources(state, goal, include_current_screen=False, screen=screen)
        if not _is_grounded(text, sources):
            return None, "text_not_grounded"
        if _find_visible_element(screen, text, include_editable=False) is not None:
            return None, "already_visible_on_current_screen"
        return {"type": "text_visible", "text": text}, None

    if rtype == "state_flag":
        flag = str(raw.get("flag") or "").strip().lower()
        if flag not in {"checked", "selected"}:
            return None, "invalid_flag"
        sources = _grounding_sources(state, goal, include_current_screen=True, screen=screen)
        if not _is_grounded(text, sources):
            return None, "text_not_grounded"
        if _find_flag_element(screen, text, flag) is not None:
            return None, "flag_already_true"
        return {"type": "state_flag", "text": text, "flag": flag}, None

    if rtype == "input_filled":
        sources = _grounding_sources(state, goal, include_current_screen=False, screen=screen)
        if not _is_grounded(text, sources):
            return None, "text_not_grounded"
        return {"type": "input_filled", "text": text}, None

    return None, f"unknown_type:{rtype}"


def tick_due_items(state: RunState, screen: NormalizedScreen) -> list[dict[str, Any]]:
    """Evaluate all in-progress checklist items against the current screen; tick satisfied ones."""
    results: list[dict[str, Any]] = []
    page_sig = compute_page_signature(screen)
    step_num = state.step_number or None
    for item in state.steps_plan:
        if item.status != "in_progress":
            continue
        rule = item.tick_rule
        if not isinstance(rule, dict):
            continue
        rtype = str(rule.get("type") or "")
        hit = False
        evidence = ""
        if rtype == "text_visible":
            text = _clean_text(rule.get("text"))
            el = _find_visible_element(screen, text, include_editable=False)
            if el is not None:
                hit = True
                evidence = f'text_visible("{text}") at #{getattr(el, "index", "?")}'
        elif rtype == "state_flag":
            text = _clean_text(rule.get("text"))
            flag = str(rule.get("flag") or "").strip().lower()
            el = _find_flag_element(screen, text, flag) if flag else None
            if el is not None:
                hit = True
                evidence = f'state_flag("{text}", {flag}=True) at #{getattr(el, "index", "?")}'
        elif rtype == "input_filled":
            text = _clean_text(rule.get("text"))
            needle = _norm(text)
            for el in screen.elements:
                if not getattr(el, "editable", False):
                    continue
                field_text = _norm(f"{getattr(el, 'text', '')} {getattr(el, 'description', '')}")
                if needle and needle in field_text:
                    hit = True
                    evidence = f'input_filled("{text}") field #{getattr(el, "index", "?")}'
                    break
            if not hit and needle:
                activated = item.activated_at_step or 0
                for trace in state.steps:
                    if (
                        trace.step > activated
                        and trace.executed
                        and trace.action.action == ActionType.TYPE_TEXT
                        and _norm(trace.action.text or "") == needle
                    ):
                        hit = True
                        evidence = f'input_filled("{text}") typed at step {trace.step}'
                        break
        elif rtype == "app_visited":
            bundle = str(rule.get("bundle") or "").strip()
            if bundle and screen.foreground_bundle == bundle:
                hit = True
                evidence = f"app_visited({bundle})"
        elif rtype == "left_screen":
            if item.tick_baseline_sig and not screen.ime_window_visible and page_sig != item.tick_baseline_sig:
                hit = True
                evidence = f"left_screen({item.tick_baseline_sig[:6]}->{page_sig[:6]})"
        if hit:
            item.status = "done"
            item.ticked_at_step = step_num
            item.tick_evidence = evidence[:120]
            results.append(
                {"item_id": item.id, "rule_type": rtype, "evidence": item.tick_evidence}
            )
    return results


def append_observed_texts(state: RunState, screen: NormalizedScreen) -> None:
    """Append current-screen element texts to history (called after tick evaluation)."""
    seen = set(state.observed_texts)
    for el in screen.elements:
        for value in (el.text, el.description):
            clean = str(value or "").strip()
            if not clean or clean in seen:
                continue
            state.observed_texts.append(clean)
            seen.add(clean)
    if len(state.observed_texts) > MAX_OBSERVED_TEXTS:
        state.observed_texts = state.observed_texts[-MAX_OBSERVED_TEXTS:]


def format_checklist_for_prompt(steps_plan: list[PlanStep]) -> str:
    """Render the checklist for the Manager prompt (done + remaining items)."""
    lines: list[str] = []
    for item in steps_plan:
        if item.status == "skipped":
            continue
        mark = "x" if item.status == "done" else " "
        rule_txt = rule_summary(item.tick_rule)
        rule_part = f" (rule: {rule_txt})" if rule_txt else " (rule: none -> Manager review)"
        state_part = " <active>" if item.status == "in_progress" else ""
        lines.append(f"[{mark}] #{item.id} {item.intent[:120]}{rule_part}{state_part}")
    return "\n".join(lines)


def checklist_items_payload(steps_plan: list[PlanStep]) -> list[dict[str, Any]]:
    return [
        {"id": it.id, "intent": it.intent, "tick_rule": it.tick_rule}
        for it in steps_plan
        if it.status != "skipped"
    ]


def try_build_simple_checklist(
    goal: str,
    *,
    screen: NormalizedScreen,
    installed_apps: list[str] | None,
    initial_bundle: str,
    target_bundle: str | None,
) -> list[PlanStep] | None:
    """Build a single-item 0-LLM checklist for pure single-app navigation goals, else None."""
    if not goal or not goal.strip():
        return None
    if not target_bundle or not initial_bundle or target_bundle != initial_bundle:
        return None
    app_names = extract_target_app_names(goal)
    if len(app_names) != 1:
        return None
    if is_multi_phase_goal(goal) or _NEEDS_PLAN_CUE_RE.search(goal):
        return None
    if extract_input_text_from_goal(goal) is not None:
        return None
    if _SIMPLE_TASK_BLOCK_RE.search(goal):
        return None

    norm_goal = _norm(goal)
    app_name_norms = {_norm(name) for name in app_names}
    matched: set[str] = set()
    for key, synonyms in BILINGUAL_SYNONYMS.items():
        for word in (str(key), *(str(s) for s in synonyms)):
            w = _norm(word)
            if len(w) < 2 or w in app_name_norms or w in _SIMPLE_TASK_NON_ENTRY_WORDS:
                continue
            if w in norm_goal:
                matched.add(word.strip())
    if len(matched) != 1:
        return None
    literal = next(iter(matched))
    if _find_visible_element(screen, literal, include_editable=False) is not None:
        return None
    return [
        PlanStep(
            id=1,
            kind=StepKind.NAVIGATE,
            intent=goal.strip()[:140],
            tick_rule={"type": "text_visible", "text": literal},
            step_budget=DEFAULT_BUDGET_WITH_RULE,
        )
    ]


def _cleanup_dropped(state: RunState, item_id: int) -> None:
    state.item_llm_owned.discard(item_id)
    state.item_escalations.pop(item_id, None)
    state.item_manager_turns.pop(item_id, None)


def _reopen_item(
    state: RunState,
    item: PlanStep,
    *,
    entry: dict[str, Any] | None,
    screen: NormalizedScreen,
    info: dict[str, Any],
) -> None:
    was_rule_ticked = isinstance(item.tick_rule, dict) and bool(item.tick_rule.get("type"))
    if was_rule_ticked:
        info["false_ticks"] = int(info.get("false_ticks", 0)) + 1
    item.status = "pending"
    item.attempts = 0
    item.ticked_at_step = None
    item.tick_evidence = ""
    item.tick_baseline_fp = ""
    item.tick_baseline_sig = ""
    item.activated_at_step = None
    item.tick_rule = None
    _cleanup_dropped(state, item.id)
    if entry is not None:
        intent = _clean_intent(entry.get("intent"))
        if intent:
            item.intent = intent
        raw_rule = entry.get("tick_rule")
        if raw_rule is not None:
            rule, reason = validate_tick_rule(
                raw_rule,
                goal=state.goal,
                screen=screen,
                state=state,
                installed_apps=state.installed_apps,
            )
            item.tick_rule = rule
            if rule is None and reason:
                info["rejected"].append((item.id, reason))
    item.step_budget = step_budget_for_rule(item.tick_rule)
    info["reopened_ids"].append(item.id)


def apply_manager_checklist_update(
    state: RunState,
    dec: Any,
    *,
    screen: NormalizedScreen,
) -> dict[str, Any]:
    """Apply Manager `checklist` / `reopen_ids` to `state.steps_plan`.

    Order is fixed: (1) replace unfinished list (unless checklist is missing, or is an
    empty array together with non-empty reopen_ids), (2) reopen already-done items.
    Reopened items lose their old rule unless a new valid rule is supplied with the same id.
    """
    checklist = getattr(dec, "checklist", None)
    raw_reopen = getattr(dec, "reopen_ids", None) or []
    reopen_req: list[int] = []
    for v in raw_reopen:
        rid: int | None = None
        if isinstance(v, bool):
            rid = None
        elif isinstance(v, int):
            rid = v
        elif isinstance(v, str) and v.strip().isdigit():
            rid = int(v.strip())
        if rid is not None and rid > 0 and rid not in reopen_req:
            reopen_req.append(rid)

    info: dict[str, Any] = {
        "changed": False,
        "created": False,
        "added_ids": [],
        "kept_ids": [],
        "dropped_ids": [],
        "reopened_ids": [],
        "false_ticks": 0,
        "rejected": [],
    }
    if checklist is not None and not isinstance(checklist, list):
        checklist = None
    if checklist is None and not reopen_req:
        return info

    old_all = list(state.steps_plan)
    old_done = {it.id: it for it in old_all if it.status == "done"}
    old_unfinished = {it.id: it for it in old_all if it.status not in {"done", "skipped"}}
    old_skipped = [it for it in old_all if it.status == "skipped"]
    existing_ids = {it.id for it in old_all}
    next_id = max(existing_ids, default=0) + 1
    reopen_set = set(reopen_req)
    replacement_skipped = checklist is None or (len(checklist) == 0 and bool(reopen_req))

    new_items: list[PlanStep] = []
    kept_ids: list[int] = []
    kept_changed = False
    reopened_from_checklist: set[int] = set()

    if not replacement_skipped:
        for raw in checklist or []:
            if not isinstance(raw, dict):
                continue
            entry = dict(raw)
            intent = _clean_intent(entry.get("intent"))
            if not intent:
                continue
            raw_id = entry.get("id")
            eid: int | None = None
            if isinstance(raw_id, int) and not isinstance(raw_id, bool) and raw_id > 0:
                eid = raw_id
            elif isinstance(raw_id, str) and raw_id.strip().isdigit() and int(raw_id.strip()) > 0:
                eid = int(raw_id.strip())

            if eid is not None and eid in old_unfinished:
                item = old_unfinished[eid]
                if item.intent != intent:
                    item.intent = intent
                    item.attempts = 0
                    state.item_llm_owned.discard(eid)
                    kept_changed = True
                raw_rule = entry.get("tick_rule")
                if raw_rule is not None:
                    rule, reason = validate_tick_rule(
                        raw_rule,
                        goal=state.goal,
                        screen=screen,
                        state=state,
                        installed_apps=state.installed_apps,
                    )
                    if rule is None and reason:
                        info["rejected"].append((eid, reason))
                else:
                    rule = None
                if rule_signature(item.tick_rule) != rule_signature(rule):
                    item.tick_rule = rule
                    item.step_budget = step_budget_for_rule(rule)
                    item.attempts = 0
                    state.item_llm_owned.discard(eid)
                    kept_changed = True
                kept_ids.append(eid)
                new_items.append(item)
            elif eid is not None and eid in old_done:
                item = old_done[eid]
                _reopen_item(state, item, entry=entry, screen=screen, info=info)
                reopened_from_checklist.add(eid)
                new_items.append(item)
            else:
                if eid is not None and eid not in existing_ids and eid not in {it.id for it in new_items}:
                    nid = eid
                else:
                    while next_id in existing_ids or next_id in {it.id for it in new_items}:
                        next_id += 1
                    nid = next_id
                    next_id += 1
                raw_rule = entry.get("tick_rule")
                if raw_rule is not None:
                    rule, reason = validate_tick_rule(
                        raw_rule,
                        goal=state.goal,
                        screen=screen,
                        state=state,
                        installed_apps=state.installed_apps,
                    )
                    if rule is None and reason:
                        info["rejected"].append((nid, reason))
                else:
                    rule = None
                item = PlanStep(
                    id=nid,
                    kind=StepKind.NAVIGATE,
                    intent=intent,
                    tick_rule=rule,
                    step_budget=step_budget_for_rule(rule),
                )
                info["added_ids"].append(nid)
                new_items.append(item)

        for oid, item in old_unfinished.items():
            if oid in kept_ids or oid in reopen_set or oid in reopened_from_checklist:
                continue
            if item in new_items:
                continue
            item.status = "skipped"
            state.item_dropped_ids.add(oid)
            _cleanup_dropped(state, oid)
            info["dropped_ids"].append(oid)

    # Reopen requests for done items not already reopened through a checklist entry.
    already = set(reopened_from_checklist)
    reopen_tail: list[PlanStep] = []
    for rid in reopen_req:
        if rid in already:
            continue
        done_item = old_done.get(rid)
        if done_item is None:
            continue
        _reopen_item(state, done_item, entry=None, screen=screen, info=info)
        already.add(rid)
        reopen_tail.append(done_item)

    if replacement_skipped:
        final_list: list[PlanStep] = [
            it for it in old_all if not (it.status == "done" and it.id in already)
        ]
        final_list.extend(reopen_tail)
    else:
        final_list = [
            it
            for it in old_all
            if (it.status in {"done", "skipped"} or it in old_skipped)
            and it.id not in already
        ]
        final_list.extend(new_items)
        final_list.extend(reopen_tail)

    info["kept_ids"] = kept_ids
    info["created"] = not old_all and bool(final_list)
    info["changed"] = bool(
        info["added_ids"]
        or info["dropped_ids"]
        or info["reopened_ids"]
        or kept_changed
        or not replacement_skipped
    )
    state.steps_plan = final_list
    return info


def _mismatch_wordset(item: PlanStep) -> tuple[set[str], str]:
    rule = item.tick_rule if isinstance(item.tick_rule, dict) else None
    if rule is not None:
        rule_text = _clean_text(rule.get("text"))
        if rule_text:
            return {_norm(rule_text)}, "rule_text"
    quoted = [_norm(m.group(1)) for m in _QUOTED_ENTITY_RE.finditer(item.intent or "") if m.group(1).strip()]
    if quoted:
        return set(quoted), "quoted_entity"
    return {_norm(t) for t in extract_goal_terms(item.intent or "") if len(_norm(t)) >= 2}, "goal_terms"


def evaluate_mismatch(
    item: PlanStep, decision: Any, screen: NormalizedScreen
) -> tuple[str | None, list[int]]:
    """Return `(reason, matched_indices)` when Jev picked an unrelated element although a
    matching candidate existed.

    `matched_indices` is the untruncated list of other interactive elements whose label
    contains a word of the item's wordset; it is what a local fallback may re-pick from.
    """
    raw_action = getattr(decision, "action", None)
    if isinstance(raw_action, AgentAction):
        act_type = raw_action.action
        target_index = raw_action.target_index
    elif isinstance(raw_action, str):
        try:
            act_type = ActionType(raw_action)
        except ValueError:
            return None, []
        target_index = getattr(decision, "target_index", None)
    else:
        return None, []
    if act_type != ActionType.TAP or target_index is None:
        return None, []
    selected = screen.find_by_index(target_index)
    if selected is None:
        return None, []
    if getattr(selected, "editable", False) or is_top_search_candidate(selected, screen):
        return None, []
    selected_label = _norm(f"{selected.text} {selected.description} {selected.element_id}")
    if any(word.lower() in selected_label for word in PROGRESS_WORDS):
        return None, []
    words, _source = _mismatch_wordset(item)
    words = {w for w in words if w}
    if not words:
        return None, []
    if any(w in selected_label for w in words):
        return None, []
    matched_indices = [
        el.index
        for el in screen.elements
        if el.index != selected.index
        and (getattr(el, "clickable", False) or getattr(el, "editable", False))
        and any(w in _element_label(el) for w in words)
    ]
    if not matched_indices:
        return None, []
    return (
        f"mismatch_blocked(chosen=#{selected.index}, match_candidates={matched_indices[:5]})",
        matched_indices,
    )


def should_block_mismatch(item: PlanStep, decision: Any, screen: NormalizedScreen) -> str | None:
    """Return a reason when Jev picked an unrelated element although a matching candidate existed."""
    return evaluate_mismatch(item, decision, screen)[0]
