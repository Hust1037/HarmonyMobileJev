"""Closed-world, deterministic checklist primitives for the Manager–Jev loop."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from ..core.intent import extract_goal_terms
from ..core.models import ActionType, AgentAction, NormalizedScreen
from .checklist_rules import (
    DEFAULT_BUDGET_WITHOUT_RULE,
    DEFAULT_BUDGET_WITH_RULE,
    MAX_OBSERVED_TEXTS,
    MAX_TICK_TEXT_LEN,
    PROGRESS_WORDS,
    TICK_RULE_TYPES,
    _clean_intent,
    _clean_text,
    _element_label,
    _find_flag_element,
    _find_visible_element,
    _grounding_sources,
    _is_grounded,
    _lexicon_words,
    _norm,
    append_observed_texts,
    checklist_items_payload,
    format_checklist_for_prompt,
    rule_signature,
    rule_summary,
    step_budget_for_rule,
    tick_due_items,
    try_build_simple_checklist,
    validate_tick_rule,
)
from .criteria import is_top_search_candidate
from .planner import EXECUTOR_ROUTES, PlanStep, StepKind

if TYPE_CHECKING:
    from ..runtime.run_state import RunState

_QUOTED_ENTITY_RE = re.compile(r'["“「『]([^"”」』]{1,30})["”」』]')
_COPY_GESTURE_INTENT_RE = re.compile(
    r"(?:全选|复制|粘贴|select\s+all|copy|paste)",
    re.IGNORECASE,
)


def _parse_entry_kind(raw_kind: Any) -> StepKind | None:
    val = str(raw_kind or "").strip().lower()
    if not val:
        return None
    try:
        return StepKind(val)
    except ValueError:
        return None


def _parse_entry_executor(raw_exec: Any) -> str | None:
    val = str(raw_exec or "").strip().lower()
    return val if val in EXECUTOR_ROUTES else None


def _validate_item_tick_rule(
    intent: str,
    raw_rule: Any,
    *,
    state: RunState,
    screen: NormalizedScreen,
    kind: StepKind = StepKind.NAVIGATE,
    executor: str = "auto",
) -> tuple[dict[str, Any] | None, str | None]:
    del executor
    if raw_rule is None:
        return None, None
    if kind == StepKind.GESTURE:
        if intent and _COPY_GESTURE_INTENT_RE.search(intent):
            return None, "manual_review_for_copy"
        return None, "manual_review_for_gesture"
    if intent and _COPY_GESTURE_INTENT_RE.search(intent):
        return None, "manual_review_for_copy"
    if kind == StepKind.INPUT and isinstance(raw_rule, dict):
        if str(raw_rule.get("type") or "").strip().lower() == "text_visible":
            return None, "use_input_filled_for_input_step"
    return validate_tick_rule(
        raw_rule,
        goal=state.goal,
        screen=screen,
        state=state,
        installed_apps=state.installed_apps,
    )


def _cleanup_dropped(state: RunState, item_id: int) -> None:
    state.item_llm_owned.discard(item_id)
    state.item_escalations.pop(item_id, None)
    state.item_manager_turns.pop(item_id, None)
    if hasattr(state, "item_lock_steps"):
        state.item_lock_steps.pop(item_id, None)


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
        new_kind = _parse_entry_kind(entry.get("kind"))
        if new_kind is not None:
            item.kind = new_kind
        new_exec = _parse_entry_executor(entry.get("executor"))
        if new_exec is not None:
            item.executor = new_exec
        if "target_app" in entry:
            raw_ta = entry.get("target_app")
            item.target_app = str(raw_ta).strip()[:80] if raw_ta not in (None, "") else None
        if "input_text" in entry:
            raw_it = entry.get("input_text")
            item.input_text = str(raw_it).strip()[:160] if raw_it not in (None, "") else None
        raw_rule = entry.get("tick_rule")
        if raw_rule is not None:
            rule, reason = _validate_item_tick_rule(
                item.intent,
                raw_rule,
                state=state,
                screen=screen,
                kind=item.kind,
                executor=item.executor,
            )
            item.tick_rule = rule
            if rule is None and reason:
                info["rejected"].append((item.id, reason))
    item.step_budget = step_budget_for_rule(item.tick_rule)
    info["reopened_ids"].append(item.id)


def _parse_positive_int(v: Any) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int) and v > 0:
        return v
    if isinstance(v, str) and v.strip().isdigit() and int(v.strip()) > 0:
        return int(v.strip())
    return None


def apply_manager_checklist_update(
    state: RunState,
    dec: Any,
    *,
    screen: NormalizedScreen,
) -> dict[str, Any]:
    """Apply Manager `checklist` / `reopen_ids` to `state.steps_plan`."""
    checklist = getattr(dec, "checklist", None)
    raw_reopen = getattr(dec, "reopen_ids", None) or []
    reopen_req: list[int] = []
    for v in raw_reopen:
        rid = _parse_positive_int(v)
        if rid is not None and rid not in reopen_req:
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
            eid = _parse_positive_int(entry.get("id"))

            if eid is not None and eid in old_unfinished:
                item = old_unfinished[eid]
                intent_changed = item.intent != intent
                if intent_changed:
                    item.intent = intent
                new_kind = _parse_entry_kind(entry.get("kind"))
                kind_changed = new_kind is not None and new_kind != item.kind
                if new_kind is not None:
                    item.kind = new_kind
                new_exec = _parse_entry_executor(entry.get("executor"))
                exec_changed = new_exec is not None and new_exec != item.executor
                if new_exec is not None:
                    item.executor = new_exec
                if "target_app" in entry:
                    raw_ta = entry.get("target_app")
                    item.target_app = str(raw_ta).strip()[:80] if raw_ta not in (None, "") else None
                elif intent_changed:
                    item.target_app = None
                if "input_text" in entry:
                    raw_it = entry.get("input_text")
                    item.input_text = str(raw_it).strip()[:160] if raw_it not in (None, "") else None
                elif intent_changed:
                    item.input_text = None
                if intent_changed or kind_changed or exec_changed:
                    item.attempts = 0
                    _cleanup_dropped(state, eid)
                    kept_changed = True
                raw_rule = entry.get("tick_rule")
                if raw_rule is not None:
                    rule, reason = _validate_item_tick_rule(
                        item.intent,
                        raw_rule,
                        state=state,
                        screen=screen,
                        kind=item.kind,
                        executor=item.executor,
                    )
                    if rule is None and reason:
                        info["rejected"].append((eid, reason))
                else:
                    rule = None
                if rule_signature(item.tick_rule) != rule_signature(rule):
                    item.tick_rule = rule
                    item.step_budget = step_budget_for_rule(rule)
                    item.attempts = 0
                    _cleanup_dropped(state, eid)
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
                new_kind = _parse_entry_kind(entry.get("kind")) or StepKind.NAVIGATE
                new_exec = _parse_entry_executor(entry.get("executor")) or "auto"
                raw_ta = entry.get("target_app")
                target_app = str(raw_ta).strip()[:80] if raw_ta not in (None, "") else None
                raw_it = entry.get("input_text")
                input_text = str(raw_it).strip()[:160] if raw_it not in (None, "") else None
                raw_rule = entry.get("tick_rule")
                if raw_rule is not None:
                    rule, reason = _validate_item_tick_rule(
                        intent,
                        raw_rule,
                        state=state,
                        screen=screen,
                        kind=new_kind,
                        executor=new_exec,
                    )
                    if rule is None and reason:
                        info["rejected"].append((nid, reason))
                else:
                    rule = None
                new_items.append(
                    PlanStep(
                        id=nid,
                        kind=new_kind,
                        intent=intent,
                        target_app=target_app,
                        input_text=input_text,
                        executor=new_exec,
                        tick_rule=rule,
                        step_budget=step_budget_for_rule(rule),
                    )
                )
                info["added_ids"].append(nid)

        for oid, item in old_unfinished.items():
            if oid in kept_ids or oid in reopen_set or oid in reopened_from_checklist:
                continue
            if item in new_items:
                continue
            item.status = "skipped"
            state.item_dropped_ids.add(oid)
            _cleanup_dropped(state, oid)
            info["dropped_ids"].append(oid)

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


_LIST_ITEM_TARGET_RE = re.compile(
    r"(?:候选|列表|下拉|建议|结果|条目|选项|搜索结果|第一条|第[一二三四五六七八九十\d]+条|"
    r"\b(?:candidate|dropdown|suggestion|result|item|option)\b)",
    re.IGNORECASE,
)


def evaluate_mismatch(
    item: PlanStep, decision: Any, screen: NormalizedScreen
) -> tuple[str | None, list[int]]:
    """Return `(reason, matched_indices)` when Jev picked an unrelated element although a matching candidate existed."""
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
    is_input_or_top = bool(getattr(selected, "editable", False)) or is_top_search_candidate(selected, screen)
    wants_list_item = item.kind != StepKind.INPUT and bool(_LIST_ITEM_TARGET_RE.search(item.intent or ""))
    wrong_input_for_list = is_input_or_top and wants_list_item
    if is_input_or_top and not wrong_input_for_list:
        return None, []
    borrowed_map: dict[int, str] = {}
    if not (selected.text or selected.description or "").strip():
        from ..core.screen_format import infer_borrowed_text_map

        borrowed_map = infer_borrowed_text_map(screen)
    sel_borrowed = borrowed_map.get(selected.index, "")
    selected_label = _norm(f"{selected.text} {selected.description} {selected.element_id} {sel_borrowed}")
    if not wrong_input_for_list and any(word.lower() in selected_label for word in PROGRESS_WORDS):
        return None, []
    words, _source = _mismatch_wordset(item)
    words = {w for w in words if w}
    if not words:
        return None, []
    if not wrong_input_for_list and any(w in selected_label for w in words):
        return None, []
    matched_indices = [
        el.index
        for el in screen.elements
        if el.index != selected.index
        and (
            (getattr(el, "clickable", False) and not getattr(el, "editable", False) and not is_top_search_candidate(el, screen))
            if wrong_input_for_list
            else (getattr(el, "clickable", False) or getattr(el, "editable", False))
        )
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


__all__ = [
    "DEFAULT_BUDGET_WITHOUT_RULE", "DEFAULT_BUDGET_WITH_RULE", "MAX_OBSERVED_TEXTS",
    "MAX_TICK_TEXT_LEN", "PROGRESS_WORDS", "TICK_RULE_TYPES", "_clean_intent",
    "_clean_text", "_cleanup_dropped", "_element_label", "_find_flag_element",
    "_find_visible_element", "_grounding_sources", "_is_grounded", "_lexicon_words",
    "_mismatch_wordset", "_norm", "_reopen_item", "append_observed_texts",
    "apply_manager_checklist_update", "checklist_items_payload", "evaluate_mismatch",
    "format_checklist_for_prompt", "rule_signature", "rule_summary",
    "should_block_mismatch", "step_budget_for_rule", "tick_due_items",
    "try_build_simple_checklist", "validate_tick_rule",
]
