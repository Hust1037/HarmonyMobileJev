"""Closed-world checklist tick-rule validation, grounding, and screen tick-off primitives."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from ..core.intent import (
    _NEEDS_PLAN_CUE_RE,
    BILINGUAL_SYNONYMS,
    extract_input_text_from_goal,
    extract_target_app_names,
    is_multi_phase_goal,
)
from ..core.models import ActionType, NormalizedScreen, compute_page_signature
from .planner import PlanStep, StepKind

if TYPE_CHECKING:
    from ..runtime.run_state import RunState

_SIMPLE_TASK_BLOCK_RE = re.compile(
    r"(?:开关|开启|关闭|切换|连接|断开|清理|清除|允许|拒绝|勾选|取消|"
    r"登录|注册|退出|发送|搜索|输入|填写|修改|删除|粘贴|复制|长按|分享|查看|记录|提取|对比|汇总)",
    re.IGNORECASE,
)
_SIMPLE_TASK_NON_ENTRY_WORDS = frozenset({"搜索", "search", "query", "find"})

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
    "确定", "完成", "搜索", "下一步", "允许", "拒绝", "返回",
    "关闭", "确认", "同意", "提交", "继续", "跳过",
)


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
            for value in (el.text, el.hint, el.description, el.element_id):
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
    return (
        DEFAULT_BUDGET_WITH_RULE
        if isinstance(rule, dict) and rule.get("type")
        else DEFAULT_BUDGET_WITHOUT_RULE
    )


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
                        trace.step >= activated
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
        for value in (el.text, el.description, el.hint):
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
        extras: list[str] = []
        if item.kind != StepKind.NAVIGATE:
            extras.append(f"kind={item.kind.value}")
        if item.executor != "auto":
            extras.append(f"exec={item.executor}")
        if item.target_app:
            extras.append(f"app={item.target_app}")
        if item.input_text:
            extras.append(f"text={item.input_text[:40]!r}")
        extra_part = f" [{', '.join(extras)}]" if extras else ""
        lines.append(f"[{mark}] #{item.id} {item.intent[:120]}{rule_part}{state_part}{extra_part}")
    return "\n".join(lines)


def checklist_items_payload(steps_plan: list[PlanStep]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for it in steps_plan:
        if it.status == "skipped":
            continue
        row: dict[str, Any] = {"id": it.id, "intent": it.intent, "tick_rule": it.tick_rule}
        if it.kind != StepKind.NAVIGATE:
            row["kind"] = it.kind.value
        if it.executor != "auto":
            row["executor"] = it.executor
        if it.target_app:
            row["target_app"] = it.target_app
        if it.input_text:
            row["input_text"] = it.input_text
        payload.append(row)
    return payload


def try_build_simple_checklist(
    goal: str,
    *,
    screen: NormalizedScreen,
    installed_apps: list[str] | None,
    initial_bundle: str,
    target_bundle: str | None,
) -> list[PlanStep] | None:
    """Build a single-item 0-LLM checklist for pure single-app navigation goals, else None."""
    del installed_apps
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
