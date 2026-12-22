"""Checklist-mode event emitters, gating, router direct rules, and mismatch fallbacks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..cognition.checklist import (
    checklist_items_payload,
    evaluate_mismatch,
    rule_summary,
    try_build_simple_checklist,
)
from ..cognition.planner import PlanStep, StepKind
from ..cognition.router import EscalationRouter
from ..core.intent import (
    _NEEDS_PLAN_CUE_RE,
    _SYS2_CAPABILITY_RE,
    extract_explicit_launch_app_names,
    extract_input_text_from_goal,
    extract_target_app_names,
    extract_target_literals,
    literal_matches_text,
    resolve_target_app_bundle,
)
from ..core.models import ActionType, AgentAction, NormalizedScreen, StepTrace, compute_page_signature
from .events import (
    ChecklistCreatedEvent,
    ChecklistUpdatedEvent,
    ExecutorInputEvent,
    ExecutorResultEvent,
    ManagerPlanDetailsEvent,
    ManagerPlanEvent,
    ManagerResponseEvent,
    TickRuleRejectedEvent,
)
from .executor_backends import BackendDecision, _excluded_targets
from .loop_common import emit_event, execute_direct_action, fingerprint_cycle
from .run_state import RunState
from .speculative import SpeculativeInitSession

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent

MAX_FINAL_REVIEW_CALLS = 4
MAX_ITEM_ESCALATIONS = 2
MAX_ITEM_MANAGER_TURNS = 4
CHECKLIST_MATCH_COUNT_RE = re.compile(r"match_candidates=\[([^\]]*)\]")


@dataclass
class ChecklistManagerResult:
    finished: bool = False
    success: bool = False
    stop_reason: str = ""
    acted: bool = False
    updated: bool = False


@dataclass
class SpeculativeBox:
    session: SpeculativeInitSession | None = None


@dataclass
class SpecJoinResult:
    finished: bool = False
    success: bool = False
    stop_reason: str = ""
    acted: bool = False
    screen: NormalizedScreen | None = None
    shot_path: str | None = None
    outcome: str = "hit"


def emit_checklist_update_events(
    agent: HarmonyMobileJevAgent, *, state: RunState, info: dict[str, Any], step_num: int
) -> None:
    metrics = state.metrics
    if info.get("created"):
        emit_event(agent, ChecklistCreatedEvent(step=step_num, items=checklist_items_payload(state.steps_plan)))
    if info.get("changed"):
        emit_event(agent, ChecklistUpdatedEvent(
            step=step_num,
            added_ids=[int(x) for x in info.get("added_ids") or []],
            kept_ids=[int(x) for x in info.get("kept_ids") or []],
            dropped_ids=[int(x) for x in info.get("dropped_ids") or []],
            reopened_ids=[int(x) for x in info.get("reopened_ids") or []],
        ))
    metrics["items_total"] = int(metrics.get("items_total", 0)) + len(info.get("added_ids") or [])
    metrics["items_dropped_by_manager"] = int(metrics.get("items_dropped_by_manager", 0)) + len(
        info.get("dropped_ids") or []
    )
    metrics["false_ticks"] = int(metrics.get("false_ticks", 0)) + int(info.get("false_ticks", 0))
    for item_id, reject_reason in info.get("rejected") or []:
        metrics["tick_rule_rejected"] = int(metrics.get("tick_rule_rejected", 0)) + 1
        emit_event(agent, TickRuleRejectedEvent(step=step_num, item_id=int(item_id), reason=str(reject_reason)))


def record_manager_events_for_decision(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    dec: Any,
    decide_ms: float,
    step_num: int,
) -> bool:
    in_tok = int(getattr(dec, "input_tokens", 0) or 0)
    out_tok = int(getattr(dec, "output_tokens", 0) or 0)
    state.total_llm_tokens += in_tok + out_tok
    emit_event(
        agent,
        ManagerResponseEvent(
            step=step_num,
            response=str(getattr(dec, "raw_text", "") or "")[:1200],
            usage={
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "latency_ms": decide_ms,
                "model": str(getattr(dec, "model", "") or ""),
            },
        ),
    )
    thought = str(getattr(dec, "reasoning", "") or "").strip()
    accomplished = bool(getattr(dec, "request_accomplished", False)) or str(
        getattr(dec, "action", "") or ""
    ).strip().upper() == "DONE"
    answer = str(getattr(dec, "answer", "") or "").strip()
    if accomplished:
        state.last_answer = (answer or thought)[:500]
        state.current_subgoal = ""

    emit_event(
        agent,
        ManagerPlanDetailsEvent(
            step=step_num,
            plan=state.plan,
            subgoal=state.current_subgoal,
            thought=thought[:200],
            answer=answer[:500],
            memory_update="; ".join(getattr(dec, "memory", []) or [])[:300],
            progress_summary=state.progress_summary,
            success=True if accomplished else None,
            full_response=str(getattr(dec, "raw_text", "") or "")[:1600],
        ),
    )
    emit_event(
        agent,
        ManagerPlanEvent(
            step=step_num,
            plan=state.plan,
            current_subgoal=state.current_subgoal,
            thought=thought[:200],
            answer=answer[:500],
            success=True if accomplished else None,
        ),
    )
    state.plan_events.append({
        "type": "manager_plan",
        "step": step_num,
        "plan": state.plan,
        "subgoal": state.current_subgoal,
        "progress": state.progress_summary,
    })
    return accomplished


_PASSIVE_AUDIT_TRIGGER_RE = re.compile(
    r"(?:(?:触发|开启|完成|等待|停留|观察|保持).{0,24}(?:剪贴板|剪切板|通讯录|隐私|权限).{0,10}(?:检测|监控|审计|上报)"
    r"|(?:停留|等待|保持停留|观察).{0,28}(?:触发|检测|监控|审计|上报))",
    re.IGNORECASE,
)
_PASSIVE_BLOCK_ACTION_VERB_RE = re.compile(
    r"(?:点击|点开|打开|启动|切换到|回到|返回|输入|填写|下滑|上滑|滑动|"
    r"click|tap|open|launch|switch\s+to|type|input|scroll|back)",
    re.IGNORECASE,
)
_ACTIVE_MANIP_RE = re.compile(
    r"(?:长按|全选|复制|粘贴|提取|记录|写入|写进|新建|long[_\s-]*press|select\s+all|copy|paste|extract|record)",
    re.IGNORECASE,
)
_COPY_PREP_RE = re.compile(
    r"(?:长按|全选|复制|long[\s_-]*press|select\s+all|copy)",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(r"(?:然后|之后|接着|随后|[，,;；\n]|->)")
_JEV_LOCKED_REASONS = frozenset({
    "item_manager_owned",
    "router_needs_llm",
    "blind_spot",
    "guard_blocked",
    "unexpected_foreground",
})
_CONDITIONAL_GUARD_ITEM_RE = re.compile(
    r"^(?:如果|假如|若|当|如遇).{0,20}(?:弹窗|浮层|权限|登录|提示|广告|框)"
    r"|^if\s+(?:a\s+)?(?:popup|dialog|login|permission|overlay)",
    re.IGNORECASE,
)
_ACTIONABLE_ESCALATION_REASONS = _JEV_LOCKED_REASONS | frozenset({
    "item_budget_exhausted",
    "no_progress",
    "blocked",
    "ambiguous_target",
    "ambiguous_action",
    "low_confidence",
    "mismatch_blocked",
    "semantic_back_mismatch",
    "conditional_guard_untriggered",
})


def checklist_escalation_note(
    reason: str,
    item: PlanStep | None,
    state: RunState,
    *,
    llm_only: bool = False,
) -> str:
    bits = [f"reason={reason}"]
    if item is not None:
        rule_desc = rule_summary(item.tick_rule) or "none (semantic review needed)"
        bits.append(
            f"item=#{item.id} intent={item.intent[:80]!r} "
            f"attempts={item.attempts}/{item.step_budget} rule={rule_desc}"
        )
    ledger: list[str] = []
    for trace in state.steps[-3:]:
        tgt = f"[{trace.action.target_index}]" if trace.action.target_index is not None else ""
        status = "ok" if (trace.executed and not trace.error) else f"fail:{(trace.error or 'unknown')[:28]}"
        ledger.append(f"#{trace.step} {trace.action.action.value}{tgt} {status}")
    if ledger:
        bits.append("recent=" + "; ".join(ledger))
    if llm_only:
        bits.append(
            "DIRECT_OR_REWRITE: pure-LLM mode; emit a direct `action` now OR update/skip the item in `checklist` OR set request_accomplished=true"
        )
        return " | ".join(bits)[:650]
    is_locked = reason in _JEV_LOCKED_REASONS or (item is not None and item.id in state.item_llm_owned)
    if reason == "router_needs_llm":
        bits.append(
            "JEV_LOCKED_OUT (ROUTED_TO_LLM): Complex/gesture item intentionally routed to LLM; emit a direct `action` now OR replace/skip it in `checklist` OR set request_accomplished=true"
        )
    elif is_locked:
        bits.append(
            "JEV_LOCKED_OUT: Jev will NOT run this item; emit a direct `action` now OR replace/skip it in `checklist` OR set request_accomplished=true"
        )
    elif reason in _ACTIONABLE_ESCALATION_REASONS:
        bits.append(
            "DIRECT_OR_REWRITE: emit a direct `action` now OR rewrite this checklist item with clearer target cues"
        )
    return " | ".join(bits)[:650]


def direct_action_from_decision(dec: Any) -> AgentAction | None:
    dec_action_str = str(getattr(dec, "action", "") or "").strip().upper()
    if dec_action_str and dec_action_str in ActionType._value2member_map_:
        return AgentAction(
            action=ActionType(dec_action_str),
            target_index=getattr(dec, "target_index", None),
            tap_xy=getattr(dec, "tap_xy", None),
            text=getattr(dec, "text", None),
            bundle_name=getattr(dec, "bundle_name", None),
            submit=bool(getattr(dec, "submit", False)),
            confidence=0.90,
            source="llm",
            note=str(getattr(dec, "reasoning", "") or "")[:80],
        )
    return None


def execute_manager_direct_action(
    agent: HarmonyMobileJevAgent, *, state: RunState, screen: NormalizedScreen,
    action: AgentAction, step_num: int, obs_ms: float, decide_ms: float,
    server_ms: float | None, llm_in_tok: int, llm_out_tok: int, shot_path: str | None,
) -> StepTrace:
    emit_event(agent, ExecutorInputEvent(step=step_num, current_subgoal=state.current_subgoal or "(direct action)", backend="manager"))
    trace = execute_direct_action(
        agent, state=state, screen=screen, action=action, step_num=step_num,
        obs_ms=obs_ms, decide_ms=decide_ms, server_ms=server_ms,
        llm_in_tok=llm_in_tok, llm_out_tok=llm_out_tok, shot_path=shot_path,
        owner="manager",
    )
    emit_event(agent, ExecutorResultEvent(
        step=step_num, action=action.to_dict(), outcome=bool(trace.executed and not trace.error),
        error=str(trace.error or ""), summary=trace.target_label, backend="manager",
    ))
    return trace


def try_build_simple_checklist_for_agent(
    agent: HarmonyMobileJevAgent,
    state: RunState,
    screen: NormalizedScreen,
) -> list[PlanStep] | None:
    names = extract_target_app_names(state.goal)
    if len(names) != 1 or not state.installed_apps:
        return None
    target = resolve_target_app_bundle(
        agent.driver, names[0], state.installed_apps, allow_device_scan=False
    )
    if not target:
        return None
    return try_build_simple_checklist(
        state.goal,
        screen=screen,
        installed_apps=state.installed_apps,
        initial_bundle=state.initial_bundle,
        target_bundle=target,
    )


def is_gesture_or_copy_item(item: PlanStep | None) -> bool:
    if item is None:
        return False
    return item.kind == StepKind.GESTURE or bool(_COPY_PREP_RE.search(item.intent or ""))


def checklist_input_text(item: PlanStep, state: RunState) -> str | None:
    if item.kind in {StepKind.LAUNCH, StepKind.WAIT, StepKind.GESTURE, StepKind.EXTRACT}:
        return None
    if item.input_text:
        return item.input_text
    rule = item.tick_rule if isinstance(item.tick_rule, dict) else None
    if rule is not None and rule.get("type") == "input_filled":
        text = str(rule.get("text") or "").strip()
        if text:
            return text
    if state.pending_input_text:
        return state.pending_input_text
    if item.kind == StepKind.INPUT:
        return extract_input_text_from_goal(item.intent)
    return None


def checklist_gate_reason(
    agent: HarmonyMobileJevAgent,
    state: RunState,
    screen: NormalizedScreen,
    item: PlanStep,
) -> str | None:
    llm_only = getattr(agent, "brain", "") == "llm" or getattr(agent, "jev", None) is None
    has_interactive = any((el.clickable or el.editable) for el in screen.elements)
    if screen.needs_visual_fallback or not has_interactive:
        return "blind_spot"
    if not llm_only and item.id in state.item_llm_owned and not is_gesture_or_copy_item(item):
        cur_step = int(state.step_number or len(state.steps))
        locked_at = state.item_lock_steps.get(item.id)
        if locked_at is None:
            state.item_lock_steps[item.id] = cur_step
        elif cur_step - locked_at >= 3:
            state.item_llm_owned.discard(item.id)
            state.item_escalations.pop(item.id, None)
            state.item_manager_turns.pop(item.id, None)
            state.item_lock_steps.pop(item.id, None)
            item.attempts = 0
    if item.attempts >= item.step_budget:
        return "item_budget_exhausted"
    if not llm_only and item.id in state.item_llm_owned:
        return "item_manager_owned"
    ledger = getattr(state, "transition_ledger", None)
    if ledger is not None and ledger.has_recent_oscillation(screen):
        return "oscillation_2"
    last_step = state.steps[-1] if state.steps else None
    last_guard_blocked = bool(
        last_step is not None
        and "guard_blocked:" in str(last_step.error or "")
        and (
            last_step.screen_fingerprint == screen.fingerprint
            or (bool(screen.foreground_bundle) and last_step.foreground_bundle == screen.foreground_bundle)
        )
    )
    if last_guard_blocked:
        return "guard_blocked"
    fg = screen.foreground_bundle or ""
    if (
        not llm_only
        and item.kind != StepKind.LAUNCH
        and EscalationRouter.is_unexpected_app_drift(
            screen,
            expected_app_bundles=state.expected_app_bundles,
            confirmed_non_drift_bundles=getattr(state, "confirmed_non_drift_bundles", None),
            launcher_bundles=getattr(agent, "LAUNCHER_BUNDLES", frozenset()),
        )
        and fg.lower() not in (item.intent or "").lower()
        and not extract_target_app_names(item.intent or "")
        and not (
            last_step is not None
            and last_step.foreground_bundle == fg
            and last_step.action.source == "llm"
            and last_step.executed
        )
    ):
        return "unexpected_foreground"
    if state.unchanged_streak >= 2 or fingerprint_cycle(state, screen):
        return "no_progress"
    return None


_NON_JEV_FAILURE_ESCALATIONS = frozenset({
    "blind_spot",
    "router_needs_llm",
    "guard_blocked",
    "unexpected_foreground",
    "conditional_guard_untriggered",
    "item_manager_owned",
    "executor_done_refused",
})


def note_item_escalation(
    state: RunState,
    item: PlanStep | None,
    reason: str,
    *,
    allow_jev_lock: bool = True,
) -> tuple[int, int, bool]:
    metrics = state.metrics
    esc_map = metrics.setdefault("escalations", {})
    if isinstance(esc_map, dict):
        esc_map[reason] = int(esc_map.get(reason, 0)) + 1
    if item is None:
        return 0, 0, False
    # Never penalize Jev or lock out an item due to transient blind spots / router handoffs / guard blocks.
    if reason in _NON_JEV_FAILURE_ESCALATIONS:
        return int(state.item_escalations.get(item.id, 0)), int(state.item_manager_turns.get(item.id, 0)), (item.id in state.item_llm_owned)
    e_cnt = int(state.item_escalations.get(item.id, 0)) + 1
    t_cnt = int(state.item_manager_turns.get(item.id, 0)) + 1
    state.item_escalations[item.id] = e_cnt
    state.item_manager_turns[item.id] = t_cnt
    owned = allow_jev_lock and e_cnt >= MAX_ITEM_ESCALATIONS
    if owned:
        state.item_llm_owned.add(item.id)
        state.item_lock_steps.setdefault(item.id, int(state.step_number or len(state.steps)))
    return e_cnt, t_cnt, owned


def _mark_router_needs_llm(state: RunState, count_metric: bool) -> str:
    if count_metric:
        counts = state.metrics.setdefault("router_decisions", {})
        if isinstance(counts, dict):
            counts["needs_llm"] = int(counts.get("needs_llm", 0)) + 1
    return "router_needs_llm"


_EXTRACT_WRITE_CUE_RE = re.compile(
    r"(?:提取|记录|读取|对比|汇总|统计|计算|写进|写入|新建|创建|"
    r"\b(?:extract|record|compare|summarize|calculate|write|compose)\b)",
    re.IGNORECASE,
)


def free_router_reason(
    state: RunState, item: PlanStep, *, count_metric: bool = True
) -> str | None:
    if item.executor == "llm":
        return _mark_router_needs_llm(state, count_metric)
    if item.executor == "jev":
        return None
    if item.kind in {StepKind.GESTURE, StepKind.EXTRACT, StepKind.WRITE}:
        return _mark_router_needs_llm(state, count_metric)
    if item.kind in {StepKind.LAUNCH, StepKind.WAIT} or (
        item.kind == StepKind.INPUT and item.input_text
    ):
        return None
    intent = item.intent or ""
    if _CONDITIONAL_GUARD_ITEM_RE.search(intent):
        return _mark_router_needs_llm(state, count_metric)
    if _PASSIVE_AUDIT_TRIGGER_RE.search(intent) and not _ACTIVE_MANIP_RE.search(intent):
        return None
    # Allow pure-navigation steps ("查看...价格/电量/版本") to run on Jev; only hand off gestures or explicit extract/write verbs.
    if _SYS2_CAPABILITY_RE.search(intent) or (
        _EXTRACT_WRITE_CUE_RE.search(intent) and item.kind != StepKind.NAVIGATE
    ) or (_EXTRACT_WRITE_CUE_RE.search(intent) and _NEEDS_PLAN_CUE_RE.search(intent)):
        return _mark_router_needs_llm(state, count_metric)
    return None


def _normalize_literal_label(text: str) -> str:
    return re.sub(r"[\s·•\-_:,，。!！?？\"'“”‘’()（）\[\]【】]+", "", (text or "").strip()).lower()


def _literal_exact_matches_element(tok: str, el: Any) -> bool:
    norm_tok = _normalize_literal_label(tok)
    if not norm_tok:
        return False
    for raw in (el.text, el.description):
        if _normalize_literal_label(str(raw or "")) == norm_tok:
            return True
    return False


def router_direct_action(
    *,
    state: RunState,
    screen: NormalizedScreen,
    item: PlanStep,
    input_text: str | None,
) -> AgentAction | None:
    if input_text or item.attempts > 0:
        return None
    literals = extract_target_literals(item.intent or "")
    if not literals:
        return None
    # Never let rule-based literal matching blindly tap IME word chips or re-insert text just typed.
    last_st = state.steps[-1] if state.steps else None
    just_typed_norm = (
        _normalize_literal_label(last_st.action.text or "")
        if last_st is not None and last_st.executed and last_st.action.action == ActionType.TYPE_TEXT
        else ""
    )
    if just_typed_norm and any(_normalize_literal_label(tok) == just_typed_norm for tok in literals):
        return None
    ime_cutoff_y = (
        int(screen.screen_height * 0.55)
        if getattr(screen, "ime_window_visible", False) and screen.screen_height > 0
        else 0
    )
    excluded = _excluded_targets(state, screen)
    # Require exact normalized label equality to avoid substring hijacks (e.g. home search bars).
    hits = [
        el
        for el in screen.elements
        if el.clickable
        and not el.editable
        and el.index not in excluded
        and (ime_cutoff_y == 0 or el.bounds.top < ime_cutoff_y)
        and any(_literal_exact_matches_element(tok, el) for tok in literals)
    ]
    if len(hits) != 1:
        return None
    from .executor_backends import stable_element_identity

    hit_sid = stable_element_identity(hits[0], screen)
    cur_step = int(getattr(state, "step_number", 0) or len(state.steps))
    ledger = getattr(state, "transition_ledger", None)
    cur_sig = compute_page_signature(screen)
    if ledger is not None and ledger.is_cross_owner_cooldown(hit_sid, "rule", cur_step, page_sig=cur_sig):
        return None
    if any(
        h.get("act") == ActionType.TAP.value
        and h.get("stable_id") == hit_sid
        and (not h.get("page_sig") or h.get("page_sig") == cur_sig)
        for h in state.action_history[-6:]
    ):
        return None
    cand = AgentAction(
        action=ActionType.TAP,
        target_index=hits[0].index,
        confidence=1.0,
        source="rule",
        note=f"router_literal:{item.id}"[:80],
    )
    if evaluate_mismatch(item, BackendDecision(action=cand), screen)[0]:
        return None
    return cand


def desktop_direct_open_app_action(
    agent: HarmonyMobileJevAgent,
    state: RunState,
    screen: NormalizedScreen,
) -> AgentAction | None:
    """L0 zero-LLM launcher shortcut for single-app goals before Manager init."""
    if state.steps or state.steps_plan or not state.installed_apps:
        return None
    launcher_bundles = getattr(agent, "LAUNCHER_BUNDLES", frozenset())
    fg = (screen.foreground_bundle or "").strip()
    if fg not in launcher_bundles:
        return None
    names = extract_target_app_names(state.goal)
    if len(names) > 1:
        return None
    if not names:
        goal_s = (state.goal or "").strip()
        if len(re.findall(r"(?:打开|启动|切换[到至])", goal_s)) > 1:
            return None
        m = re.match(r"^\s*(?:请)?(?:打开|启动|进入)\s*([^\s,，。；;、]{2,16}?)(?:[，,。；;\s]|$)", goal_s)
        if m is None:
            return None
        names = [m.group(1)]
    target_bundle = resolve_target_app_bundle(
        agent.driver, names[0], state.installed_apps, allow_device_scan=False
    )
    if (
        not target_bundle
        or target_bundle == fg
        or target_bundle in launcher_bundles
        or target_bundle not in state.installed_apps
    ):
        # Fallback: tap a uniquely matching visible app icon on the launcher (zero hardcoded aliases).
        norm_name = _normalize_literal_label(names[0])
        if norm_name:
            icon_hits = [
                el
                for el in screen.elements
                if el.clickable
                and not el.editable
                and any(
                    _normalize_literal_label(str(raw or "")) == norm_name
                    for raw in (el.text, el.description)
                )
            ]
            if len(icon_hits) == 1:
                return AgentAction(
                    action=ActionType.TAP,
                    target_index=icon_hits[0].index,
                    confidence=1.0,
                    source="rule",
                    note=f"desktop_open_icon:{icon_hits[0].index}"[:80],
                )
        return None
    cand = AgentAction(
        action=ActionType.OPEN_APP,
        bundle_name=target_bundle,
        confidence=1.0,
        source="rule",
        note=f"desktop_open_app:{target_bundle}"[:80],
    )
    blocked_skip, _, _, _ = check_premature_copy_skip(
        agent, state=state, screen=screen, action=cand, accomplished=False
    )
    if blocked_skip:
        return None
    return cand


def drift_recovery_open_app_action(
    item: PlanStep | None,
    agent: HarmonyMobileJevAgent,
    state: RunState,
    screen: NormalizedScreen,
) -> AgentAction | None:
    """Zero-LLM L0 recovery when foreground unexpectedly drifts to an unrelated app/recents."""
    if item is None or item.kind == StepKind.LAUNCH:
        return None
    fg = (screen.foreground_bundle or "").strip()
    if not fg:
        return None
    if not EscalationRouter.is_unexpected_app_drift(
        screen,
        expected_app_bundles=state.expected_app_bundles,
        confirmed_non_drift_bundles=getattr(state, "confirmed_non_drift_bundles", None),
        launcher_bundles=getattr(agent, "LAUNCHER_BUNDLES", frozenset()),
    ):
        return None
    if fg.lower() in (item.intent or "").lower() or extract_target_app_names(item.intent or ""):
        return None
    launcher_bundles = getattr(agent, "LAUNCHER_BUNDLES", frozenset())
    ledger = getattr(state, "transition_ledger", None)
    target_bundle = (
        ledger.last_expected_bundle(state.expected_app_bundles, launcher_bundles)
        if ledger is not None
        else ""
    )
    if not target_bundle:
        return None
    if state.installed_apps and target_bundle not in state.installed_apps:
        return None
    recent_recoveries = [
        st
        for st in state.steps[-2:]
        if st.executed and st.action.action == ActionType.OPEN_APP and st.action.bundle_name == target_bundle
    ]
    if len(recent_recoveries) >= 2:
        return None
    return AgentAction(
        action=ActionType.OPEN_APP,
        bundle_name=target_bundle,
        confidence=1.0,
        source="rule",
        note=f"drift_recover:{target_bundle}"[:80],
    )


def _passive_wait_prerequisites_met(
    item: PlanStep,
    agent: HarmonyMobileJevAgent,
    state: RunState,
    screen: NormalizedScreen,
) -> bool:
    fg = screen.foreground_bundle or ""
    if not fg or fg in agent.LAUNCHER_BUNDLES:
        return False
    copy_src = extract_copy_prerequisite_source(agent, state)
    if copy_src is not None:
        if not has_executed_copy_step(state.steps):
            return False
        src_bundle = copy_src[1]
        if src_bundle and fg == src_bundle and any(b != src_bundle for b in state.expected_app_bundles):
            return False
    explicit_names = extract_target_app_names(item.intent or "")
    query = item.target_app or (explicit_names[0] if explicit_names else "")
    if query and state.installed_apps:
        target_b = resolve_target_app_bundle(
            agent.driver, query, state.installed_apps, allow_device_scan=False
        )
        if target_b and target_b != fg:
            return False
    return True


def is_passive_audit_wait_item(
    item: PlanStep | None,
    agent: HarmonyMobileJevAgent,
    state: RunState,
    screen: NormalizedScreen,
) -> bool:
    """True when `item` is a pure stay/wait audit trigger ready to complete via WAIT."""
    if item is None:
        return False
    if item.kind == StepKind.WAIT:
        return _passive_wait_prerequisites_met(item, agent, state, screen)
    if item.kind != StepKind.NAVIGATE:
        return False
    intent = (item.intent or "").strip()
    if not intent:
        return False
    if not _PASSIVE_AUDIT_TRIGGER_RE.search(intent):
        return False
    if _ACTIVE_MANIP_RE.search(intent) or _PASSIVE_BLOCK_ACTION_VERB_RE.search(intent):
        return False
    return _passive_wait_prerequisites_met(item, agent, state, screen)


def passive_audit_wait_action(
    item: PlanStep | None,
    agent: HarmonyMobileJevAgent,
    state: RunState,
    screen: NormalizedScreen,
) -> AgentAction | None:
    """Return a deterministic WAIT action for ready passive audit observation items."""
    if not is_passive_audit_wait_item(item, agent, state, screen):
        return None
    wait_text = "2.5" if float(getattr(agent, "step_delay_sec", 0.0) or 0.0) > 0.0 else None
    assert item is not None
    return AgentAction(
        action=ActionType.WAIT,
        text=wait_text,
        confidence=1.0,
        source="rule",
        note=f"passive_audit_wait:{item.id}"[:80],
    )


_DIRECT_OPEN_APP_BLOCK_VERBS_RE = re.compile(
    r"(?:点击|点开|点选|输入|填写|填入|搜索|查找|下滑|上滑|滑动|返回|关闭|"
    r"\b(?:tap|click|type|input|search|scroll|back|close)\b)",
    re.IGNORECASE,
)


def direct_open_app_action(
    item: PlanStep | None,
    agent: HarmonyMobileJevAgent,
    state: RunState,
    screen: NormalizedScreen,
) -> AgentAction | None:
    """Return deterministic OPEN_APP when a checklist item explicitly requests launching another app."""
    if item is None or item.attempts > 0 or item.executor == "llm":
        return None
    intent = (item.intent or "").strip()
    if item.kind == StepKind.LAUNCH:
        names = extract_explicit_launch_app_names(intent, first_clause_only=True) if intent else []
    elif item.kind == StepKind.NAVIGATE:
        if not intent or _ACTIVE_MANIP_RE.search(intent) or _DIRECT_OPEN_APP_BLOCK_VERBS_RE.search(intent):
            return None
        names = extract_explicit_launch_app_names(intent, first_clause_only=True)
        if not names and not item.target_app:
            return None
    else:
        return None

    target_bundle: str | None = None
    query = item.target_app or (names[0] if names else "")
    if query and state.installed_apps:
        target_bundle = resolve_target_app_bundle(
            agent.driver, query, state.installed_apps, allow_device_scan=False
        )
        if not target_bundle and item.kind == StepKind.LAUNCH:
            target_bundle = resolve_target_app_bundle(
                agent.driver, query, state.installed_apps, allow_device_scan=True
            )
    if not target_bundle:
        rule = item.tick_rule if isinstance(item.tick_rule, dict) else None
        if rule and rule.get("type") == "app_visited" and rule.get("bundle"):
            target_bundle = str(rule["bundle"]).strip()
    if (
        not target_bundle
        or target_bundle == (screen.foreground_bundle or "")
        or target_bundle in agent.LAUNCHER_BUNDLES
        or (state.installed_apps and target_bundle not in state.installed_apps)
    ):
        return None

    cand = AgentAction(
        action=ActionType.OPEN_APP,
        bundle_name=target_bundle,
        confidence=1.0,
        source="rule",
        note=f"router open_app -> {target_bundle}"[:80],
    )
    blocked_skip, _, _, _ = check_premature_copy_skip(
        agent, state=state, screen=screen, action=cand, accomplished=False
    )
    if blocked_skip:
        return None
    return cand


def pick_mismatch_fallback(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    screen: NormalizedScreen,
    item: PlanStep,
    matched_indices: list[int],
    decision: BackendDecision,
) -> AgentAction | None:
    raw_probs = decision.raw_action.get("target_probs") or {}
    probs = {int(k): float(v) for k, v in raw_probs.items() if str(k).isdigit()}
    if not probs:
        return None
    min_conf_override = float(getattr(agent, "jev_min_confidence", 0.0) or 0.0) if agent is not None else 0.0
    base_thresh = (
        min_conf_override
        if min_conf_override > 0.0
        else float(getattr(agent, "hybrid_conf_threshold", 0.35) or 0.35 if agent is not None else 0.35)
    )
    min_fallback_prob = max(0.22, min(0.60, base_thresh * 0.65))
    excluded = _excluded_targets(state, screen)
    ranked_matches = [
        i
        for i in sorted(
            (i for i in matched_indices if i in probs and i not in excluded),
            key=lambda i: (-probs[i], i),
        )
        if probs[i] >= min_fallback_prob
    ]
    for pos, idx in enumerate(ranked_matches):
        el = screen.find_by_index(idx)
        if el is None or not el.clickable or el.editable:
            continue
        prob = probs[idx]
        if len(ranked_matches) > 1 and prob < 0.50:
            others = [probs[o] for j, o in enumerate(ranked_matches) if j != pos]
            if others and (prob - max(others)) < 0.08:
                continue
        cand = AgentAction(
            action=ActionType.TAP,
            target_index=idx,
            confidence=prob,
            source="jev",
            note=f"mismatch_fallback:{item.id}"[:80],
        )
        if evaluate_mismatch(item, BackendDecision(action=cand), screen)[0]:
            continue
        return cand
    return None


def extract_copy_prerequisite_source(
    agent: HarmonyMobileJevAgent, state: RunState
) -> tuple[str, str] | None:
    """Return `(source_app_name, source_bundle)` if goal requires copying before switching apps."""
    goal = state.goal or ""
    active_goal = _PASSIVE_AUDIT_TRIGGER_RE.sub(" ", goal)
    copy_m = _COPY_PREP_RE.search(active_goal)
    if copy_m is None:
        return None
    app_names = extract_target_app_names(active_goal)
    if len(app_names) < 2:
        return None
    downstream_after_copy = any(active_goal.find(name, copy_m.start()) > copy_m.start() for name in app_names[1:])
    if not downstream_after_copy:
        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(active_goal) if c and c.strip()]
        if len(clauses) < 2:
            return None
    source_app = app_names[0]
    source_bundle = ""
    if state.installed_apps:
        source_bundle = (
            resolve_target_app_bundle(
                agent.driver, source_app, state.installed_apps, allow_device_scan=False
            )
            or ""
        )
    return source_app, source_bundle


def has_executed_copy_step(steps: list[StepTrace]) -> bool:
    """Return True when real copy UI actions executed in the current run."""
    saw_long_press = False
    post_lp_non_select_tap = False
    for tr in steps:
        if not tr.executed or tr.error:
            continue
        act = tr.action.action
        if act == ActionType.LONG_PRESS:
            saw_long_press = True
            continue
        if act == ActionType.TAP:
            lbl = (tr.target_label or "").strip().lower()
            note = (tr.action.note or "").strip().lower()
            if any(tok in lbl for tok in ("复制", "拷贝", "剪切", "copy")):
                return True
            if any(tok in note for tok in ("点击复制", "点复制", "click copy", "tap copy")):
                return True
            if saw_long_press and "全选" not in lbl and "select all" not in lbl:
                post_lp_non_select_tap = True
    return saw_long_press and post_lp_non_select_tap


def sanitize_premature_copy_memory(state: RunState) -> None:
    """Drop premature hallucinated copy-completed entries before real copy runs."""
    bad = ("已完成", "已复制", "已到剪贴板", "复制到剪贴板")
    state.memory.items = [
        m
        for m in state.memory.items
        if m.startswith("[guard]") or not any(tok in m for tok in bad)
    ]


def apply_blocked_copy_skip_state(
    state: RunState, *, src_app: str, block_reason: str
) -> None:
    """Reset hallucinated copy progress and count a premature-skip guard block."""
    sanitize_premature_copy_memory(state)
    state.memory.update(
        [f"[guard] 拦截跳过{src_app}复制({block_reason})：必须先执行长按→全选→复制"]
    )
    state.progress_summary = f"{src_app}复制尚未执行，继续在{src_app}完成长按全选并点击复制"
    esc_map = state.metrics.setdefault("escalations", {})
    if isinstance(esc_map, dict):
        esc_map["copy_prereq_blocked"] = int(esc_map.get("copy_prereq_blocked", 0)) + 1


def build_return_to_source_app_action(src_app: str, src_bundle: str) -> AgentAction:
    """Build an OPEN_APP action returning to the source copy app."""
    return AgentAction(
        action=ActionType.OPEN_APP,
        bundle_name=src_bundle,
        confidence=0.95,
        source="guard",
        note=f"guard: return to {src_app} to copy first",
    )


def ensure_copy_prep_checklist_item(state: RunState, source_app: str) -> PlanStep:
    """Ensure a Manager-owned prep checklist item exists at front when copy prerequisite is unmet."""
    for idx, it in enumerate(state.steps_plan):
        if it.status not in {"done", "skipped"} and is_gesture_or_copy_item(it):
            if idx != 0:
                unfinished_front = next(
                    (i for i, x in enumerate(state.steps_plan) if x.status not in {"done", "skipped"}),
                    0,
                )
                if idx > unfinished_front:
                    state.steps_plan.pop(idx)
                    state.steps_plan.insert(unfinished_front, it)
            state.item_llm_owned.add(it.id)
            return it
    next_id = max((it.id for it in state.steps_plan), default=0) + 1
    prep_item = PlanStep(
        id=next_id,
        kind=StepKind.GESTURE,
        intent=f"在{source_app}中进入目标笔记并长按正文全选点击复制",
        executor="llm",
        tick_rule=None,
        step_budget=4,
    )
    insert_at = next(
        (i for i, x in enumerate(state.steps_plan) if x.status not in {"done", "skipped"}),
        len(state.steps_plan),
    )
    state.steps_plan.insert(insert_at, prep_item)
    state.item_llm_owned.add(prep_item.id)
    state.metrics["items_total"] = int(state.metrics.get("items_total", 0)) + 1
    return prep_item


def has_unfinished_copy_item(state: RunState) -> bool:
    return any(
        it.status not in {"done", "skipped"} and is_gesture_or_copy_item(it)
        for it in state.steps_plan
    )


def check_premature_copy_skip(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    screen: NormalizedScreen,
    action: AgentAction | None,
    accomplished: bool,
) -> tuple[bool, str, str, str]:
    """Return `(blocked, reason, source_app, source_bundle)` if premature skip/completion detected."""
    src = extract_copy_prerequisite_source(agent, state)
    if src is None or has_executed_copy_step(state.steps):
        return False, "", "", ""
    src_app, src_bundle = src
    if accomplished:
        return True, "premature_done_without_copy", src_app, src_bundle
    if action is not None and action.action == ActionType.OPEN_APP:
        target_b = str(action.bundle_name or "").strip()
        is_opening_source = bool(src_bundle and target_b == src_bundle)
        if not is_opening_source and target_b != (screen.foreground_bundle or ""):
            return True, f"premature_open_app:{target_b}", src_app, src_bundle
    return False, "", src_app, src_bundle
