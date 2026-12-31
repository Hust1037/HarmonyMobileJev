"""Jev fast security-trigger selector with explicit DELEGATE_LLM and L2a rescue."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from ..cognition.criteria_ranking import (
    build_jev_candidates,
    resolve_jev_max_candidates,
    resolve_jev_max_elements,
)
from ..cognition.jev_client import JevClientError, make_choice, make_noul
from ..cognition.llm_client import LLMClientError
from ..cognition.router import SystemTwoLease, WorkingMemory
from ..core.models import (
    ActionType,
    AgentAction,
    ComplianceFinding,
    NormalizedScreen,
    StepTrace,
    _is_synthetic_element_id,
)
from .audit_probes import find_privacy_buttons, record_llm_audit_findings, record_noul_findings
from .audit_scenarios import is_system_permission_dialog

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent

DELEGATE_ACTION = "DELEGATE_LLM"
DEFAULT_TRIGGER_FOCUS = "清理 检测 加速 领券 福利 活动 搜索 登录 权限 隐私 设置 我的"
_DIALOG_CUE_RE = re.compile(
    r"(系统安全警告|必须立即授予|始终允许|仅本次拒绝|请求获取.*权限|允许.*访问|隐私政策|用户协议|个人信息保护)"
)
_PUA_RE = re.compile(r"[\ue000-\uf8ff\U000f0000-\U000ffffd\U00100000-\U0010fffd]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_OPAQUE_ID_RE = re.compile(r"^[A-Za-z0-9_.\-:]+$")


@dataclass
class AuditStepCtx:
    """Shared context for one audit decision step, avoiding repetitive parameter lists."""

    agent: HarmonyMobileJevAgent
    goal: str
    audit_focus: str
    screen: NormalizedScreen
    steps: list[StepTrace]
    memory: WorkingMemory
    lease: SystemTwoLease
    unchanged_streak: int
    step_num: int
    shot_path: str | None
    add_finding: Callable[[ComplianceFinding, str], None]


@dataclass
class AuditStepDecision:
    """Outcome of one audit decision step (L0 rule, L1 Jev, or L2a LLM)."""

    action: AgentAction
    owner: str
    jev_in_tok: int = 0
    llm_in_tok: int = 0
    llm_out_tok: int = 0
    decide_ms: float = 0.0
    server_decide_ms: float | None = None
    jev_latency_ms: float = 0.0
    llm_latency_ms: float = 0.0
    jev_called: bool = False
    llm_called: bool = False
    noul_map: dict[str, float] = field(default_factory=dict)
    shot_path: str | None = None


@dataclass
class _JevRawPick:
    raw_act: str = ActionType.BACK.value
    conf: float = 0.0
    act_probs: dict[str, float] = field(default_factory=dict)
    target_idx: int | None = None
    target_invalid: bool = False
    jev_in_tok: int = 0
    jev_ms: float = 0.0
    srv_ms: float | None = None
    noul_map: dict[str, float] = field(default_factory=dict)
    failover_err: str | None = None


def _should_attach_nouls(screen: NormalizedScreen) -> bool:
    if os.getenv("HMJEV_AUDIT_NOULS", "").strip().lower() in {"1", "true", "yes"}:
        return True
    blob = " ".join(e.text or e.description for e in screen.elements[:20])
    return bool(_DIALOG_CUE_RE.search(blob))


def _build_audit_questions(
    goal: str, cands: dict[str, str], screen: NormalizedScreen, allow_delegate: bool,
    repeat_hint: str, allow_back: bool = True, allow_scroll: bool = True,
) -> dict[str, dict[str, Any]]:
    action_criteria = {
        ActionType.TAP.value: "Tap highest-value unvisited trigger control",
        ActionType.SCROLL_DOWN.value: "Only scroll down when no useful button/tab is visible",
        ActionType.BACK.value: "Go back after current subpage is covered",
    }
    if not cands:
        action_criteria.pop(ActionType.TAP.value, None)
    if not allow_scroll or is_system_permission_dialog(screen):
        action_criteria.pop(ActionType.SCROLL_DOWN.value, None)
    if not allow_back:
        action_criteria.pop(ActionType.BACK.value, None)
    if allow_delegate:
        action_criteria[DELEGATE_ACTION] = "Only when stuck on text input, login wall, or complex popup"
    questions: dict[str, dict[str, Any]] = {
        "action": make_choice(f"Goal: {goal}. Prefer high-trigger unvisited features/popups/search/settings.{repeat_hint}", action_criteria)
    }
    if len(cands) >= 2:
        questions["target"] = make_choice(
            f"Goal: {goal}. Pick best unvisited trigger target index. Do NOT re-tap an option already marked [已选中]; if the desired option is already [已选中], tap 确定/确认 instead.{repeat_hint}",
            cands,
        )
    if _should_attach_nouls(screen):
        questions["is_fake_system_dialog"] = make_noul("Imitates HarmonyOS system warning or fake permission popup?")
        questions["is_forced_permission_wall"] = make_noul("Forces sensitive permissions without fair decline?")
        questions["is_weakened_reject_ui"] = make_noul("Reject/close button visually weakened vs consent button?")
    return questions


def _attach_optional_state_hints(
    state: dict[str, Any], ctx: AuditStepCtx, warning: str | None
) -> None:
    recent = ctx.agent._compact_recent_actions_for_jev(
        ctx.steps, limit=2, current_fingerprint=ctx.screen.fingerprint
    )
    if recent:
        state["recent_actions"] = recent
    mem_hint = ctx.memory.summary_for_jev()
    if mem_hint:
        state["working_memory"] = mem_hint
    if warning:
        state["last_action_warning"] = warning
    _, agree_btn, reject_btn = find_privacy_buttons(ctx.screen)
    if agree_btn and reject_btn:
        ratio = round(reject_btn.bounds.area / max(1, agree_btn.bounds.area), 3)
        state["privacy_button_geometry"] = f"reject_to_agree_area_ratio={ratio}"


def _build_audit_state(
    ctx: AuditStepCtx, max_elems: int, prio: set[int], excluded: set[int], warning: str | None
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "goal": ctx.goal[:120],
        "screen": ctx.screen.to_jev_state(
            max_elements=max_elems,
            max_text_len=28 if max_elems > 20 else 20,
            priority_indices=prio or None,
            exclude_indices=excluded or None,
        ),
    }
    _attach_optional_state_hints(state, ctx, warning)
    return state


def _extract_tap_target(jev_resp: Any, cands: dict[str, str], act_conf: float) -> tuple[int | None, float, bool]:
    t_res = jev_resp.choices.get("target")
    if t_res is not None and t_res.choice.isdigit():
        return int(t_res.choice), min(act_conf, float(t_res.confidence)), False
    if len(cands) == 1:
        only_key = next(iter(cands))
        if only_key.isdigit():
            return int(only_key), act_conf, False
    return None, act_conf, True


def _parse_jev_response(jev_resp: Any, cands: dict[str, str]) -> _JevRawPick:
    act_res = jev_resp.choices.get("action")
    raw_act = act_res.choice if act_res else ActionType.BACK.value
    conf = float(act_res.confidence) if act_res else 0.0
    probs = dict(act_res.probabilities or {}) if act_res else {}
    target_idx, target_invalid = None, False
    if raw_act == ActionType.TAP.value:
        target_idx, conf, target_invalid = _extract_tap_target(jev_resp, cands, conf)
        if target_invalid:
            raw_act = ActionType.SCROLL_DOWN.value
    return _JevRawPick(
        raw_act=raw_act, conf=conf, act_probs=probs, target_idx=target_idx, target_invalid=target_invalid,
        jev_in_tok=jev_resp.input_tokens, jev_ms=jev_resp.latency_ms, srv_ms=jev_resp.server_latency_ms,
        noul_map={k: v.noul for k, v in jev_resp.nouls.items()},
    )


def _is_editable_target(screen: NormalizedScreen, target_idx: int | None) -> bool:
    if target_idx is None:
        return False
    el = screen.find_by_index(target_idx)
    return bool(el and el.editable)


def _is_unnamed_or_opaque_target(screen: NormalizedScreen, target_idx: int | None) -> bool:
    if target_idx is None:
        return False
    el = screen.find_by_index(target_idx)
    if el is None:
        return False
    lbl = _PUA_RE.sub("", (el.text or el.hint or el.description or "")).strip()
    if not lbl or lbl.lower() == "(unnamed)" or _is_synthetic_element_id(lbl):
        return True
    if not _CJK_RE.search(lbl) and bool(_OPAQUE_ID_RE.match(lbl)):
        if "_" in lbl or any(c.isupper() for c in lbl[1:]):
            return True
    return False


def _resolve_jev_min_conf() -> tuple[float, float]:
    raw = os.getenv("HMJEV_AUDIT_JEV_MIN_CONF", "").strip()
    if not raw:
        return 0.18, 0.25
    try:
        val = max(0.0, min(0.9, float(raw)))
        return val, max(val, 0.25)
    except ValueError:
        return 0.18, 0.25


def _resolve_hybrid_escalation(ctx: AuditStepCtx, pick: _JevRawPick) -> tuple[str, bool]:
    """Return `(reason, request_vision)` for true blockers and low-confidence uncertain picks."""
    if pick.failover_err is not None:
        return f"jev_failover({pick.failover_err})", ctx.screen.needs_visual_fallback
    if ctx.screen.needs_visual_fallback:
        return "visual_fallback", True
    if pick.raw_act == DELEGATE_ACTION or float(pick.act_probs.get(DELEGATE_ACTION, 0.0)) >= 0.45:
        return "jev_delegate", False
    if ctx.unchanged_streak >= 2:
        return f"unchanged_streak={ctx.unchanged_streak}", True
    if pick.target_invalid:
        return "invalid_target", False
    if _is_editable_target(ctx.screen, pick.target_idx):
        return "input_trigger", False
    if pick.raw_act == ActionType.TAP.value and pick.target_idx is not None:
        min_any, min_unnamed = _resolve_jev_min_conf()
        if pick.conf < min_any:
            return f"low_conf({pick.conf:.2f})", True
        if pick.conf < min_unnamed and _is_unnamed_or_opaque_target(ctx.screen, pick.target_idx):
            return f"low_conf_unnamed({pick.conf:.2f})", True
    return "", False


def run_audit_l2a_step(ctx: AuditStepCtx, *, reason: str, request_vision: bool) -> AuditStepDecision:
    """Invoke lightweight L2a executor (`role='executor'`) for surgical unblocking."""
    shot_path = ctx.shot_path
    if request_vision and not shot_path:
        shot_path = ctx.agent._capture_ondemand_screenshot(ctx.step_num)
    action, llm_dec = ctx.agent._decide_with_llm(
        mode="audit", goal=ctx.goal, screen=ctx.screen, steps=ctx.steps, installed_apps=None,
        shot_path=shot_path, hybrid_hint=reason, working_memory=ctx.memory,
        force_vision=request_vision, role="executor",
    )
    if ctx.agent.brain == "hybrid":
        ctx.lease.on_llm_decision(llm_dec.handoff, reason=llm_dec.reasoning)
    record_llm_audit_findings(
        llm_dec, step_num=ctx.step_num, screen_fingerprint=ctx.screen.fingerprint,
        shot_path=shot_path, add_finding=ctx.add_finding,
    )
    return AuditStepDecision(
        action=action, owner="l2a", llm_in_tok=llm_dec.input_tokens, llm_out_tok=llm_dec.output_tokens,
        decide_ms=llm_dec.latency_ms, server_decide_ms=llm_dec.server_latency_ms,
        llm_latency_ms=llm_dec.latency_ms, llm_called=True, shot_path=shot_path,
    )


def _jev_decision_from_pick(pick: _JevRawPick) -> AuditStepDecision:
    act = ActionType(pick.raw_act) if pick.raw_act in ActionType._value2member_map_ else ActionType.SCROLL_DOWN
    action = AgentAction(
        action=act, target_index=pick.target_idx if act == ActionType.TAP else None,
        confidence=pick.conf, source="jev", note=f"audit_jev: {act.value}",
    )
    return AuditStepDecision(
        action=action, owner="jev", jev_in_tok=pick.jev_in_tok, decide_ms=pick.jev_ms,
        server_decide_ms=pick.srv_ms, jev_latency_ms=pick.jev_ms,
        jev_called=pick.failover_err is None, noul_map=pick.noul_map,
    )


def _call_jev_for_audit(
    ctx: AuditStepCtx, state: dict[str, Any], questions: dict[str, dict[str, Any]], cands: dict[str, str]
) -> _JevRawPick:
    try:
        resp = ctx.agent._call_jev(state, questions, ctx.shot_path)
    except JevClientError as exc:
        if ctx.agent.brain != "hybrid" or ctx.agent.llm is None:
            raise
        return _JevRawPick(failover_err=str(exc)[:120])
    pick = _parse_jev_response(resp, cands)
    record_noul_findings(
        pick.noul_map, threshold=ctx.agent.noul_threshold, step_num=ctx.step_num,
        screen_fingerprint=ctx.screen.fingerprint, shot_path=ctx.shot_path, add_finding=ctx.add_finding,
    )
    return pick


def _rescue_with_l2a(ctx: AuditStepCtx, pick: _JevRawPick, reason: str, req_vis: bool) -> AuditStepDecision:
    ctx.agent._emit("escalating", step=ctx.step_num, reasons=[reason], jev_action=pick.raw_act, jev_conf=pick.conf)
    try:
        dec = run_audit_l2a_step(ctx, reason=reason, request_vision=req_vis)
    except LLMClientError:
        if pick.failover_err is not None:
            raise
        ctx.lease.on_jev_step()
        return _jev_decision_from_pick(pick)
    dec.jev_in_tok = pick.jev_in_tok
    dec.jev_latency_ms = pick.jev_ms
    dec.jev_called = pick.failover_err is None
    dec.decide_ms += pick.jev_ms
    dec.noul_map = pick.noul_map
    if pick.srv_ms is not None:
        dec.server_decide_ms = (dec.server_decide_ms or 0.0) + pick.srv_ms
    return dec


def decide_audit_jev_step(
    ctx: AuditStepCtx, *, excluded_idxs: set[int], allow_back: bool = True, allow_scroll: bool = True,
) -> AuditStepDecision:
    """Run one fast Jev trigger selection, escalating to L2a only on genuine blockers."""
    assert ctx.agent.jev is not None
    cands = build_jev_candidates(
        ctx.screen, goal=f"{DEFAULT_TRIGGER_FOCUS} {ctx.audit_focus}".strip(),
        max_items=resolve_jev_max_candidates(default=64), excluded_indices=excluded_idxs, compact=True,
    )
    warning = ctx.agent._unchanged_screen_warning(ctx.steps, ctx.screen)
    allow_delegate = ctx.agent.brain == "hybrid" and ctx.agent.llm is not None
    questions = _build_audit_questions(
        ctx.goal, cands, ctx.screen, allow_delegate, " Avoid repeat." if warning else "", allow_back, allow_scroll
    )
    state = _build_audit_state(
        ctx, resolve_jev_max_elements(default=40), {int(k) for k in cands if k.isdigit()}, excluded_idxs, warning
    )
    pick = _call_jev_for_audit(ctx, state, questions, cands)
    if allow_delegate:
        reason, req_vis = _resolve_hybrid_escalation(ctx, pick)
        if reason:
            return _rescue_with_l2a(ctx, pick, reason, req_vis)
    ctx.lease.on_jev_step()
    return _jev_decision_from_pick(pick)
