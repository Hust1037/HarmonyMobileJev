"""Jev compliance audit decision step (parallel Noul checks + router escalation)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..cognition.criteria import (
    build_interactive_criteria,
    resolve_jev_max_candidates,
    resolve_jev_max_elements,
)
from ..cognition.jev_client import JevClientError, make_choice, make_noul
from ..cognition.llm_client import LLMClientError
from ..cognition.router import SystemTwoLease, WorkingMemory
from ..core.models import ActionType, AgentAction, NormalizedScreen, StepTrace
from .audit_probes import (
    find_privacy_buttons,
    record_llm_audit_findings,
    record_noul_findings,
)
from .jev_ranking import evaluate_jev_confidence_gate

if TYPE_CHECKING:
    from ..execution.guard import NavigationGuard
    from .agent import HarmonyMobileJevAgent


def decide_audit_jev_step(
    agent: HarmonyMobileJevAgent,
    *,
    goal: str,
    audit_focus: str,
    screen: NormalizedScreen,
    steps: list[StepTrace],
    visited_targets: list[str],
    ineffective_by_fp: dict[str, set[int]],
    memory: WorkingMemory,
    lease: SystemTwoLease,
    unchanged_streak: int,
    step_num: int,
    shot_path: str | None,
    add_finding: Any,
    nav_guard: NavigationGuard | None = None,
) -> tuple[AgentAction, int, int, int, float, float | None, dict[str, float]]:
    assert agent.jev is not None
    excluded_idxs = ineffective_by_fp.get(screen.fingerprint, set())
    audit_max_items = resolve_jev_max_candidates(default=11)
    audit_max_elements = resolve_jev_max_elements(default=14)
    criteria_goal = (
        f"隐私 安全 权限 账号 通知 设置 {audit_focus}".strip()
        if audit_focus
        else "隐私 安全 权限 账号 通知 设置"
    )
    interactive_criteria = build_interactive_criteria(
        screen,
        max_items=audit_max_items,
        goal=criteria_goal,
        visited_targets=visited_targets,
        excluded_indices=excluded_idxs,
        compact=True,
    )
    warning = agent._unchanged_screen_warning(steps, screen)
    repeat_hint = " Avoid repeat." if warning else ""
    action_criteria = {
        ActionType.TAP.value: "Tap unvisited privacy/settings item",
        ActionType.SCROLL_DOWN.value: "Scroll down",
        ActionType.BACK.value: "Go back",
    }
    if not interactive_criteria:
        action_criteria.pop(ActionType.TAP.value, None)
    questions: dict[str, dict[str, Any]] = {
        "action": make_choice(f"Goal: {goal}. Pick best exploration action.{repeat_hint}", action_criteria),
        "is_fake_system_dialog": make_noul("Imitates HarmonyOS system warning or fake permission popup?"),
        "is_forced_permission_wall": make_noul("Forces sensitive permissions without fair decline?"),
        "is_weakened_reject_ui": make_noul("Reject/close button visually weakened vs consent button?"),
    }
    if len(interactive_criteria) >= 2:
        questions["target"] = make_choice(
            f"Goal: {goal}. Pick unvisited privacy/settings element index.{repeat_hint}",
            interactive_criteria,
        )

    prio_indices = {int(k) for k in interactive_criteria if k.isdigit()}
    state_payload: dict[str, Any] = {
        "goal": goal[:96],
        "screen": screen.to_jev_state(
            max_elements=audit_max_elements,
            max_text_len=24 if audit_max_elements > 20 else 18,
            priority_indices=prio_indices,
            exclude_indices=excluded_idxs or None,
        ),
    }
    recent_compact = agent._compact_recent_actions_for_jev(
        steps, limit=2, current_fingerprint=screen.fingerprint
    )
    if recent_compact:
        state_payload["recent_actions"] = recent_compact
    mem_for_jev = memory.summary_for_jev()
    if mem_for_jev:
        state_payload["working_memory"] = mem_for_jev
    if warning:
        state_payload["last_action_warning"] = warning
    _, agree_btn, reject_btn = find_privacy_buttons(screen)
    if agree_btn and reject_btn:
        ratio = round(reject_btn.bounds.area / max(1, agree_btn.bounds.area), 3)
        state_payload["privacy_button_geometry"] = (
            f"agree({agree_btn.text or agree_btn.description})={agree_btn.bounds.width}x{agree_btn.bounds.height}, "
            f"reject({reject_btn.text or reject_btn.description})={reject_btn.bounds.width}x{reject_btn.bounds.height}, "
            f"reject_to_agree_area_ratio={ratio}"
        )

    jev_in_tok = llm_in_tok = llm_out_tok = 0
    decide_ms = 0.0
    server_decide_ms: float | None = None
    noul_map: dict[str, float] = {}
    chosen_act = ActionType.BACK
    conf = 0.0
    act_conf = 0.0
    act_probs: dict[str, float] = {}
    target_idx: int | None = None
    target_conf: float | None = None
    target_probs: dict[str, float] = {}
    target_invalid = False
    grey_zone_noul = False
    jev_failover_err: str | None = None

    try:
        jev_resp = agent._call_jev(state_payload, questions, shot_path)
        jev_in_tok = jev_resp.input_tokens
        decide_ms = jev_resp.latency_ms
        server_decide_ms = jev_resp.server_latency_ms
        noul_map = {k: v.noul for k, v in jev_resp.nouls.items()}
        grey_zone_noul = record_noul_findings(
            noul_map,
            threshold=agent.noul_threshold,
            step_num=step_num,
            screen_fingerprint=screen.fingerprint,
            shot_path=shot_path,
            add_finding=add_finding,
        )
        act_res = jev_resp.choices.get("action")
        chosen_act = (
            ActionType(act_res.choice)
            if act_res and act_res.choice in ActionType._value2member_map_
            else ActionType.BACK
        )
        act_conf = float(act_res.confidence) if act_res else 0.0
        act_probs = dict(act_res.probabilities or {}) if act_res else {}
        conf = act_conf
        if chosen_act == ActionType.TAP:
            if "target" in jev_resp.choices:
                t_res = jev_resp.choices["target"]
                if t_res.choice.isdigit():
                    target_idx = int(t_res.choice)
                    target_conf = float(t_res.confidence)
                    target_probs = dict(t_res.probabilities or {})
                    conf = min(conf, target_conf)
                else:
                    target_invalid = True
                    chosen_act = ActionType.SCROLL_DOWN
            elif len(interactive_criteria) == 1:
                target_idx = int(next(iter(interactive_criteria)))
            else:
                target_invalid = True
                chosen_act = ActionType.SCROLL_DOWN
    except JevClientError as exc:
        if agent.brain == "hybrid" and agent.llm is not None:
            jev_failover_err = str(exc)[:120]
        else:
            raise

    if jev_failover_err is not None:
        escalate_reasons = [f"jev_failover({jev_failover_err})"]
        request_vision = screen.needs_visual_fallback or unchanged_streak >= 2
    elif agent.brain == "hybrid":
        needs_target = chosen_act in {ActionType.TAP, ActionType.LONG_PRESS, ActionType.TYPE_TEXT}
        picked_el = screen.find_by_index(target_idx) if (needs_target and target_idx is not None) else None
        gate_abstain, _, _ = evaluate_jev_confidence_gate(
            chosen_act=chosen_act.value,
            act_conf=act_conf,
            action_probs=act_probs,
            target_conf=(target_conf if needs_target else None),
            target_probs=(target_probs if needs_target else {}),
            target_count=(len(interactive_criteria) if needs_target else 0),
            picked_element=picked_el,
            dense_grid_cells=0,
            base_thresh=agent.hybrid_conf_threshold,
        )
        allow_escape = (not nav_guard.is_at_app_root(screen)) if nav_guard is not None else None
        esc = agent.router.evaluate(
            mode="audit",
            screen=screen,
            chosen_act=chosen_act,
            conf=conf,
            hybrid_conf_threshold=agent.hybrid_conf_threshold,
            unchanged_streak=unchanged_streak,
            grey_zone_noul=grey_zone_noul,
            jev_blocked=(gate_abstain is not None),
            target_invalid=target_invalid,
            allow_escape=allow_escape,
        )
        escalate_reasons = esc.reasons
        request_vision = esc.request_vision or (gate_abstain is not None)
    else:
        escalate_reasons = []
        request_vision = False

    if escalate_reasons and agent.llm is not None:
        agent._emit(
            "escalating",
            step=step_num,
            reasons=escalate_reasons,
            jev_action=chosen_act.value,
            jev_conf=conf,
        )
        if request_vision and not shot_path:
            shot_path = agent._capture_ondemand_screenshot(step_num)
        try:
            action, llm_dec = agent._decide_with_llm(
                mode="audit",
                goal=goal,
                screen=screen,
                steps=steps,
                installed_apps=None,
                shot_path=shot_path,
                hybrid_hint=",".join(escalate_reasons),
                working_memory=memory,
                force_vision=request_vision,
                role="executor",
            )
            lease.consecutive_llm_steps = 1
            lease.on_llm_decision(llm_dec.handoff, reason=llm_dec.reasoning)
            llm_in_tok = llm_dec.input_tokens
            llm_out_tok = llm_dec.output_tokens
            decide_ms += llm_dec.latency_ms
            if llm_dec.server_latency_ms is not None:
                server_decide_ms = (server_decide_ms or 0.0) + llm_dec.server_latency_ms
            record_llm_audit_findings(
                llm_dec,
                step_num=step_num,
                screen_fingerprint=screen.fingerprint,
                shot_path=shot_path,
                add_finding=add_finding,
            )
        except LLMClientError as llm_err:
            if jev_failover_err is not None:
                raise
            lease.on_jev_step()
            action = AgentAction(
                action=chosen_act,
                target_index=target_idx,
                confidence=conf,
                source="jev",
                note=f"[llm_fallback_failed: {str(llm_err)[:80]}]",
            )
    else:
        lease.on_jev_step()
        action = AgentAction(
            action=chosen_act,
            target_index=target_idx,
            confidence=conf,
            source="jev",
        )
    return action, jev_in_tok, llm_in_tok, llm_out_tok, decide_ms, server_decide_ms, noul_map
