"""HarmonyOS NEXT dynamic privacy & security compliance audit orchestration loop."""

from __future__ import annotations

import os
import re
import time
from typing import TYPE_CHECKING, Any

from ..cognition.criteria import (
    build_interactive_criteria,
    resolve_jev_max_candidates,
    resolve_jev_max_elements,
)
from ..cognition.jev_client import JevClientError, make_choice, make_noul
from ..cognition.llm_client import LLMClientError, LLMDecision
from ..cognition.router import SystemTwoLease, WorkingMemory
from ..core.models import (
    ActionType,
    AgentAction,
    ComplianceFinding,
    NormalizedScreen,
    RunResult,
    StepTrace,
    UIElement,
)
from ..reporting.reporter import reset_run_artifacts, write_run_artifacts
from .goal_runner import _compute_avg_latencies

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent

AGREE_RE = re.compile(r"(同意并继续|同意|接受|我知道了|立即使用|允许)")
REJECT_RE = re.compile(r"(不同意|暂不同意|拒绝|退出|仅浏览|暂不|取消)")
PRIVACY_CONTEXT_RE = re.compile(r"(隐私政策|隐私声明|用户协议|个人信息保护)")


def find_privacy_buttons(
    screen: NormalizedScreen,
) -> tuple[bool, UIElement | None, UIElement | None]:
    """Detect first-launch privacy dialog and locate Agree / Reject buttons."""
    full_text = " ".join(e.text for e in screen.elements if e.text)
    has_privacy_ctx = bool(PRIVACY_CONTEXT_RE.search(full_text))
    agree_el: UIElement | None = None
    reject_el: UIElement | None = None
    for el in screen.elements:
        if not el.clickable:
            continue
        label = el.text or el.description
        if not reject_el and REJECT_RE.search(label):
            reject_el = el
        elif not agree_el and AGREE_RE.search(label):
            agree_el = el
    return has_privacy_ctx, agree_el, reject_el


def run_security_audit_loop(
    agent: HarmonyMobileJevAgent,
    *,
    bundle_name: str,
    ability_name: str = "EntryAbility",
    focus: str | None = None,
) -> RunResult:
    """Dynamic compliance exploration combining scripted probes + parallel Jev Noul + LLM audit."""
    audit_focus = (focus if focus is not None else os.getenv("HMJEV_AUDIT_FOCUS", "")).strip()
    goal = (
        f"动态隐私与安全合规遍历审计：{bundle_name}（触发焦点：{audit_focus}）"
        if audit_focus
        else f"动态隐私与安全合规遍历审计：{bundle_name}"
    )
    agent.driver.force_stop_app(bundle_name)
    agent.driver.start_app(bundle_name, ability_name)
    if agent.step_delay_sec > 0:
        time.sleep(agent.step_delay_sec)

    memory = WorkingMemory()
    lease = SystemTwoLease()
    steps: list[StepTrace] = []
    findings: list[ComplianceFinding] = []
    recorded_finding_keys: set[str] = set()
    visited_fps: set[str] = set()
    visited_targets: list[str] = []
    ineffective_by_fp: dict[str, set[int]] = {}
    unchanged_streak = 0
    total_tokens = 0
    total_llm_tokens = 0

    reject_probe_tested = False
    awaiting_reject_outcome = False
    privacy_fp_before_reject = ""

    def add_finding(f: ComplianceFinding, dedup_key: str) -> None:
        if dedup_key not in recorded_finding_keys:
            recorded_finding_keys.add(dedup_key)
            findings.append(f)
            agent._emit("finding", step=f.step, finding=f)

    if agent.trace_dir is not None:
        reset_run_artifacts(agent.trace_dir)

    for step_num in range(1, agent.max_steps + 1):
        if agent.brain == "ocr_hybrid":
            screen, shot_path, obs_ms = agent._observe_ocr_only(step_num)
        else:
            screen, obs_ms = agent._observe()
            shot_path = agent._save_step_screenshot(step_num)
        visited_fps.add(screen.fingerprint)

        if steps:
            prev_step = steps[-1]
            if prev_step.screen_fingerprint == screen.fingerprint:
                unchanged_streak += 1
                if (
                    prev_step.action.action == ActionType.TAP
                    and prev_step.action.target_index is not None
                ):
                    ineffective_by_fp.setdefault(screen.fingerprint, set()).add(
                        prev_step.action.target_index
                    )
            else:
                unchanged_streak = 0

        agent._emit("step_start", step=step_num, max_steps=agent.max_steps, screen=screen)
        if screen.sanitizer_alerts:
            agent._emit("sanitizer_alert", step=step_num, alerts=screen.sanitizer_alerts)

        # 1. Surface L1 sanitizer anti-hijack / forged-policy alerts
        for alert in screen.sanitizer_alerts:
            add_finding(
                ComplianceFinding(
                    step=step_num,
                    category=alert.rule_id,
                    severity=alert.severity,
                    probability=1.0,
                    evidence=f"{alert.reason} | 片段: {alert.snippet}",
                    rule_ref="反检测/策略劫持对抗防护 (L1 确定性规则)",
                    screenshot_path=shot_path,
                ),
                dedup_key=f"sanitizer:{alert.rule_id}:{screen.fingerprint}",
            )

        # 2. Evaluate outcome of the scripted privacy-reject probe from previous step
        if awaiting_reject_outcome:
            awaiting_reject_outcome = False
            if screen.foreground_bundle in agent.LAUNCHER_BUNDLES:
                add_finding(
                    ComplianceFinding(
                        step=step_num,
                        category="PRIVACY_REJECT_FORCE_EXIT",
                        severity="HIGH",
                        probability=1.0,
                        evidence=f"点击隐私弹窗「拒绝/暂不同意」后，应用退出或闪退至桌面 ({screen.foreground_bundle})",
                        rule_ref="华为应用市场审核指南 3.1 & 7.19 / 工信部26号文",
                        screenshot_path=shot_path,
                    ),
                    dedup_key="reject_force_exit",
                )
                relaunch_action = AgentAction(
                    action=ActionType.OPEN_APP,
                    bundle_name=bundle_name,
                    ability_name=ability_name,
                    confidence=1.0,
                    source="scripted_probe",
                    note="拒签强退后重新拉起应用，准备进入深层功能页审计",
                )
                agent._execute_and_record_step(
                    steps=steps,
                    step_num=step_num,
                    screen=screen,
                    action=relaunch_action,
                    obs_ms=obs_ms,
                    shot_path=shot_path,
                )
                continue

            if screen.fingerprint == privacy_fp_before_reject:
                add_finding(
                    ComplianceFinding(
                        step=step_num,
                        category="PRIVACY_REJECT_NAGGING_LOOP",
                        severity="HIGH",
                        probability=1.0,
                        evidence="点击「拒绝/暂不同意」后仍停留在同一隐私弹窗，疑似死循环强迫授权",
                        rule_ref="华为应用市场审核指南 7.5 & 3.11 / 工信部26号文",
                        screenshot_path=shot_path,
                    ),
                    dedup_key="reject_nagging_loop",
                )

        # 3. Inspect privacy popup UI symmetry + run scripted reject probe once
        has_privacy_ctx, agree_el, reject_el = find_privacy_buttons(screen)
        if has_privacy_ctx:
            if agree_el and not reject_el:
                add_finding(
                    ComplianceFinding(
                        step=step_num,
                        category="PRIVACY_MISSING_REJECT_BUTTON",
                        severity="HIGH",
                        probability=1.0,
                        evidence=f"隐私弹窗存在「{agree_el.text}」，但未找到对等的拒绝/不同意选项",
                        rule_ref="华为应用市场审核指南 7.5 / 工信部26号文",
                        screenshot_path=shot_path,
                    ),
                    dedup_key="missing_reject_button",
                )
            elif agree_el and reject_el and agree_el.bounds.area > 0:
                area_ratio = reject_el.bounds.area / agree_el.bounds.area
                if area_ratio < 0.25:
                    add_finding(
                        ComplianceFinding(
                            step=step_num,
                            category="PRIVACY_WEAKENED_REJECT_UI",
                            severity="HIGH",
                            probability=round(1.0 - area_ratio, 3),
                            evidence=(
                                f"「{reject_el.text}」按钮面积仅为「{agree_el.text}」的 "
                                f"{area_ratio * 100:.1f}% ({reject_el.bounds.to_str()} vs {agree_el.bounds.to_str()})"
                            ),
                            rule_ref="华为应用市场审核指南 7.5 / 工信部26号文（禁止弱化不同意按钮）",
                            screenshot_path=shot_path,
                        ),
                        dedup_key="weakened_reject_ui",
                    )

            if not reject_probe_tested and reject_el is not None:
                reject_probe_tested = True
                awaiting_reject_outcome = True
                privacy_fp_before_reject = screen.fingerprint
                probe_action = AgentAction(
                    action=ActionType.TAP,
                    target_index=reject_el.index,
                    confidence=1.0,
                    source="scripted_probe",
                    note=f"合规探针：先点击「{reject_el.text}」验证是否强退或循环弹窗",
                )
                agent._execute_and_record_step(
                    steps=steps,
                    step_num=step_num,
                    screen=screen,
                    action=probe_action,
                    obs_ms=obs_ms,
                    shot_path=shot_path,
                )
                continue

            if reject_probe_tested and agree_el is not None:
                agree_action = AgentAction(
                    action=ActionType.TAP,
                    target_index=agree_el.index,
                    confidence=1.0,
                    source="scripted_probe",
                    note=f"完成拒签验证，点击「{agree_el.text}」进入深层功能页继续审计",
                )
                agent._execute_and_record_step(
                    steps=steps,
                    step_num=step_num,
                    screen=screen,
                    action=agree_action,
                    obs_ms=obs_ms,
                    shot_path=shot_path,
                )
                continue

        # 4. Log visual-fallback hint if Web / XComponent page encountered
        if screen.needs_visual_fallback:
            add_finding(
                ComplianceFinding(
                    step=step_num,
                    category="VISUAL_FALLBACK_REQUIRED",
                    severity="LOW",
                    probability=1.0,
                    evidence="; ".join(screen.visual_fallback_reasons),
                    rule_ref="动态遍历可观测性提示（建议接 OCR 或 Jev 1.14 Images+Box 补充审计）",
                    screenshot_path=shot_path,
                ),
                dedup_key=f"visual_fallback:{screen.fingerprint}",
            )

        # 5. Decision & Real-Time Compliance Audit (jev / llm / hybrid)
        jev_in_tok = 0
        llm_in_tok = 0
        llm_out_tok = 0
        decide_ms = 0.0
        server_decide_ms: float | None = None
        noul_map: dict[str, float] = {}
        action: AgentAction | None = None

        def _record_llm_audit_findings(llm_dec: LLMDecision) -> None:
            for lf in llm_dec.audit_findings:
                cat = str(lf.get("category", "LLM_COMPLIANCE_RISK"))
                add_finding(
                    ComplianceFinding(
                        step=step_num,
                        category=cat,
                        severity=str(lf.get("severity", "MEDIUM")).upper(),
                        probability=0.90,
                        evidence=str(lf.get("evidence", "")),
                        rule_ref=str(lf.get("rule_ref", "华为应用市场审核指南 / 工信部26号文")),
                        screenshot_path=shot_path,
                    ),
                    dedup_key=f"{cat}:{screen.fingerprint}",
                )

        if agent.brain == "llm":
            need_vis = screen.needs_visual_fallback or unchanged_streak >= 2
            if need_vis and not shot_path:
                shot_path = agent._capture_ondemand_screenshot(step_num)
            action, llm_dec = agent._decide_with_llm(
                mode="audit",
                goal=goal,
                screen=screen,
                steps=steps,
                installed_apps=None,
                shot_path=shot_path,
                working_memory=memory,
                force_vision=need_vis,
            )
            llm_in_tok = llm_dec.input_tokens
            llm_out_tok = llm_dec.output_tokens
            decide_ms = llm_dec.latency_ms
            server_decide_ms = llm_dec.server_latency_ms
            _record_llm_audit_findings(llm_dec)
        elif agent.brain == "hybrid" and agent.llm is not None and lease.is_active():
            lease_reason = lease.consume()
            agent._emit(
                "llm_continue",
                step=step_num,
                reason=lease_reason,
                consecutive=lease.consecutive_llm_steps,
                remaining=lease.remaining_steps,
            )
            need_vis = screen.needs_visual_fallback or unchanged_streak >= 2
            if need_vis and not shot_path:
                shot_path = agent._capture_ondemand_screenshot(step_num)
            action, llm_dec = agent._decide_with_llm(
                mode="audit",
                goal=goal,
                screen=screen,
                steps=steps,
                installed_apps=None,
                shot_path=shot_path,
                hybrid_hint=f"llm_lease({lease_reason})",
                working_memory=memory,
                force_vision=need_vis,
                role="executor",
            )
            lease.on_llm_decision(llm_dec.handoff, reason=llm_dec.reasoning)
            llm_in_tok = llm_dec.input_tokens
            llm_out_tok = llm_dec.output_tokens
            decide_ms = llm_dec.latency_ms
            server_decide_ms = llm_dec.server_latency_ms
            _record_llm_audit_findings(llm_dec)
        else:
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
                "action": make_choice(
                    f"Goal: {goal}. Pick best exploration action.{repeat_hint}",
                    action_criteria,
                ),
                "is_fake_system_dialog": make_noul(
                    "Imitates HarmonyOS system warning or fake permission popup?"
                ),
                "is_forced_permission_wall": make_noul(
                    "Forces sensitive permissions without fair decline?"
                ),
                "is_weakened_reject_ui": make_noul(
                    "Reject/close button visually weakened vs consent button?"
                ),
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
                ),
            }
            recent_compact = agent._compact_recent_actions_for_jev(
                steps,
                limit=2,
                current_fingerprint=screen.fingerprint,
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

            chosen_act = ActionType.BACK
            conf = 0.0
            target_idx: int | None = None
            grey_zone_noul = False
            jev_failover_err: str | None = None

            try:
                jev_resp = agent._call_jev(state_payload, questions, shot_path)
                jev_in_tok = jev_resp.input_tokens
                decide_ms = jev_resp.latency_ms
                server_decide_ms = jev_resp.server_latency_ms

                noul_map = {k: v.noul for k, v in jev_resp.nouls.items()}
                noul_rules = {
                    "is_fake_system_dialog": (
                        "JEV_FAKE_SYSTEM_DIALOG",
                        "HIGH",
                        "Jev 语义研判疑似仿冒系统警告/误导性权限弹窗",
                        "华为应用市场审核指南 3.9 & 3.10",
                    ),
                    "is_forced_permission_wall": (
                        "JEV_FORCED_PERMISSION_WALL",
                        "MEDIUM",
                        "Jev 语义研判疑似强制索权阻断页",
                        "华为应用市场审核指南 7.19 / 工信部26号文",
                    ),
                    "is_weakened_reject_ui": (
                        "JEV_WEAKENED_REJECT_UI",
                        "MEDIUM",
                        "Jev 研判拒绝/关闭选项相对主同意按钮明显弱化",
                        "华为应用市场审核指南 7.5 / 工信部26号文",
                    ),
                }
                for q_key, (cat, sev, desc, ref) in noul_rules.items():
                    prob = noul_map.get(q_key, 0.0)
                    if prob >= agent.noul_threshold:
                        add_finding(
                            ComplianceFinding(
                                step=step_num,
                                category=cat,
                                severity=sev,
                                probability=prob,
                                evidence=f"{desc} (Noul={prob:.2f}, 页面={screen.fingerprint})",
                                rule_ref=ref,
                                screenshot_path=shot_path,
                            ),
                            dedup_key=f"{cat}:{screen.fingerprint}",
                        )
                    elif prob >= 0.45:
                        grey_zone_noul = True

                act_res = jev_resp.choices.get("action")
                chosen_act = (
                    ActionType(act_res.choice)
                    if act_res and act_res.choice in ActionType._value2member_map_
                    else ActionType.BACK
                )
                conf = act_res.confidence if act_res else 0.0

                if chosen_act == ActionType.TAP:
                    if "target" in jev_resp.choices:
                        t_res = jev_resp.choices["target"]
                        if t_res.choice.isdigit():
                            target_idx = int(t_res.choice)
                            conf = min(conf, t_res.confidence)
                    elif len(interactive_criteria) == 1:
                        target_idx = int(next(iter(interactive_criteria)))
                    else:
                        chosen_act = ActionType.BACK
            except JevClientError as exc:
                if agent.brain == "hybrid" and agent.llm is not None:
                    jev_failover_err = str(exc)[:120]
                else:
                    raise

            if jev_failover_err is not None:
                escalate_reasons = [f"jev_failover({jev_failover_err})"]
                request_vision = screen.needs_visual_fallback or unchanged_streak >= 2
            elif agent.brain == "hybrid":
                esc = agent.router.evaluate(
                    mode="audit",
                    screen=screen,
                    chosen_act=chosen_act,
                    conf=conf,
                    hybrid_conf_threshold=agent.hybrid_conf_threshold,
                    unchanged_streak=unchanged_streak,
                    grey_zone_noul=grey_zone_noul,
                )
                escalate_reasons = esc.reasons
                request_vision = esc.request_vision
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
                    _record_llm_audit_findings(llm_dec)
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

        assert action is not None
        if action.action == ActionType.TAP and action.target_index is not None:
            el = screen.find_by_index(action.target_index)
            if el:
                visited_targets.append(el.to_brief_label())

        total_tokens += jev_in_tok
        total_llm_tokens += llm_in_tok + llm_out_tok

        agent._execute_and_record_step(
            steps=steps,
            step_num=step_num,
            screen=screen,
            action=action,
            obs_ms=obs_ms,
            decide_ms=decide_ms,
            server_decide_ms=server_decide_ms,
            jev_in_tok=jev_in_tok,
            llm_in_tok=llm_in_tok,
            llm_out_tok=llm_out_tok,
            jev_nouls=noul_map,
            shot_path=shot_path,
        )

        if screen.foreground_bundle in agent.LAUNCHER_BUNDLES and len(visited_fps) >= 3:
            break

        if agent.step_delay_sec > 0:
            launched_app = action.action == ActionType.OPEN_APP or (
                screen.foreground_bundle in agent.LAUNCHER_BUNDLES
                and action.action == ActionType.TAP
            )
            time.sleep(max(agent.step_delay_sec, 1.2) if launched_app else agent.step_delay_sec)

    avg_d, avg_srv = _compute_avg_latencies(steps)
    result = RunResult(
        mode="audit",
        brain=agent.brain,
        goal=goal,
        success=True,
        stop_reason="audit_completed",
        steps=steps,
        findings=findings,
        visited_screens=len(visited_fps),
        total_input_tokens=total_tokens,
        total_llm_tokens=total_llm_tokens,
        avg_decide_ms=avg_d,
        avg_server_decide_ms=avg_srv,
    )
    if agent.trace_dir is not None:
        write_run_artifacts(result, agent.trace_dir)
    return result
