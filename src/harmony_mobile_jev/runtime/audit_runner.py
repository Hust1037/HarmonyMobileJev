"""HarmonyOS NEXT dynamic privacy & security compliance audit orchestration loop."""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, Any

from ..cognition.router import SystemTwoLease, WorkingMemory
from ..core.models import ActionType, AgentAction, ComplianceFinding, RunResult, StepTrace
from ..execution.guard import NavigationGuard
from ..reporting.reporter import reset_run_artifacts, write_run_artifacts
from .audit_jev import decide_audit_jev_step
from .audit_probes import (
    AGREE_RE,
    PRIVACY_CONTEXT_RE,
    REJECT_RE,
    evaluate_reject_probe_outcome,
    find_privacy_buttons,
    record_llm_audit_findings,
    run_privacy_popup_probe,
)
from .loop_common import compute_avg_latencies, compute_timing_breakdown

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent


def run_security_audit_loop(
    agent: HarmonyMobileJevAgent,
    *,
    bundle_name: str,
    ability_name: str = "EntryAbility",
    focus: str | None = None,
) -> RunResult:
    """Dynamic compliance exploration combining scripted probes + parallel Jev Noul + LLM audit."""
    t_audit0 = time.perf_counter()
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
    init_ms = (time.perf_counter() - t_audit0) * 1000.0

    memory = WorkingMemory()
    lease = SystemTwoLease()
    nav_guard = NavigationGuard(launcher_bundles=agent.LAUNCHER_BUNDLES)
    steps: list[StepTrace] = []
    findings: list[ComplianceFinding] = []
    recorded_finding_keys: set[str] = set()
    visited_fps: set[str] = set()
    visited_targets: list[str] = []
    ineffective_by_fp: dict[str, set[int]] = {}
    unchanged_streak = 0
    total_tokens = 0
    total_llm_tokens = 0
    sleep_ms = 0.0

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
        screen, obs_ms = agent._observe()
        nav_guard.observe(screen)
        shot_path = agent._save_step_screenshot(step_num)
        visited_fps.add(screen.fingerprint)

        if steps:
            prev_step = steps[-1]
            if prev_step.screen_fingerprint == screen.fingerprint:
                unchanged_streak += 1
                if prev_step.action.action == ActionType.TAP and prev_step.action.target_index is not None:
                    ineffective_by_fp.setdefault(screen.fingerprint, set()).add(prev_step.action.target_index)
            else:
                unchanged_streak = 0

        agent._emit("step_start", step=step_num, max_steps=agent.max_steps, screen=screen)
        if screen.sanitizer_alerts:
            agent._emit("sanitizer_alert", step=step_num, alerts=screen.sanitizer_alerts)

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
                f"sanitizer:{alert.rule_id}:{screen.fingerprint}",
            )

        if awaiting_reject_outcome:
            awaiting_reject_outcome = False
            relaunched = evaluate_reject_probe_outcome(
                agent,
                screen=screen,
                step_num=step_num,
                bundle_name=bundle_name,
                ability_name=ability_name,
                privacy_fp_before_reject=privacy_fp_before_reject,
                shot_path=shot_path,
                steps=steps,
                obs_ms=obs_ms,
                add_finding=add_finding,
            )
            if relaunched:
                if agent.step_delay_sec > 0:
                    time.sleep(max(agent.step_delay_sec, 1.2))
                continue

        acted, reject_probe_tested, awaiting_reject_outcome, fp_before = run_privacy_popup_probe(
            agent,
            screen=screen,
            step_num=step_num,
            shot_path=shot_path,
            steps=steps,
            obs_ms=obs_ms,
            reject_probe_tested=reject_probe_tested,
            add_finding=add_finding,
        )
        if fp_before:
            privacy_fp_before_reject = fp_before
        if acted:
            continue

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
                f"visual_fallback:{screen.fingerprint}",
            )

        jev_in_tok = llm_in_tok = llm_out_tok = 0
        decide_ms = 0.0
        server_decide_ms: float | None = None
        noul_map: dict[str, float] = {}

        if agent.brain == "llm" or (agent.brain == "hybrid" and agent.llm is not None and lease.is_active()):
            is_lease = agent.brain == "hybrid"
            lease_reason = lease.consume() if is_lease else ""
            if is_lease:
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
                hybrid_hint=f"llm_lease({lease_reason})" if is_lease else "",
                working_memory=memory,
                force_vision=need_vis,
                role="executor" if is_lease else "manager",
            )
            if is_lease:
                lease.on_llm_decision(llm_dec.handoff, reason=llm_dec.reasoning)
            llm_in_tok = llm_dec.input_tokens
            llm_out_tok = llm_dec.output_tokens
            decide_ms = llm_dec.latency_ms
            server_decide_ms = llm_dec.server_latency_ms
            record_llm_audit_findings(
                llm_dec,
                step_num=step_num,
                screen_fingerprint=screen.fingerprint,
                shot_path=shot_path,
                add_finding=add_finding,
            )
        else:
            (
                action,
                jev_in_tok,
                llm_in_tok,
                llm_out_tok,
                decide_ms,
                server_decide_ms,
                noul_map,
            ) = decide_audit_jev_step(
                agent,
                goal=goal,
                audit_focus=audit_focus,
                screen=screen,
                steps=steps,
                visited_targets=visited_targets,
                ineffective_by_fp=ineffective_by_fp,
                memory=memory,
                lease=lease,
                unchanged_streak=unchanged_streak,
                step_num=step_num,
                shot_path=shot_path,
                add_finding=add_finding,
                nav_guard=nav_guard,
            )

        if nav_guard.would_exit_expected_app(
            action, screen, expected_app_bundles={bundle_name}
        ):
            agent._emit(
                "guard_blocked",
                step=step_num,
                reason=f"Blocked BACK at root of {screen.foreground_bundle}; falling back to SCROLL_DOWN",
            )
            action = AgentAction(
                action=ActionType.SCROLL_DOWN,
                confidence=action.confidence,
                source=action.source,
                note="guard: replaced root BACK with SCROLL_DOWN",
            )
        if action.action == ActionType.TAP and action.target_index is not None:
            el = screen.find_by_index(action.target_index)
            if el:
                visited_targets.append(el.to_brief_label())

        total_tokens += jev_in_tok
        total_llm_tokens += llm_in_tok + llm_out_tok
        trace = agent._execute_and_record_step(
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
        if trace.executed and not trace.error:
            nav_guard.record_action(action)

        if screen.foreground_bundle in agent.LAUNCHER_BUNDLES and len(visited_fps) >= 3:
            break
        if agent.step_delay_sec > 0:
            launched_app = action.action == ActionType.OPEN_APP or (
                screen.foreground_bundle in agent.LAUNCHER_BUNDLES and action.action == ActionType.TAP
            )
            delay = max(agent.step_delay_sec, 1.2) if launched_app else agent.step_delay_sec
            time.sleep(delay)
            sleep_ms += delay * 1000.0

    avg_d, avg_srv = compute_avg_latencies(steps)
    total_duration_ms, timing_breakdown = compute_timing_breakdown(
        steps,
        started_perf=t_audit0,
        init_ms=init_ms,
        metrics={"sleep_ms": sleep_ms},
    )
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
        total_duration_ms=total_duration_ms,
        timing_breakdown=timing_breakdown,
    )
    if agent.trace_dir is not None:
        write_run_artifacts(result, agent.trace_dir)
    return result


__all__ = [
    "AGREE_RE",
    "PRIVACY_CONTEXT_RE",
    "REJECT_RE",
    "find_privacy_buttons",
    "run_security_audit_loop",
]
