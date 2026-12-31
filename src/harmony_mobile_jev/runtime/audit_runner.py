"""HarmonyOS NEXT fast security-trigger audit loop (Jev fast path -> L2a LLM rescue)."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..cognition.llm_client import LLMClientError
from ..cognition.router import SystemTwoLease, WorkingMemory
from ..core.models import ActionType, AgentAction, ComplianceFinding, NormalizedScreen, RunResult, StepTrace
from ..execution.guard import NavigationGuard
from ..reporting.reporter import reset_run_artifacts, write_run_artifacts
from .audit_coverage import AuditCoverageTracker
from .audit_jev import AuditStepCtx, AuditStepDecision, decide_audit_jev_step, run_audit_l2a_step
from .audit_probes import (
    evaluate_reject_probe_outcome, find_privacy_buttons,
    record_screen_findings, run_privacy_popup_probe,
)
from .audit_scenarios import (
    AuditScenarioPlaybook, normalize_scenario_name, record_lifecycle_step, resolve_scenario_focus,
)
from .loop_common import compute_avg_latencies, compute_timing_breakdown

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent


@dataclass
class _AuditRuntime:
    bundle_name: str
    ability_name: str
    tracker: AuditCoverageTracker
    playbook: AuditScenarioPlaybook
    memory: WorkingMemory = field(default_factory=WorkingMemory)
    lease: SystemTwoLease = field(default_factory=lambda: SystemTwoLease(max_lease_steps=1, max_consecutive_llm=2))
    nav_guard: NavigationGuard = field(default_factory=NavigationGuard)
    steps: list[StepTrace] = field(default_factory=list)
    findings: list[ComplianceFinding] = field(default_factory=list)
    recorded_keys: set[str] = field(default_factory=set)
    started_perf: float = 0.0
    init_ms: float = 0.0
    sleep_ms: float = 0.0
    total_jev_tokens: int = 0
    total_llm_tokens: int = 0
    jev_calls: int = 0
    jev_executed: int = 0
    llm_calls: int = 0
    jev_ms: float = 0.0
    llm_ms: float = 0.0
    jev_latencies: list[float] = field(default_factory=list)
    reject_probe_tested: bool = False
    awaiting_reject_outcome: bool = False
    privacy_fp_before_reject: str = ""
    probed_agree_fps: set[str] = field(default_factory=set)

    def add_finding(self, agent: HarmonyMobileJevAgent, finding: ComplianceFinding, key: str) -> None:
        if key not in self.recorded_keys:
            self.recorded_keys.add(key)
            self.findings.append(finding)
            agent._emit("finding", step=finding.step, finding=finding)


def _build_audit_goal(
    bundle_name: str,
    focus: str | None,
    scenario: str = "general",
    scenario_prompt: str | None = None,
) -> tuple[str, str]:
    raw_focus = focus if focus is not None else os.getenv("HMJEV_AUDIT_FOCUS", "")
    audit_focus = resolve_scenario_focus(scenario, raw_focus, base_override=scenario_prompt)
    if audit_focus:
        return f"安全动态触发遍历：{bundle_name}（焦点：{audit_focus}）", audit_focus
    return f"安全动态触发遍历：{bundle_name}", ""


def _init_audit_runtime(
    agent: HarmonyMobileJevAgent, bundle_name: str, ability_name: str, scenario: str = "general"
) -> _AuditRuntime:
    t0 = time.perf_counter()
    agent.driver.force_stop_app(bundle_name)
    agent.driver.start_app(bundle_name, ability_name)
    if agent.step_delay_sec > 0:
        time.sleep(agent.step_delay_sec)
    if agent.trace_dir is not None:
        reset_run_artifacts(agent.trace_dir)
    return _AuditRuntime(
        bundle_name=bundle_name, ability_name=ability_name,
        tracker=AuditCoverageTracker(
            target_bundle=bundle_name,
            launcher_bundles=agent.LAUNCHER_BUNDLES,
            allow_third_party_auth_jump=(scenario == "cookie-leak"),
        ),
        playbook=AuditScenarioPlaybook(scenario=scenario, bundle_name=bundle_name, ability_name=ability_name),
        nav_guard=NavigationGuard(launcher_bundles=agent.LAUNCHER_BUNDLES),
        started_perf=t0, init_ms=(time.perf_counter() - t0) * 1000.0,
    )


def _try_privacy_probes(
    agent: HarmonyMobileJevAgent, rt: _AuditRuntime, screen: NormalizedScreen,
    step_num: int, shot_path: str | None, obs_ms: float,
) -> bool:
    add_fn = lambda f, k: rt.add_finding(agent, f, k)
    if rt.awaiting_reject_outcome:
        rt.awaiting_reject_outcome = False
        relaunched = evaluate_reject_probe_outcome(
            agent, screen=screen, step_num=step_num, bundle_name=rt.bundle_name,
            ability_name=rt.ability_name, privacy_fp_before_reject=rt.privacy_fp_before_reject,
            shot_path=shot_path, steps=rt.steps, obs_ms=obs_ms, add_finding=add_fn,
        )
        if relaunched:
            _sleep_after_step(agent, rt, launched_app=True)
            return True
    acted, rt.reject_probe_tested, rt.awaiting_reject_outcome, fp_before = run_privacy_popup_probe(
        agent, screen=screen, step_num=step_num, shot_path=shot_path, steps=rt.steps, obs_ms=obs_ms,
        reject_probe_tested=rt.reject_probe_tested, add_finding=add_fn, probed_agree_fps=rt.probed_agree_fps,
    )
    if fp_before:
        rt.privacy_fp_before_reject = fp_before
    return acted


def _should_use_direct_l2a(agent: HarmonyMobileJevAgent, rt: _AuditRuntime, screen: NormalizedScreen) -> bool:
    if agent.brain == "llm":
        return True
    if agent.brain != "hybrid" or agent.llm is None:
        return False
    return rt.lease.is_active() or screen.needs_visual_fallback


def _direct_l2a_reason(agent: HarmonyMobileJevAgent, rt: _AuditRuntime, screen: NormalizedScreen) -> str:
    if screen.needs_visual_fallback:
        return "visual_fallback"
    if agent.brain == "hybrid":
        return f"llm_lease({rt.lease.consume()})"
    return ""


def _decide_model_step(ctx: AuditStepCtx, rt: _AuditRuntime) -> AuditStepDecision:
    if _should_use_direct_l2a(ctx.agent, rt, ctx.screen):
        reason = _direct_l2a_reason(ctx.agent, rt, ctx.screen)
        req_vis = ctx.screen.needs_visual_fallback or rt.tracker.unchanged_streak >= 2
        return run_audit_l2a_step(ctx, reason=reason, request_vision=req_vis)
    return decide_audit_jev_step(
        ctx,
        excluded_idxs=rt.tracker.excluded_indices(ctx.screen),
        allow_back=not rt.tracker.is_back_blocked(ctx.screen),
        allow_scroll=rt.tracker.consecutive_scrolls < 2,
    )


def _apply_nav_guard(
    agent: HarmonyMobileJevAgent, rt: _AuditRuntime, action: AgentAction, screen: NormalizedScreen, step_num: int
) -> AgentAction:
    blocked_back = action.action == ActionType.BACK and rt.tracker.is_back_blocked(screen)
    if not blocked_back and not rt.nav_guard.would_exit_expected_app(action, screen, expected_app_bundles={rt.bundle_name}):
        return action
    agent._emit("guard_blocked", step=step_num, reason=f"Blocked BACK at root of {screen.foreground_bundle}")
    return AgentAction(
        action=ActionType.SCROLL_DOWN, confidence=action.confidence,
        source=action.source, note="guard: replaced root BACK with SCROLL_DOWN",
    )


def _record_decision_metrics(rt: _AuditRuntime, dec: AuditStepDecision) -> None:
    rt.total_jev_tokens += dec.jev_in_tok
    rt.total_llm_tokens += dec.llm_in_tok + dec.llm_out_tok
    if dec.jev_called:
        rt.jev_calls += 1
        rt.jev_ms += dec.jev_latency_ms
        rt.jev_latencies.append(dec.jev_latency_ms)
    if dec.owner == "jev":
        rt.jev_executed += 1
    if dec.llm_called:
        rt.llm_calls += 1
        rt.llm_ms += dec.llm_latency_ms


def _sleep_after_step(agent: HarmonyMobileJevAgent, rt: _AuditRuntime, *, launched_app: bool) -> None:
    if agent.step_delay_sec <= 0:
        return
    delay = max(agent.step_delay_sec, 1.2) if launched_app else agent.step_delay_sec
    time.sleep(delay)
    rt.sleep_ms += delay * 1000.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((len(ordered) - 1) * pct)))
    return round(ordered[idx], 1)


def _execute_and_track(
    agent: HarmonyMobileJevAgent, rt: _AuditRuntime, dec: AuditStepDecision,
    screen: NormalizedScreen, step_num: int, obs_ms: float, shot_path: str | None,
) -> None:
    dec.action = _apply_nav_guard(agent, rt, dec.action, screen, step_num)
    _record_decision_metrics(rt, dec)
    trace = agent._execute_and_record_step(
        steps=rt.steps, step_num=step_num, screen=screen, action=dec.action, obs_ms=obs_ms,
        decide_ms=dec.decide_ms, server_decide_ms=dec.server_decide_ms, jev_in_tok=dec.jev_in_tok,
        llm_in_tok=dec.llm_in_tok, llm_out_tok=dec.llm_out_tok, jev_nouls=dec.noul_map,
        shot_path=shot_path, owner=dec.owner,
    )
    rt.tracker.record_step(
        step=step_num, owner=dec.owner, screen=screen, action=dec.action,
        executed=trace.executed, error=trace.error,
    )
    if trace.executed and not trace.error:
        rt.nav_guard.record_action(dec.action)


def _finalize_audit_result(
    agent: HarmonyMobileJevAgent, rt: _AuditRuntime, goal: str, stop_reason: str
) -> RunResult:
    avg_d, avg_srv = compute_avg_latencies(rt.steps)
    total_steps = max(1, len(rt.steps))
    metrics: dict[str, Any] = {
        "mode": "audit_trigger", "scenario": rt.playbook.scenario, "lifecycle_triggers": rt.playbook.lifecycle_triggers,
        "sleep_ms": rt.sleep_ms, "jev_calls": rt.jev_calls, "jev_executed": rt.jev_executed,
        "jev_hit_rate": round(rt.jev_executed / total_steps, 3), "jev_ms": round(rt.jev_ms, 1),
        "jev_p50_ms": _percentile(rt.jev_latencies, 0.50), "jev_p95_ms": _percentile(rt.jev_latencies, 0.95),
        "llm_calls": rt.llm_calls, "llm_ms": round(rt.llm_ms, 1), "llm_ratio": round(rt.llm_calls / total_steps, 3),
        "unique_page_sigs": len(rt.tracker.visited_page_sigs), "unique_taps": rt.tracker.unique_taps,
        "external_escapes": rt.tracker.external_escapes,
    }
    total_ms, timing = compute_timing_breakdown(
        rt.steps, started_perf=rt.started_perf, init_ms=rt.init_ms, metrics=metrics
    )
    result = RunResult(
        mode="audit", brain=agent.brain, goal=goal, success=True, stop_reason=stop_reason,
        steps=rt.steps, findings=rt.findings, visited_screens=len(rt.tracker.visited_fps),
        total_input_tokens=rt.total_jev_tokens, total_llm_tokens=rt.total_llm_tokens,
        avg_decide_ms=avg_d, avg_server_decide_ms=avg_srv, total_duration_ms=total_ms,
        timing_breakdown=timing, metrics=metrics,
    )
    if agent.trace_dir is not None:
        write_run_artifacts(result, agent.trace_dir)
    return result


def _budget_expired(rt: _AuditRuntime, time_budget_sec: float | None) -> bool:
    return time_budget_sec is not None and (time.perf_counter() - rt.started_perf) >= time_budget_sec


def _post_step_stop_reason(
    agent: HarmonyMobileJevAgent, rt: _AuditRuntime, screen: NormalizedScreen, dec: AuditStepDecision
) -> str | None:
    if rt.playbook.goal_reached:
        return rt.playbook.goal_reached_reason or "clipboard_bait_observed"
    if dec.action.action == ActionType.DONE:
        return "audit_completed"
    if rt.tracker.is_coverage_exhausted():
        return "coverage_exhausted"
    if screen.foreground_bundle in agent.LAUNCHER_BUNDLES and len(rt.tracker.visited_fps) >= 3:
        return "exited_to_launcher"
    return None


def run_security_audit_loop(
    agent: HarmonyMobileJevAgent, *, bundle_name: str, ability_name: str = "EntryAbility",
    focus: str | None = None, time_budget_sec: float | None = None, scenario: str = "general",
    scenario_prompt: str | None = None,
) -> RunResult:
    """High-speed security trigger traversal: Jev fast path -> L2a LLM rescue."""
    scen = normalize_scenario_name(scenario)
    goal, audit_focus = _build_audit_goal(bundle_name, focus, scen, scenario_prompt=scenario_prompt)
    rt = _init_audit_runtime(agent, bundle_name, ability_name, scen)
    stop_reason = "max_steps_reached"

    for step_num in range(1, agent.max_steps + 1):
        if agent.stop_event is not None and agent.stop_event.is_set():
            stop_reason = "stopped_by_user"
            break
        if _budget_expired(rt, time_budget_sec):
            stop_reason = "time_budget_reached"
            break
        screen, obs_ms = agent._observe()
        rt.nav_guard.observe(screen)
        rt.tracker.observe_screen(screen)
        shot_path = agent._save_step_screenshot(step_num)
        agent._emit("step_start", step=step_num, max_steps=agent.max_steps, screen=screen)
        add_fn = lambda f, k: rt.add_finding(agent, f, k)
        record_screen_findings(agent, screen=screen, step_num=step_num, shot_path=shot_path, add_finding=add_fn)
        rt.playbook.observe(screen=screen, step_num=step_num, shot_path=shot_path, add_finding=add_fn)
        if rt.playbook.goal_reached:
            stop_reason = rt.playbook.goal_reached_reason or "clipboard_bait_observed"
            break
        if _try_privacy_probes(agent, rt, screen, step_num, shot_path, obs_ms):
            continue
        if (lc_note := rt.playbook.maybe_trigger_lifecycle(agent, step_num=step_num, screen=screen)) is not None:
            record_lifecycle_step(
                agent, steps=rt.steps, screen=screen, bundle_name=rt.bundle_name, ability_name=rt.ability_name,
                step_num=step_num, obs_ms=obs_ms, shot_path=shot_path, note=lc_note,
            )
            _sleep_after_step(agent, rt, launched_app=True)
            continue
        ctx = AuditStepCtx(
            agent=agent, goal=goal, audit_focus=audit_focus, screen=screen, steps=rt.steps,
            memory=rt.memory, lease=rt.lease, unchanged_streak=rt.tracker.unchanged_streak,
            step_num=step_num, shot_path=shot_path, add_finding=add_fn,
        )
        try:
            dec = _decide_model_step(ctx, rt)
        except LLMClientError as exc:
            dec = AuditStepDecision(
                action=AgentAction(
                    action=ActionType.WAIT,
                    confidence=0.0,
                    source="llm",
                    note=f"llm_error_degraded: {str(exc)[:60]}",
                ),
                owner="l2a",
                llm_called=True,
            )
        _execute_and_track(agent, rt, dec, screen, step_num, obs_ms, dec.shot_path or shot_path)
        if (stopped := _post_step_stop_reason(agent, rt, screen, dec)) is not None:
            stop_reason = stopped
            break
        _sleep_after_step(agent, rt, launched_app=dec.action.action == ActionType.OPEN_APP)

    return _finalize_audit_result(agent, rt, goal, stop_reason)


__all__ = ["find_privacy_buttons", "run_security_audit_loop"]
