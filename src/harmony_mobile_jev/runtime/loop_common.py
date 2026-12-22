"""Shared runtime helpers: RunState setup, observation, and facade re-exports."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from ..core.intent import extract_target_app_names, resolve_target_app_bundle
from ..core.models import ActionType, NormalizedScreen
from ..execution.guard import NavigationGuard
from .loop_execution import (
    accumulate_sleep,
    append_trace,
    emit_event_raw,
    execute_backend_decision,
    execute_direct_action,
    execute_guard_checked_action,
    fingerprint_cycle,
    record_state_outcome,
    sleep_after_execution,
    synthetic_failure_trace,
)
from .executor_backends import compare_screens
from .events import UIStateDiffEvent
from .loop_finalize import (
    compute_avg_latencies,
    compute_timing_breakdown,
    emit_jev_telemetry,
    emit_step_latency,
    finalize_result,
    screen_matches_completion_cues,
)
from .run_state import RunState

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent

emit_event = emit_event_raw
_execute_guard_checked_action = execute_guard_checked_action


def observe_screen(
    agent: HarmonyMobileJevAgent, step_num: int
) -> tuple[NormalizedScreen, str | None, float, float, float]:
    screen, obs_ms, dump_ms, normalize_ms = agent._observe_timed()
    shot_path = agent._save_step_screenshot(step_num)
    return screen, shot_path, obs_ms, dump_ms, normalize_ms


def observe_checklist_screen(
    agent: HarmonyMobileJevAgent, *, state: RunState, step_num: int
) -> tuple[NormalizedScreen, str | None, float, float, float]:
    """Observe + optional settle-reobserve + metrics/diff/nav_guard update for checklist loop."""
    metrics = state.metrics
    screen, shot_path, obs_ms, dump_ms, normalize_ms = observe_screen(agent, step_num)
    # Wait briefly and re-observe transient loading/splash screens on live devices instead of
    # immediately escalating to LLM Manager as a blind_spot.
    delay_sec = float(getattr(agent, "step_delay_sec", 0.0) or 0.0)
    loading_text = " ".join((el.text or el.description or "") for el in screen.elements).lower()
    has_editable = any(el.editable for el in screen.elements)
    is_loading_cue = (
        not has_editable
        and len(screen.elements) <= 20
        and any(tok in loading_text for tok in ("努力加载中", "正在加载", "加载中", "loading", "请稍候", "请稍等"))
    )
    interactive_cnt = sum(1 for el in screen.elements if el.clickable or el.editable)
    prev_was_nav = bool(
        state.steps
        and state.steps[-1].executed
        and not state.steps[-1].error
        and state.steps[-1].action.action in {ActionType.TAP, ActionType.OPEN_APP, ActionType.LONG_PRESS}
    )
    if (
        delay_sec > 0.0
        and not screen.needs_visual_fallback
        and (is_loading_cue or (prev_was_nav and len(screen.elements) <= 3 and interactive_cnt == 0))
    ):
        max_polls = 2 if is_loading_cue else 1
        for _ in range(max_polls):
            t_load = time.perf_counter()
            t_slp = time.perf_counter()
            time.sleep(1.1)
            metrics["settle_sleep_ms"] = float(metrics.get("settle_sleep_ms", 0.0)) + (time.perf_counter() - t_slp) * 1000.0
            try:
                screen_loaded, shot_loaded, obs_l, dump_l, norm_l = observe_screen(agent, step_num)
            except Exception:
                screen_loaded = None
            metrics["settle_ms"] = float(metrics.get("settle_ms", 0.0)) + (time.perf_counter() - t_load) * 1000.0
            metrics["settle_reobserves"] = int(metrics.get("settle_reobserves", 0)) + 1
            if screen_loaded is None:
                break
            obs_ms += obs_l
            dump_ms += dump_l
            normalize_ms += norm_l
            if screen_loaded.fingerprint != screen.fingerprint:
                metrics["settle_recoveries"] = int(metrics.get("settle_recoveries", 0)) + 1
                screen, shot_path = screen_loaded, shot_loaded
                loading_text = " ".join((el.text or el.description or "") for el in screen.elements).lower()
                if not any(tok in loading_text for tok in ("努力加载中", "正在加载", "加载中", "loading", "请稍候", "请稍等")):
                    break

    settle_sec = float(getattr(agent, "settle_reobserve_sec", 0.0) or 0.0)
    if settle_sec > 0 and state.steps and state.steps[-1].screen_fingerprint == screen.fingerprint:
        t_settle = time.perf_counter()
        t_slp = time.perf_counter()
        time.sleep(settle_sec)
        metrics["settle_sleep_ms"] = float(metrics.get("settle_sleep_ms", 0.0)) + (time.perf_counter() - t_slp) * 1000.0
        try:
            screen2, shot2, obs2, dump2, norm2 = observe_screen(agent, step_num)
        except Exception:
            screen2 = None
        metrics["settle_ms"] = float(metrics.get("settle_ms", 0.0)) + (time.perf_counter() - t_settle) * 1000.0
        metrics["settle_reobserves"] = int(metrics.get("settle_reobserves", 0)) + 1
        if screen2 is not None:
            obs_ms += obs2
            dump_ms += dump2
            normalize_ms += norm2
            if screen2.fingerprint != screen.fingerprint:
                metrics["settle_recoveries"] = int(metrics.get("settle_recoveries", 0)) + 1
                screen, shot_path = screen2, shot2

    state.step_number = step_num
    last_effect = state.transition_ledger.finalize_last_observation(screen)
    if last_effect == "oscillation_2":
        metrics["oscillations_detected"] = int(metrics.get("oscillations_detected", 0)) + 1
    metrics["steps_total"] = int(metrics.get("steps_total", 0)) + 1
    metrics["observe_ms"] = float(metrics.get("observe_ms", 0.0)) + float(obs_ms)
    metrics["observe_dump_ms"] = float(metrics.get("observe_dump_ms", 0.0)) + float(dump_ms)
    metrics["observe_normalize_ms"] = float(metrics.get("observe_normalize_ms", 0.0)) + float(normalize_ms)
    metrics["observe_count"] = int(metrics.get("observe_count", 0)) + 1
    state.visited_fps.add(screen.fingerprint)
    if state.nav_guard is not None:
        state.nav_guard.observe(screen)
    if (
        state.steps
        and state.steps[-1].action.action == ActionType.TAP
        and state.steps[-1].action.target_index is not None
        and state.steps[-1].executed
        and not state.steps[-1].error
        and state.steps[-1].element_count >= 5
        and state.steps[-1].foreground_bundle == screen.foreground_bundle
        and (len(screen.elements) <= 2 or screen.needs_visual_fallback)
    ):
        prev_st = state.steps[-1]
        lbl = (prev_st.target_label or "").strip()[:24] or "element"
        msg = (
            f"step {prev_st.step}: TAP[{prev_st.action.target_index}] ({lbl}) landed on "
            f"{len(screen.elements)}-element blind screen; avoid center TAP on it and tap text/left side instead"
        )
        if msg not in state.error_descriptions:
            state.error_descriptions.append(msg)
            if len(state.error_descriptions) > 10:
                state.error_descriptions = state.error_descriptions[-10:]
    state.unchanged_streak = (
        state.unchanged_streak + 1
        if state.steps and state.steps[-1].screen_fingerprint == screen.fingerprint
        else 0
    )
    diff = compare_screens(state.current_screen, screen)
    state.previous_screen = state.current_screen
    state.current_screen = screen
    emit_event(
        agent,
        UIStateDiffEvent(
            step=step_num,
            bundle=screen.foreground_bundle,
            fingerprint=screen.fingerprint,
            added=list(diff.get("added") or []),
            removed=list(diff.get("removed") or []),
            changed=list(diff.get("changed") or []),
        ),
    )
    agent._emit("step_start", step=step_num, max_steps=agent.max_steps, screen=screen)
    if screen.sanitizer_alerts:
        agent._emit("sanitizer_alert", step=step_num, alerts=screen.sanitizer_alerts)
    return screen, shot_path, obs_ms, dump_ms, normalize_ms


def format_previous_screen(prev: NormalizedScreen | None) -> str:
    if prev is None:
        return ""
    try:
        return prev.to_prompt_state(
            max_elements=25,
            include_bounds=bool(prev.needs_visual_fallback),
            include_id=True,
            max_text_len=40,
            deduplicate_pipe=True,
            include_zone=False,
        )
    except Exception:
        return ""


def one_line_plan_first_line(plan: str) -> str:
    for line in (plan or "").splitlines():
        line = line.strip()
        if line:
            if line.lower().startswith("<script>"):
                inner = line[len("<script>"):].split("</script>")[0].strip()
                if inner:
                    return inner
            return line[:160]
    return ""


def init_checklist_metrics() -> dict[str, Any]:
    return {
        "mode": "manager_checklist",
        "steps_total": 0,
        "observe_ms": 0.0,
        "observe_dump_ms": 0.0,
        "observe_normalize_ms": 0.0,
        "observe_count": 0,
        "sleep_ms": 0.0,
        "sleep_count": 0,
        "execute_ms": 0.0,
        "wall_ms": 0.0,
        "jev_ms": 0.0,
        "jev_calls": 0,
        "llm_ms": 0.0,
        "jev_steps": 0,
        "llm_manager_calls": 0,
        "llm_executor_steps": 0,
        "items_total": 0,
        "items_ticked_by_rule": 0,
        "items_dropped_by_manager": 0,
        "false_ticks": 0,
        "missed_ticks": 0,
        "tick_rule_rejected": 0,
        "escalations": {},
        "jev_only_success": False,
    }


def init_speculative_metrics(metrics: dict[str, Any]) -> None:
    metrics.setdefault("speculative_steps", 0)
    metrics.setdefault("speculative_hits", 0)
    metrics.setdefault("speculative_rollbacks", 0)
    metrics.setdefault("speculative_rollback_steps", 0)
    metrics.setdefault("speculative_barriers", 0)
    metrics.setdefault("speculative_overlap_ms", 0.0)
    metrics.setdefault("llm_blocking_wait_ms", 0.0)
    metrics.setdefault("speculative_replayed_ticks", 0)


def init_run_state(
    agent: HarmonyMobileJevAgent,
    *,
    goal: str,
    start_bundle: str | None,
    initial_memory: list[str] | None,
    session_summary: str,
) -> RunState:
    t_init0 = time.perf_counter()
    installed_apps: list[str] = []
    try:
        installed_apps = list(agent.driver.list_installed_apps() or [])
    except Exception:
        installed_apps = []
    agent._installed_apps = installed_apps

    target_app_names = extract_target_app_names(goal)
    expected: set[str] = set()
    if installed_apps:
        for name in target_app_names:
            resolved = resolve_target_app_bundle(
                agent.driver, name, installed_apps, allow_device_scan=False
            )
            if resolved:
                expected.add(resolved)

    if start_bundle:
        expected.add(start_bundle)
        try:
            agent.driver.start_app(start_bundle)
            agent._emit("app_launch", bundle_name=start_bundle, app_query="")
            if agent.step_delay_sec > 0:
                time.sleep(max(agent.step_delay_sec, 1.2))
        except Exception as exc:
            expected.discard(start_bundle)
            agent._emit("app_launch_failed", bundle_name=start_bundle, error=str(exc))
    elif agent.auto_launch_app and target_app_names:
        first = target_app_names[0]
        bundle = (
            resolve_target_app_bundle(agent.driver, first, installed_apps, allow_device_scan=False)
            if installed_apps
            else None
        )
        if bundle:
            expected.add(bundle)
            try:
                fg, _ = agent.driver.get_foreground_app()
                if fg != bundle:
                    agent.driver.start_app(bundle)
                    agent._emit("app_launch", bundle_name=bundle, app_query=first)
                    if agent.step_delay_sec > 0:
                        time.sleep(max(agent.step_delay_sec, 1.5))
            except Exception as exc:
                expected.discard(bundle)
                agent._emit("app_launch_failed", bundle_name=bundle, error=str(exc))

    state = RunState(
        goal=goal,
        installed_apps=installed_apps,
        expected_app_bundles=expected,
        started_perf=t_init0,
        session_summary=session_summary,
    )
    state.memory.update(initial_memory or [])
    state.nav_guard = NavigationGuard(launcher_bundles=agent.LAUNCHER_BUNDLES)
    state.active_backend = "jev" if agent.jev is not None and agent.brain != "llm" else "llm"
    state.checklist_mode = bool(getattr(agent, "checklist_mode", False))
    try:
        fg_now, _ = agent.driver.get_foreground_app()
    except Exception:
        fg_now = ""
    state.initial_bundle = str(fg_now or "")
    state.init_ms = (time.perf_counter() - t_init0) * 1000.0
    if state.checklist_mode:
        state.metrics = init_checklist_metrics()
        state.metrics["init_ms"] = state.init_ms
    return state


__all__ = [
    "_execute_guard_checked_action", "accumulate_sleep", "append_trace",
    "compute_avg_latencies", "compute_timing_breakdown", "emit_event", "emit_jev_telemetry", "emit_step_latency",
    "execute_backend_decision", "execute_direct_action", "finalize_result",
    "fingerprint_cycle", "format_previous_screen", "init_checklist_metrics",
    "init_run_state", "init_speculative_metrics", "observe_checklist_screen",
    "observe_screen", "one_line_plan_first_line", "record_state_outcome",
    "screen_matches_completion_cues", "sleep_after_execution", "synthetic_failure_trace",
]
