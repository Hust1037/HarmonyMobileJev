"""Manager turn execution, backend retry/fallback dispatch, and circuit breaker."""

from __future__ import annotations

import time
from datetime import date
from typing import TYPE_CHECKING, Any

from ..cognition.llm_client import LLMDecision
from ..cognition.planner import StepKind
from ..core.models import NormalizedScreen
from .events import (
    BackendFallbackEvent,
    ErrorEvent,
    ExecutorContextEvent,
    ExternalUserMessageAppliedEvent,
    ManagerContextEvent,
    ManagerInputEvent,
    ManagerPlanDetailsEvent,
    ManagerPlanEvent,
    ManagerResponseEvent,
    RetryEvent,
)
from .executor_backends import BackendDecision, JevBackend, LlmBackend
from .loop_common import emit_event, format_previous_screen, one_line_plan_first_line
from .run_state import RunState

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent


def manager_protocol_supported(agent: HarmonyMobileJevAgent) -> bool:
    return bool(agent._llm_accepts_var_kw or "manager_protocol" in agent._llm_decide_param_names)


def run_manager_turn(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    screen: NormalizedScreen,
    step_num: int,
    shot_path: str | None,
    obs_ms: float,
    escalation_note: str = "",
    checklist_mode: bool = False,
    checklist_text: str = "",
    final_review_mode: bool = False,
) -> tuple[Any, float, float | None, str | None]:
    """Call Manager LLM; returns `(decision, decide_ms, server_ms, shot_path_used)`."""
    del obs_ms
    pending_msgs = state.drain_external_messages()
    if pending_msgs:
        emit_event(
            agent,
            ExternalUserMessageAppliedEvent(
                message_ids=[m["id"] for m in pending_msgs],
                consumer="manager",
                step_number=step_num,
            ),
        )
    pending_texts = [m["message"] for m in pending_msgs]
    for msg in pending_texts:
        state.memory.update([f"[user] {msg[:100]}"])

    ambiguous_icon_esc = "ambiguous_target" in escalation_note or "ambiguous_action" in escalation_note
    need_vis = bool(
        agent.allow_ondemand_screenshots
        and (screen.needs_visual_fallback or state.unchanged_streak >= 2 or ambiguous_icon_esc)
    )
    if need_vis and not shot_path:
        shot_path = agent._capture_ondemand_screenshot(step_num)

    if agent.brain == "llm" or agent.jev is None:
        backend_note = (
            "none (no Jev executor available): you MUST emit a direct `action` "
            "with target_index (or bundle_name/scroll/back/wait) every turn."
        )
    elif state.active_backend == "llm":
        backend_note = (
            "llm fallback executor (Jev circuit breaker open): emit `plan` with one atomic "
            "subgoal each turn; a single-action LLM executor will perform it."
        )
    else:
        backend_note = (
            "Jev single-action executor: emit `plan` whose first line is ONE atomic "
            "instruction locatable on the current screen (literal/spatial cues)."
        )

    emit_event(agent, ManagerInputEvent(step=step_num))
    emit_event(agent, ManagerContextEvent(step=step_num))

    error_history = state.error_history()
    prev_screen_state = "" if final_review_mode else format_previous_screen(state.previous_screen)
    need_installed_apps = bool(
        not final_review_mode
        and state.installed_apps
        and (
            not checklist_mode
            or not state.steps_plan
            or not screen.foreground_bundle
            or screen.foreground_bundle in agent.LAUNCHER_BUNDLES
            or bool(
                state.expected_app_bundles
                and screen.foreground_bundle not in state.expected_app_bundles
            )
            or any(
                tok in escalation_note
                for tok in ("unexpected_foreground", "app_drift", "open_app", "launch", "unresolved")
            )
            or any(
                it.status not in {"done", "skipped"}
                and (
                    it.kind == StepKind.LAUNCH
                    or (isinstance(it.tick_rule, dict) and it.tick_rule.get("type") == "app_visited")
                    or any(w in (it.intent or "") for w in ("切换到", "回到", "跳转到"))
                )
                for it in state.steps_plan
            )
        )
    )
    t0 = time.perf_counter()
    _action_obj, dec = agent._decide_with_llm(
        mode="goal",
        goal=state.goal,
        screen=screen,
        steps=state.steps,
        installed_apps=(state.installed_apps if need_installed_apps else None),
        shot_path=shot_path,
        hybrid_hint="",
        working_memory=state.memory,
        plan_steps=None,
        force_vision=need_vis,
        role="manager",
        expected_app_bundles=state.expected_app_bundles,
        session_summary=state.session_summary,
        manager_protocol=manager_protocol_supported(agent),
        plan_text=state.plan,
        progress_summary=state.progress_summary,
        current_subgoal=state.current_subgoal,
        device_date=date.today().isoformat(),
        previous_screen_state=prev_screen_state,
        error_history=error_history,
        pending_user_messages=pending_texts,
        backend_note=backend_note,
        checklist_mode=checklist_mode,
        checklist_text=checklist_text,
        escalation_note=escalation_note,
        final_review_mode=final_review_mode,
    )
    decide_ms = float(getattr(dec, "latency_ms", 0.0) or (time.perf_counter() - t0) * 1000.0)
    server_ms = getattr(dec, "server_latency_ms", None)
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

    plan = str(getattr(dec, "plan", "") or "").strip()
    subgoal = str(getattr(dec, "subgoal", "") or "").strip()
    if not subgoal and plan:
        subgoal = one_line_plan_first_line(plan)
    if plan:
        state.previous_plan = state.plan
        state.plan = plan
    elif subgoal and not state.plan:
        state.plan = subgoal

    progress = str(getattr(dec, "progress_summary", "") or "").strip()
    if progress:
        state.progress_summary = progress[:300]
    thought = str(getattr(dec, "reasoning", "") or "").strip()
    if thought:
        state.last_thought = thought[:200]
    accomplished = bool(getattr(dec, "request_accomplished", False)) or str(
        getattr(dec, "action", "") or ""
    ).strip().upper() == "DONE"
    answer = str(getattr(dec, "answer", "") or "").strip()
    if accomplished:
        state.last_answer = (answer or thought)[:500]
        state.current_subgoal = ""
    else:
        if subgoal:
            if subgoal != state.current_subgoal:
                state.pending_input_text = None
            state.current_subgoal = subgoal
        new_input = getattr(dec, "input_text", None)
        if new_input:
            state.pending_input_text = str(new_input).strip()[:300]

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

    if not isinstance(dec, LLMDecision):  # pragma: no cover - defensive
        dec = LLMDecision(action=str(getattr(dec, "action", "") or ""))
    return dec, decide_ms, server_ms, shot_path


def run_executor_backend(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    screen: NormalizedScreen,
    subgoal: str,
    input_text: str | None,
    step_num: int,
    shot_path: str | None,
    allow_input_extract: bool = True,
) -> BackendDecision:
    """Run the active executor backend with retry + LLM fallback."""
    jev_backend = JevBackend()
    llm_backend = LlmBackend()

    def _try_llm(reason: str) -> BackendDecision:
        emit_event(agent, ExecutorContextEvent(step=step_num, subgoal=subgoal, backend="llm"))
        return llm_backend.decide(
            agent=agent,
            state=state,
            screen=screen,
            subgoal=subgoal,
            input_text=input_text,
            step_num=step_num,
            shot_path=shot_path,
            fallback_reason=reason,
        )

    if (
        state.active_backend == "llm"
        and state.fallback_locked
        and state.fallback_tripped_step > 0
        and step_num - state.fallback_tripped_step >= 4
        and agent.jev is not None
    ):
        state.active_backend = "jev"
        state.fallback_locked = False
        state.consecutive_jev_failures = 0
        state.consecutive_abstains = 0
        state.backend_switches.append({"step": step_num, "from": "llm", "to": "jev", "reason": "cooldown_probe"})

    if state.active_backend == "llm" or agent.jev is None:
        decision = _try_llm("jev_unavailable" if agent.jev is None else "circuit_breaker")
        state.consecutive_abstains = 0 if decision.action is not None else state.consecutive_abstains + 1
        return decision

    emit_event(agent, ExecutorContextEvent(step=step_num, subgoal=subgoal, backend="jev"))
    decision = jev_backend.decide(
        agent=agent,
        state=state,
        screen=screen,
        subgoal=subgoal,
        input_text=input_text,
        step_num=step_num,
        shot_path=shot_path,
        allow_input_extract=allow_input_extract,
    )
    if decision.error and not decision.abstain:
        emit_event(agent, RetryEvent(step=step_num, scope="jev", attempt=1, reason=decision.error))
        decision = jev_backend.decide(
            agent=agent,
            state=state,
            screen=screen,
            subgoal=subgoal,
            input_text=input_text,
            step_num=step_num,
            shot_path=shot_path,
            allow_input_extract=allow_input_extract,
        )
    if decision.error and not decision.abstain:
        state.consecutive_jev_failures += 1
        state.consecutive_abstains = 0
        emit_event(agent, ErrorEvent(step=step_num, scope="jev", error=decision.error))
        if agent.llm is not None:
            fallback = _try_llm(f"jev_error:{decision.error[:80]}")
            if not fallback.error:
                return fallback
            decision.error = f"{decision.error}; llm_fallback_failed:{fallback.error[:80]}"
        return decision

    state.consecutive_jev_failures = 0
    state.consecutive_abstains = state.consecutive_abstains + 1 if decision.abstain else 0
    return decision


def maybe_trip_circuit_breaker(
    agent: HarmonyMobileJevAgent,
    *,
    state: RunState,
    step_num: int,
    decision: BackendDecision | None = None,
) -> None:
    if state.active_backend == "llm" or state.fallback_locked or agent.llm is None or agent.jev is None:
        return
    if state.checklist_mode:
        if state.consecutive_jev_failures < 3:
            return
        reason = f"jev_errors={state.consecutive_jev_failures}"
    else:
        should_trip = state.consecutive_jev_failures >= 2 or (
            decision is not None and decision.abstain and state.consecutive_abstains >= 2
        )
        if not should_trip:
            return
        reason = (
            f"jev_errors={state.consecutive_jev_failures}"
            if state.consecutive_jev_failures >= 2
            else f"jev_abstains={state.consecutive_abstains}"
        )
    state.active_backend = "llm"
    state.fallback_locked = True
    state.fallback_tripped_step = step_num
    state.backend_switches.append({"step": step_num, "from": "jev", "to": "llm", "reason": reason})
    emit_event(
        agent,
        BackendFallbackEvent(step=step_num, from_backend="jev", to_backend="llm", reason=reason),
    )
