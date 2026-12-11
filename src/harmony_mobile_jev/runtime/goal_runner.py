"""Goal-directed HarmonyOS NEXT GUI automation orchestration loop (v2 Plan-and-Execute).

Architecture:
1. Optional Upfront Planner (`PlanState`): decomposes arbitrary natural-language goals into
   typed atomic steps (`LAUNCH`, `NAVIGATE`, `INPUT`, `EXTRACT`, `LOOP`, `WRITE`) using the
   device's real `installed_apps` — eliminating brittle NLP regexes across 10,000+ scenarios.
2. Capability-Boundary Routing:
   - `LAUNCH`            -> deterministic system driver (`start_app`, 0 tokens)
   - `NAVIGATE`/`LOOP`   -> System One (Jev) primary executor
   - `INPUT`             -> System One (Jev) for single fixed box; System Two for multi-field
   - `EXTRACT`/`WRITE`   -> System Two (LLM) directly
3. Universal Execution Invariants (`NavigationGuard` + deterministic `LOOP` counter):
   - Root-Back Protection prevents stray `BACK` on an app's home screen from popping out
     into unrelated background apps (e.g. WeChat).
   - Deterministic `LOOP` counting lets Jev execute 100% of iterations and stops on exact count.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..cognition.criteria import (
    build_app_criteria,
    build_interactive_criteria,
    is_top_search_candidate,
    rank_installed_apps_for_llm,
)
from ..cognition.jev_client import JevClientError, make_choice
from ..cognition.llm_client import LLMClientError, LLMDecision
from ..cognition.planner import PlanState, PlanStep, StepKind
from ..cognition.router import SystemTwoLease, WorkingMemory
from ..core.intent import (
    extract_input_text_from_goal,
    extract_target_app_names,
    is_multi_phase_goal,
    resolve_target_app_bundle,
)
from ..core.models import (
    ActionType,
    AgentAction,
    NormalizedScreen,
    RunResult,
    StepTrace,
)
from ..execution.guard import NavigationGuard
from ..perception.grid_overlay import draw_grid_overlay
from ..reporting.reporter import write_run_artifacts

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent


def _is_redundant_back_subgoal(action: AgentAction, screen: Any, subgoal: str) -> bool:
    """Guard against LLM setting subgoal='返回...' on the exact step it ALREADY executes BACK."""
    if not subgoal:
        return False
    sg = subgoal.strip()
    is_back_sg = bool(
        sg.startswith(("返回", "回到", "点击返回", "点击左上角返回", "按返回"))
        or sg.lower().startswith(("return to", "go back", "press back", "tap back"))
    )
    if not is_back_sg:
        return False
    if action.action == ActionType.BACK:
        return True
    if action.action == ActionType.TAP and action.target_index is not None:
        el = screen.find_by_index(action.target_index)
        if el is not None:
            cx, cy = el.bounds.center
            if cx <= int(screen.screen_width * 0.22) and cy <= int(screen.screen_height * 0.12):
                return True
            if "返回" in (el.text or "") or "back" in f"{el.element_id} {el.description}".lower():
                return True
    return False


def _compute_avg_latencies(steps: list[StepTrace]) -> tuple[float, float | None]:
    decide_vals = [s.decide_ms for s in steps if s.decide_ms > 0]
    avg_d = sum(decide_vals) / len(decide_vals) if decide_vals else 0.0
    srv_vals = [s.server_decide_ms for s in steps if s.server_decide_ms is not None]
    avg_srv = (sum(srv_vals) / len(srv_vals)) if srv_vals else None
    return avg_d, avg_srv


def _compute_top2_margin(probs: dict[str, float] | None) -> float | None:
    if not probs or len(probs) < 2:
        return None
    top = sorted(probs.values(), reverse=True)
    return max(0.0, top[0] - top[1])


def _apply_llm_plan_updates(
    *,
    agent: HarmonyMobileJevAgent,
    step_num: int,
    plan: PlanState,
    memory: WorkingMemory,
    llm_dec: LLMDecision,
) -> None:
    """Apply structured PlanState updates returned by System Two (step_status / replan / result)."""
    if llm_dec.step_result:
        memory.update([llm_dec.step_result])
    if not plan.planned_by_llm:
        return
    if llm_dec.replan:
        new_steps = [PlanStep.from_dict(r, default_id=i + 1) for i, r in enumerate(llm_dec.replan)]
        if new_steps:
            plan.replace_remaining(new_steps)
            return
    if llm_dec.step_status == "done":
        cur = plan.current_step()
        if cur is not None:
            res_str = llm_dec.step_result or llm_dec.reasoning
            plan.advance_current(res_str)
            agent._emit(
                "plan_step_done",
                step=step_num,
                step_id=cur.id,
                intent=cur.intent,
                result=cur.result,
            )


def run_goal_loop(
    agent: HarmonyMobileJevAgent,
    *,
    goal: str,
    start_bundle: str | None = None,
    wait_sec: float | None = None,
    initial_memory: list[str] | None = None,
    session_summary: str = "",
) -> RunResult:
    """Execute natural-language goal automation with Plan-and-Execute Dual-System coordination."""
    target_app_names = extract_target_app_names(goal)
    need_app_list = (agent.brain not in {"grid_vlm", "ocr_hybrid"}) or bool(target_app_names)
    installed_apps = agent.driver.list_installed_apps() if need_app_list else []

    expected_app_bundles: set[str] = set()
    total_jev_tokens = 0
    total_llm_tokens = 0

    # ------------------------------------------------------------------
    # Stage 0: Upfront Structured Plan Initialization (hybrid mode when LLM supports plan())
    # ------------------------------------------------------------------
    plan = PlanState(goal=goal, steps=[], planned_by_llm=False)
    if (
        agent.brain == "hybrid"
        and agent.llm is not None
        and callable(getattr(agent.llm, "plan", None))
    ):
        try:
            ranked_apps = rank_installed_apps_for_llm(installed_apps, goal, limit=40)
            raw_steps, p_in, p_out, _ = agent.llm.plan(goal=goal, installed_apps=ranked_apps)
            total_llm_tokens += p_in + p_out
            if raw_steps:
                # Filter out invented bundle names not present in installed_apps (if list is non-empty)
                installed_set = set(installed_apps)
                if installed_set:
                    for rs in raw_steps:
                        tb = rs.get("target_app")
                        if tb and tb not in installed_set:
                            resolved = resolve_target_app_bundle(agent.driver, str(tb), installed_apps)
                            rs["target_app"] = resolved
                plan = PlanState.from_raw_plan(goal, raw_steps, planned_by_llm=True)
                agent._emit("plan_created", steps=plan.to_compact_list())
                expected_app_bundles.update(plan.expected_apps())
        except Exception:
            plan = PlanState(goal=goal, steps=[], planned_by_llm=False)

    # Deterministic initial app launch (from explicit start_bundle, PlanStep[0], or fallback intent)
    if start_bundle:
        expected_app_bundles.add(start_bundle)
        agent.driver.start_app(start_bundle)
        if plan.planned_by_llm:
            cur0 = plan.current_step()
            if cur0 is not None and cur0.kind == StepKind.LAUNCH and cur0.target_app == start_bundle:
                plan.advance_current(f"Launched {start_bundle}")
        if agent.step_delay_sec > 0:
            time.sleep(max(agent.step_delay_sec, 1.2))
    elif plan.planned_by_llm and agent.auto_launch_app:
        cur0 = plan.current_step()
        if cur0 is not None and cur0.kind == StepKind.LAUNCH and cur0.target_app:
            fg_bundle, _ = agent.driver.get_foreground_app()
            if fg_bundle != cur0.target_app:
                agent.driver.start_app(cur0.target_app)
                agent._emit("app_launch", bundle_name=cur0.target_app, app_query=cur0.intent)
                if agent.step_delay_sec > 0:
                    time.sleep(max(agent.step_delay_sec, 1.5))
            plan.advance_current(f"Launched {cur0.target_app}")
    elif agent.auto_launch_app and target_app_names:
        resolved_bundle = resolve_target_app_bundle(agent.driver, target_app_names[0], installed_apps)
        if resolved_bundle:
            expected_app_bundles.add(resolved_bundle)
            fg_bundle, _ = agent.driver.get_foreground_app()
            if fg_bundle != resolved_bundle:
                agent.driver.start_app(resolved_bundle)
                agent._emit("app_launch", bundle_name=resolved_bundle, app_query=target_app_names[0])
                if agent.step_delay_sec > 0:
                    time.sleep(max(agent.step_delay_sec, 1.5))

    # Fallback multi-app resolution when not planned by LLM
    if not plan.planned_by_llm and installed_apps and target_app_names and expected_app_bundles:
        for app_name in target_app_names:
            extra_b = resolve_target_app_bundle(agent.driver, app_name, installed_apps)
            if extra_b:
                expected_app_bundles.add(extra_b)

    desired_input_text = extract_input_text_from_goal(goal)
    multi_phase_legacy = (not plan.planned_by_llm) and is_multi_phase_goal(goal)
    active_subgoal = ""
    subgoal_steps = 0
    memory = WorkingMemory()
    if initial_memory:
        memory.update(initial_memory)
    lease = SystemTwoLease()
    nav_guard = NavigationGuard(launcher_bundles=agent.LAUNCHER_BUNDLES)
    steps: list[StepTrace] = []
    visited_fps: set[str] = set()
    visited_targets: list[str] = []
    ineffective_by_fp: dict[str, set[int]] = {}
    unchanged_streak = 0
    scroll_streak = 0
    success = False
    stop_reason = "max_steps_reached"

    if agent.trace_dir is not None:
        agent.trace_dir.mkdir(parents=True, exist_ok=True)
        (agent.trace_dir / "trace.jsonl").write_text("", encoding="utf-8")

    for step_num in range(1, agent.max_steps + 1):
        if agent.brain == "grid_vlm":
            screen, shot_path, obs_ms = agent._observe_grid_only(step_num)
        elif agent.brain == "ocr_hybrid":
            screen, shot_path, obs_ms = agent._observe_ocr_only(step_num)
        else:
            screen, obs_ms = agent._observe()
            shot_path = agent._save_step_screenshot(step_num)
        visited_fps.add(screen.fingerprint)
        nav_guard.observe(screen)

        if steps:
            prev_step = steps[-1]
            if prev_step.action.action in {
                ActionType.SCROLL_DOWN,
                ActionType.SCROLL_UP,
                ActionType.SWIPE_LEFT,
                ActionType.SWIPE_RIGHT,
            }:
                scroll_streak += 1
            else:
                scroll_streak = 0
            if (
                prev_step.action.action != ActionType.WAIT
                and prev_step.screen_fingerprint == screen.fingerprint
            ):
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

        # Resolve active structured PlanStep (skip already-satisfied LAUNCH steps)
        cur_plan_step: PlanStep | None = plan.current_step() if plan.planned_by_llm else None
        while (
            cur_plan_step is not None
            and cur_plan_step.kind == StepKind.LAUNCH
            and cur_plan_step.target_app
            and screen.foreground_bundle == cur_plan_step.target_app
        ):
            plan.advance_current(f"Already in {cur_plan_step.target_app}")
            cur_plan_step = plan.current_step()

        step_wait_sec = (
            cur_plan_step.wait_sec
            if (cur_plan_step is not None and cur_plan_step.wait_sec is not None)
            else wait_sec
        )
        agent._active_goal_wait_sec = step_wait_sec

        jev_in_tok = 0
        llm_in_tok = 0
        llm_out_tok = 0
        decide_ms = 0.0
        server_decide_ms: float | None = None
        action: AgentAction | None = None

        # ------------------------------------------------------------------
        # Path A: Deterministic Cross-App LAUNCH Step (0 tokens, 0ms decision)
        # ------------------------------------------------------------------
        if (
            cur_plan_step is not None
            and cur_plan_step.kind == StepKind.LAUNCH
            and cur_plan_step.target_app
        ):
            action = AgentAction(
                action=ActionType.OPEN_APP,
                bundle_name=cur_plan_step.target_app,
                confidence=1.0,
                source="planner",
                note=f"Plan step #{cur_plan_step.id}: {cur_plan_step.intent}",
            )
            plan.advance_current(f"Launched {cur_plan_step.target_app}")
            agent._emit(
                "plan_step_done",
                step=step_num,
                step_id=cur_plan_step.id,
                intent=cur_plan_step.intent,
                result=cur_plan_step.result,
            )

        # ------------------------------------------------------------------
        # Path B: Pure Grid VLM / Pure LLM Brains
        # ------------------------------------------------------------------
        elif agent.brain == "grid_vlm":
            assert shot_path is not None
            action, llm_dec = agent._decide_with_grid_vlm(
                mode="goal",
                goal=goal,
                screen=screen,
                steps=steps,
                grid_shot_path=shot_path,
            )
            llm_in_tok = llm_dec.input_tokens
            llm_out_tok = llm_dec.output_tokens
            decide_ms = llm_dec.latency_ms
            server_decide_ms = llm_dec.server_latency_ms
        elif agent.brain == "llm":
            need_vis = screen.needs_visual_fallback or unchanged_streak >= 2
            if need_vis and not shot_path:
                shot_path = agent._capture_ondemand_screenshot(step_num)
            action, llm_dec = agent._decide_with_llm(
                mode="goal",
                goal=goal,
                screen=screen,
                steps=steps,
                installed_apps=installed_apps,
                shot_path=shot_path,
                working_memory=memory,
                force_vision=need_vis,
                role="executor",
                expected_app_bundles=expected_app_bundles,
                session_summary=session_summary,
            )
            llm_in_tok = llm_dec.input_tokens
            llm_out_tok = llm_dec.output_tokens
            decide_ms = llm_dec.latency_ms
            server_decide_ms = llm_dec.server_latency_ms

        # ------------------------------------------------------------------
        # Path C: System Two (LLM) Direct Routing by Capability Boundary / Checkpoint / Lease
        # ------------------------------------------------------------------
        elif agent.brain == "hybrid" and agent.llm is not None and _should_route_direct_to_llm(
            plan=plan,
            cur_plan_step=cur_plan_step,
            lease=lease,
            multi_phase_legacy=multi_phase_legacy,
            active_subgoal=active_subgoal,
            subgoal_steps=subgoal_steps,
            step_num=step_num,
            steps=steps,
            screen=screen,
        ):
            hint_label, is_lease_step = _emit_direct_llm_reason(
                agent=agent,
                step_num=step_num,
                plan=plan,
                cur_plan_step=cur_plan_step,
                lease=lease,
                active_subgoal=active_subgoal,
                subgoal_steps=subgoal_steps,
            )
            need_vis = screen.needs_visual_fallback or unchanged_streak >= 2
            if need_vis and not shot_path:
                shot_path = agent._capture_ondemand_screenshot(step_num)
            action, llm_dec = agent._decide_with_llm(
                mode="goal",
                goal=goal,
                screen=screen,
                steps=steps,
                installed_apps=installed_apps,
                shot_path=shot_path,
                hybrid_hint=hint_label,
                working_memory=memory,
                plan_steps=plan.to_compact_list() if plan.planned_by_llm else None,
                force_vision=need_vis,
                role="manager",
                expected_app_bundles=expected_app_bundles,
                session_summary=session_summary,
            )
            if llm_dec.step_status == "done" and llm_dec.step_result:
                agent.context_manager.learn_from_step(screen.foreground_bundle, llm_dec.step_result)
            subgoal_steps = 0
            _apply_llm_plan_updates(
                agent=agent, step_num=step_num, plan=plan, memory=memory, llm_dec=llm_dec
            )
            if not plan.planned_by_llm:
                if llm_dec.subgoal and not _is_redundant_back_subgoal(action, screen, llm_dec.subgoal):
                    active_subgoal = llm_dec.subgoal
                    agent._emit("subgoal", step=step_num, subgoal=active_subgoal)
                elif _is_redundant_back_subgoal(action, screen, llm_dec.subgoal):
                    active_subgoal = ""
            if action.action == ActionType.DONE:
                lease.on_llm_decision("jev")
            else:
                if not is_lease_step:
                    lease.consecutive_llm_steps = 1
                lease.on_llm_decision(llm_dec.handoff, reason=llm_dec.reasoning)
            llm_in_tok = llm_dec.input_tokens
            llm_out_tok = llm_dec.output_tokens
            decide_ms = llm_dec.latency_ms
            server_decide_ms = llm_dec.server_latency_ms

        # ------------------------------------------------------------------
        # Path D: System One (Jev) Primary Execution + 3-Signal Router + Failover
        # ------------------------------------------------------------------
        else:
            assert agent.jev is not None
            if cur_plan_step is not None:
                effective_goal = cur_plan_step.intent
                cur_plan_step.attempts += 1
                step_input_text = cur_plan_step.input_text
            else:
                effective_goal = active_subgoal or goal
                subgoal_steps += 1
                step_input_text = (
                    extract_input_text_from_goal(active_subgoal)
                    if active_subgoal
                    else desired_input_text
                )

            on_launcher = screen.foreground_bundle in agent.LAUNCHER_BUNDLES
            warning = agent._unchanged_screen_warning(steps, screen)
            excluded_idxs = ineffective_by_fp.get(screen.fingerprint, set())
            editable_els = [
                el for el in screen.elements if el.editable and el.index not in excluded_idxs
            ]
            already_typed = bool(
                step_input_text
                and any(step_input_text in (el.text or "") for el in screen.elements if el.editable)
            )
            need_input = bool(step_input_text and editable_els and not already_typed)
            need_search_bar = bool(step_input_text and not already_typed)

            # Single-pass diverse interactive candidate pruning (zero 2-stage HTTP roundtrips)
            target_budget = 12 if warning else 11
            interactive_criteria = build_interactive_criteria(
                screen,
                max_items=target_budget,
                goal=effective_goal,
                visited_targets=visited_targets,
                excluded_indices=excluded_idxs,
                boost_search_ui=need_search_bar,
                compact=True,
            )

            in_loop_step = cur_plan_step is not None and cur_plan_step.kind == StepKind.LOOP
            in_expected_app = bool(
                not on_launcher
                and (not expected_app_bundles or screen.foreground_bundle in expected_app_bundles)
            )
            action_criteria: dict[str, str] = {
                ActionType.TAP.value: "Tap target element",
                ActionType.SCROLL_DOWN.value: "Scroll down",
            }
            if not (in_loop_step and unchanged_streak == 0):
                action_criteria[ActionType.SCROLL_UP.value] = "Scroll up"
            if need_input and step_input_text:
                action_criteria[ActionType.TYPE_TEXT.value] = f"Type '{step_input_text[:16]}'"
            has_later_plan_steps = (
                plan.planned_by_llm
                and cur_plan_step is not None
                and any(s.id > cur_plan_step.id and s.status == "pending" for s in plan.steps)
            )
            if (
                not (step_num == 1 and on_launcher)
                and not (multi_phase_legacy and active_subgoal)
                and not has_later_plan_steps
                and not in_loop_step
            ):
                action_criteria[ActionType.DONE.value] = "Done; goal achieved"
            if not on_launcher:
                # Universal Root-Back Prevention: don't even offer BACK to Jev at app root when still inside an expected app!
                at_expected_root = (
                    screen.foreground_bundle in expected_app_bundles
                    and nav_guard.is_at_app_root(screen)
                )
                if not at_expected_root and not (in_loop_step and unchanged_streak == 0):
                    action_criteria[ActionType.BACK.value] = "Go back"
                if (not in_expected_app or unchanged_streak >= 1) and not in_loop_step:
                    action_criteria[ActionType.HOME.value] = "Go home screen"
                if step_wait_sec is not None:
                    prev_was_scroll = bool(
                        steps and steps[-1].action.action in {ActionType.SCROLL_DOWN, ActionType.SCROLL_UP}
                    )
                    action_criteria[ActionType.WAIT.value] = (
                        f"Wait {step_wait_sec:g}s" + (" after scroll" if prev_was_scroll else "")
                    )
            if installed_apps and on_launcher:
                action_criteria[ActionType.OPEN_APP.value] = "Launch app"

            if not interactive_criteria:
                action_criteria.pop(ActionType.TAP.value, None)

            app_criteria = (
                build_app_criteria(installed_apps, effective_goal, max_items=4, compact=True)
                if (installed_apps and ActionType.OPEN_APP.value in action_criteria)
                else {}
            )

            repeat_hint = " Avoid repeat." if warning else ""
            questions: dict[str, dict[str, Any]] = {
                "action": make_choice(
                    f"Goal: {effective_goal}. Pick best action.{repeat_hint}",
                    action_criteria,
                ),
            }
            if len(interactive_criteria) >= 2:
                questions["target"] = make_choice(
                    f"Goal: {effective_goal}. Pick element index.{repeat_hint}",
                    interactive_criteria,
                )
            if len(app_criteria) >= 2:
                questions["app"] = make_choice(
                    f"Goal: {effective_goal}. Pick app bundle.",
                    app_criteria,
                )

            prio_indices = {int(k) for k in interactive_criteria if k.isdigit()}
            screen_state_str = screen.to_jev_state(
                max_elements=14,
                max_text_len=16,
                priority_indices=prio_indices,
            )

            state_payload: dict[str, Any] = {
                "goal": effective_goal[:72],
                "screen": screen_state_str,
            }
            recent_compact = agent._compact_recent_actions_for_jev(steps, limit=2)
            if recent_compact:
                state_payload["recent_actions"] = recent_compact
            if cur_plan_step is not None and cur_plan_step.kind == StepKind.LOOP:
                state_payload["loop_progress"] = f"{cur_plan_step.completed_count}/{cur_plan_step.target_count}"
            mem_for_jev = memory.summary_for_jev()
            if mem_for_jev:
                state_payload["working_memory"] = mem_for_jev
            if warning:
                state_payload["last_action_warning"] = warning

            chosen_act = ActionType.WAIT
            conf = 0.0
            prob_margin: float | None = None
            target_idx: int | None = None
            bundle_name: str | None = None
            typed_text: str | None = None
            jev_failover_err: str | None = None

            try:
                jev_resp = agent._call_jev(state_payload, questions, shot_path)
                jev_in_tok = jev_resp.input_tokens
                decide_ms = jev_resp.latency_ms
                server_decide_ms = jev_resp.server_latency_ms

                act_res = jev_resp.choices.get("action")
                chosen_act = (
                    ActionType(act_res.choice)
                    if act_res and act_res.choice in ActionType._value2member_map_
                    else ActionType.WAIT
                )
                conf = act_res.confidence if act_res else 0.0
                prob_margin = _compute_top2_margin(act_res.probabilities if act_res else None)

                if chosen_act in {ActionType.TAP, ActionType.TYPE_TEXT}:
                    if "target" in jev_resp.choices:
                        t_res = jev_resp.choices["target"]
                        if t_res.choice.isdigit():
                            target_idx = int(t_res.choice)
                            conf = min(conf, t_res.confidence)
                    elif len(interactive_criteria) == 1:
                        target_idx = int(next(iter(interactive_criteria)))

                    if chosen_act == ActionType.TYPE_TEXT:
                        typed_text = step_input_text
                        picked = screen.find_by_index(target_idx) if target_idx is not None else None
                        if (picked is None or not picked.editable) and editable_els:
                            target_idx = editable_els[0].index
                    elif chosen_act == ActionType.TAP and need_input and target_idx is not None:
                        picked = screen.find_by_index(target_idx)
                        if picked is not None and picked.editable and len(editable_els) == 1:
                            chosen_act = ActionType.TYPE_TEXT
                            typed_text = step_input_text
                elif chosen_act == ActionType.OPEN_APP:
                    if "app" in jev_resp.choices:
                        bundle_name = jev_resp.choices["app"].choice
                    elif len(app_criteria) == 1:
                        bundle_name = next(iter(app_criteria))
            except JevClientError as exc:
                if agent.brain in {"hybrid", "ocr_hybrid"} and agent.llm is not None:
                    jev_failover_err = str(exc)[:140]
                else:
                    raise

            # Evaluate 3-signal EscalationRouter
            step_budget_exceeded = bool(
                cur_plan_step is not None
                and cur_plan_step.kind != StepKind.LOOP
                and cur_plan_step.attempts >= cur_plan_step.step_budget
            )
            if jev_failover_err is not None:
                escalate_reasons = [f"jev_failover({jev_failover_err})"]
                request_vision = screen.needs_visual_fallback or unchanged_streak >= 2
            elif agent.brain in {"hybrid", "ocr_hybrid"}:
                esc = agent.router.evaluate(
                    mode="goal",
                    screen=screen,
                    chosen_act=chosen_act,
                    conf=conf,
                    hybrid_conf_threshold=agent.hybrid_conf_threshold,
                    unchanged_streak=unchanged_streak,
                    scroll_streak=scroll_streak,
                    need_input=need_input,
                    need_search_bar=need_search_bar,
                    has_top_search_candidate=any(
                        is_top_search_candidate(el, screen) for el in screen.elements
                    ),
                    expected_app_bundles=expected_app_bundles,
                    launcher_bundles=agent.LAUNCHER_BUNDLES,
                    action_history=(
                        None
                        if (cur_plan_step is not None and cur_plan_step.kind == StepKind.LOOP)
                        else [(s.action.action.value, s.action.source) for s in steps]
                    ),
                    step_budget_exceeded=step_budget_exceeded,
                    prob_margin=prob_margin,
                )
                escalate_reasons = esc.reasons
                request_vision = esc.request_vision
            else:
                escalate_reasons = []
                request_vision = False

            # Root-Back invariant check on Jev candidate before executing
            jev_candidate_action = AgentAction(
                action=chosen_act,
                target_index=target_idx,
                text=typed_text,
                bundle_name=bundle_name,
                confidence=conf,
                source="jev",
            )
            if nav_guard.would_exit_expected_app(
                jev_candidate_action,
                screen,
                expected_app_bundles=expected_app_bundles,
            ):
                if agent.brain in {"hybrid", "ocr_hybrid"} and agent.llm is not None:
                    escalate_reasons.append("root_back_blocked")
                    agent._emit(
                        "guard_blocked",
                        step=step_num,
                        reason=f"Blocked BACK at root of {screen.foreground_bundle} -> escalating to LLM",
                    )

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
                hint_parts = list(escalate_reasons)
                if jev_failover_err is None:
                    hint_parts.append(
                        f"jev_candidate={chosen_act.value}(idx={target_idx},bundle={bundle_name},conf={conf:.2f})"
                    )
                if need_search_bar and step_input_text:
                    hint_parts.append(f"goal_requires_search_text={step_input_text!r}")
                hybrid_hint_str = "; ".join(hint_parts)

                try:
                    if agent.brain == "ocr_hybrid" and shot_path:
                        base_dir = agent.trace_dir or Path("traces") / "ocr_tmp"
                        grid_shot = base_dir / "screenshots" / f"step_{step_num:02d}_grid.jpg"
                        draw_grid_overlay(
                            Path(shot_path), grid_shot, cols=agent.grid_cols, rows=agent.grid_rows
                        )
                        action, llm_dec = agent._decide_with_grid_vlm(
                            mode="goal",
                            goal=goal,
                            screen=screen,
                            steps=steps,
                            grid_shot_path=str(grid_shot),
                        )
                        action.note = f"[{'|'.join(escalate_reasons)}] {action.note}".strip()
                    else:
                        esc_role = "manager" if step_budget_exceeded else "executor"
                        action, llm_dec = agent._decide_with_llm(
                            mode="goal",
                            goal=goal,
                            screen=screen,
                            steps=steps,
                            installed_apps=installed_apps,
                            shot_path=shot_path,
                            hybrid_hint=hybrid_hint_str,
                            working_memory=memory,
                            plan_steps=plan.to_compact_list() if plan.planned_by_llm else None,
                            force_vision=request_vision,
                            role=esc_role,
                            expected_app_bundles=expected_app_bundles,
                            session_summary=session_summary,
                        )
                        if llm_dec.step_status == "done" and llm_dec.step_result:
                            agent.context_manager.learn_from_step(screen.foreground_bundle, llm_dec.step_result)
                    if (
                        action.action == ActionType.TAP
                        and need_input
                        and len(editable_els) == 1
                        and action.target_index is not None
                    ):
                        picked_llm = screen.find_by_index(action.target_index)
                        if picked_llm is not None and picked_llm.editable:
                            action.action = ActionType.TYPE_TEXT
                            action.text = step_input_text

                    subgoal_steps = 0
                    _apply_llm_plan_updates(
                        agent=agent, step_num=step_num, plan=plan, memory=memory, llm_dec=llm_dec
                    )
                    if not plan.planned_by_llm:
                        if llm_dec.subgoal and not _is_redundant_back_subgoal(action, screen, llm_dec.subgoal):
                            active_subgoal = llm_dec.subgoal
                            agent._emit("subgoal", step=step_num, subgoal=active_subgoal)
                        elif _is_redundant_back_subgoal(action, screen, llm_dec.subgoal):
                            active_subgoal = ""
                    if action.action == ActionType.DONE:
                        lease.on_llm_decision("jev")
                    else:
                        lease.consecutive_llm_steps = 1
                        lease.on_llm_decision(llm_dec.handoff, reason=llm_dec.reasoning)
                    llm_in_tok = llm_dec.input_tokens
                    llm_out_tok = llm_dec.output_tokens
                    decide_ms += llm_dec.latency_ms
                    if llm_dec.server_latency_ms is not None:
                        server_decide_ms = (server_decide_ms or 0.0) + llm_dec.server_latency_ms
                except LLMClientError as llm_err:
                    if jev_failover_err is not None:
                        raise
                    lease.on_jev_step()
                    action = AgentAction(
                        action=chosen_act,
                        target_index=target_idx,
                        text=typed_text,
                        bundle_name=bundle_name,
                        confidence=conf,
                        source="jev",
                        note=f"[llm_fallback_failed: {str(llm_err)[:80]}]",
                    )
            else:
                lease.on_jev_step()
                action = jev_candidate_action
                if (
                    unchanged_streak >= 2
                    and not on_launcher
                    and action.action == ActionType.TAP
                    and (action.target_index in excluded_idxs or action.confidence < 0.35)
                ):
                    action = AgentAction(
                        action=ActionType.BACK,
                        confidence=1.0,
                        source="guard",
                        note=f"Auto BACK after {unchanged_streak} unchanged steps (low_conf={conf:.2f})",
                    )

        assert action is not None

        # Final universal Root-Back safety check (protects pure-jev & LLM alike from popping out of expected app)
        if nav_guard.would_exit_expected_app(
            action,
            screen,
            expected_app_bundles=expected_app_bundles,
        ):
            agent._emit(
                "guard_blocked",
                step=step_num,
                reason=f"Blocked BACK at root of {screen.foreground_bundle} (converted to SCROLL_UP)",
            )
            action = AgentAction(
                action=ActionType.SCROLL_UP,
                confidence=1.0,
                source="guard",
                note=f"NavigationGuard blocked root BACK on {screen.foreground_bundle}",
            )

        if action.action == ActionType.OPEN_APP and action.bundle_name:
            expected_app_bundles.add(action.bundle_name)
        if action.action == ActionType.TAP and action.target_index is not None:
            el = screen.find_by_index(action.target_index)
            if el:
                visited_targets.append(el.to_brief_label())

        total_jev_tokens += jev_in_tok
        total_llm_tokens += llm_in_tok + llm_out_tok

        nav_guard.record_action(action)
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
            shot_path=shot_path,
        )

        # Deterministic post-execution advancement for PlanStep (INPUT / LOOP)
        if plan.planned_by_llm and cur_plan_step is not None and cur_plan_step.status == "in_progress":
            if cur_plan_step.kind == StepKind.INPUT and action.action == ActionType.TYPE_TEXT:
                plan.advance_current(f"Typed {action.text!r}")
                agent._emit(
                    "plan_step_done",
                    step=step_num,
                    step_id=cur_plan_step.id,
                    intent=cur_plan_step.intent,
                    result=cur_plan_step.result,
                )
            elif cur_plan_step.kind == StepKind.LOOP:
                iter_done = (
                    action.action == ActionType.WAIT
                    if cur_plan_step.wait_sec is not None
                    else action.action in {
                        ActionType.SCROLL_DOWN,
                        ActionType.SCROLL_UP,
                        ActionType.SWIPE_LEFT,
                        ActionType.SWIPE_RIGHT,
                    }
                )
                if iter_done and plan.record_loop_iteration():
                    agent._emit(
                        "plan_step_done",
                        step=step_num,
                        step_id=cur_plan_step.id,
                        intent=cur_plan_step.intent,
                        result=cur_plan_step.result,
                    )
                    if plan.all_done():
                        success = True
                        stop_reason = "goal_completed"
                        break

        if action.action == ActionType.DONE:
            success = True
            stop_reason = "goal_completed"
            break

        if agent.step_delay_sec > 0:
            launched_app = action.action == ActionType.OPEN_APP or (
                screen.foreground_bundle in agent.LAUNCHER_BUNDLES
                and action.action == ActionType.TAP
            )
            time.sleep(max(agent.step_delay_sec, 1.2) if launched_app else agent.step_delay_sec)

    avg_d, avg_srv = _compute_avg_latencies(steps)
    result = RunResult(
        mode="goal",
        brain=agent.brain,
        goal=goal,
        success=success,
        stop_reason=stop_reason,
        steps=steps,
        visited_screens=len(visited_fps),
        total_input_tokens=total_jev_tokens,
        total_llm_tokens=total_llm_tokens,
        avg_decide_ms=avg_d,
        avg_server_decide_ms=avg_srv,
    )
    if agent.trace_dir is not None:
        write_run_artifacts(result, agent.trace_dir)
    return result


def _should_route_direct_to_llm(
    *,
    plan: PlanState,
    cur_plan_step: PlanStep | None,
    lease: SystemTwoLease,
    multi_phase_legacy: bool,
    active_subgoal: str,
    subgoal_steps: int,
    step_num: int,
    steps: list[StepTrace],
    screen: NormalizedScreen,
) -> bool:
    """Capability-boundary routing decision for System Two (LLM)."""
    if lease.is_active():
        return True
    if plan.planned_by_llm and cur_plan_step is not None:
        # Cognitive steps always go directly to System Two (zero wasted Jev calls)
        if cur_plan_step.kind in {StepKind.EXTRACT, StepKind.WRITE}:
            return True
        # When Jev tapped/navigated onto a new screen during NAVIGATE, let Manager verify
        # if we arrived at the target page and advance to the next PlanStep
        if (
            cur_plan_step.kind == StepKind.NAVIGATE
            and steps
            and steps[-1].action.source == "jev"
            and steps[-1].action.action in {ActionType.TAP, ActionType.TYPE_TEXT, ActionType.PRESS_ENTER}
            and steps[-1].screen_fingerprint != screen.fingerprint
        ):
            return True
        return False

    # Legacy fallback when LLM does not provide structured plan()
    if multi_phase_legacy and step_num == 1:
        return True
    if (
        multi_phase_legacy
        and bool(active_subgoal)
        and bool(steps)
        and steps[-1].action.source == "jev"
        and steps[-1].action.action in {ActionType.TAP, ActionType.OPEN_APP, ActionType.TYPE_TEXT}
        and steps[-1].screen_fingerprint != screen.fingerprint
    ):
        return True
    if multi_phase_legacy and bool(active_subgoal) and subgoal_steps >= 3:
        return True
    return False


def _emit_direct_llm_reason(
    *,
    agent: HarmonyMobileJevAgent,
    step_num: int,
    plan: PlanState,
    cur_plan_step: PlanStep | None,
    lease: SystemTwoLease,
    active_subgoal: str,
    subgoal_steps: int,
) -> tuple[str, bool]:
    if lease.is_active():
        mgr_reason = lease.consume()
        agent._emit(
            "llm_continue",
            step=step_num,
            reason=mgr_reason,
            consecutive=lease.consecutive_llm_steps,
            remaining=lease.remaining_steps,
        )
        return f"llm_lease({mgr_reason})", True

    if plan.planned_by_llm and cur_plan_step is not None:
        if cur_plan_step.kind in {StepKind.EXTRACT, StepKind.WRITE}:
            agent._emit(
                "manager_plan",
                step=step_num,
                reason=f"Plan step #{cur_plan_step.id} [{cur_plan_step.kind.value}]: {cur_plan_step.intent}",
            )
            return (
                f"plan_step(#{cur_plan_step.id} {cur_plan_step.kind.value}: {cur_plan_step.intent}; "
                "complete this cognitive step and set step_status='done' + step_result when satisfied)"
            ), False
        agent._emit(
            "manager_plan",
            step=step_num,
            reason=f"检查 Plan step #{cur_plan_step.id} ({cur_plan_step.intent}) 是否已到达目标页",
        )
        return (
            f"plan_checkpoint(#{cur_plan_step.id} {cur_plan_step.intent}; "
            "if arrived, mark step_status='done' and perform next step or extract visible facts)"
        ), False

    if step_num == 1:
        agent._emit("manager_plan", step=step_num, reason="分解多阶段任务并下发首步子目标")
        return (
            "manager_plan(init: decompose multi-phase goal, extract any already-visible facts into memory, "
            "and set atomic `subgoal` for Jev)"
        ), False
    if subgoal_steps >= 3:
        agent._emit("manager_plan", step=step_num, reason=f"子目标执行{subgoal_steps}步未切换，Manager 重新规划")
        return (
            f"manager_plan(replan: Jev spent {subgoal_steps} steps on subgoal={active_subgoal!r}; "
            "update memory and issue a clearer atomic `subgoal`)"
        ), False
    agent._emit("manager_plan", step=step_num, reason="已进入新页面，Manager 提取信息并下发下一子目标")
    return (
        f"manager_plan(checkpoint: Jev completed action toward subgoal={active_subgoal!r}; "
        "extract visible facts into memory, advance phase, and set next atomic `subgoal`)"
    ), False
