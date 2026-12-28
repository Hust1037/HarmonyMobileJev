"""Pluggable single-action executor backends (`JevBackend` and `LlmBackend`)."""

from __future__ import annotations

import re
import uuid
from typing import TYPE_CHECKING, Any

from ..cognition.criteria import (
    build_jev_candidates,
    resolve_jev_max_candidates,
    resolve_jev_max_elements,
)
from ..cognition.jev_client import JevClientError, make_choice
from ..cognition.jev_prompts import (
    BLOCKED_CRITERION_TEXT,
    build_jev_action_instructions,
    build_jev_progress_note,
    build_jev_target_instructions,
    extract_global_constraints,
)
from ..cognition.llm_client import LLMClientError
from ..cognition.router import ProgressWatchdog
from ..core.intent import extract_input_text_from_goal, extract_target_literals, literal_matches_text
from ..core.models import (
    ActionType,
    AgentAction,
    NormalizedScreen,
    compute_page_signature,
)
from ..core.screen_format import apply_borrowed_jev_label, infer_borrowed_text_map

_BACK_SUBGOAL_RE = re.compile(
    r"(?:返回|上一页|后退|退回|退出|关闭|取消|关掉|收起|\b(?:back|return|close|dismiss|exit|cancel)\b)",
    re.IGNORECASE,
)
_CONDITIONAL_SUBGOAL_RE = re.compile(
    r"^(?:如果|假如|若|当|如遇)|^if\s+(?:a\s+)?(?:popup|dialog|login|permission|overlay)",
    re.IGNORECASE,
)
_POPUP_SCREEN_CUE_RE = re.compile(
    r"(?:登录|放弃|取消|关闭|跳过|允许|拒绝|同意|稍后|广告|不再提示|暂不|以后再说|login|cancel|close|skip|allow|deny|dismiss)",
    re.IGNORECASE,
)
from .jev_ranking import (
    BackendDecision,
    JevRanking,
    _excluded_targets,
    build_jev_ranking,
    build_jev_raw_action,
    compare_screens,
    datetime_ms,
    describe_action_for_ledger,
    evaluate_jev_confidence_gate,
    format_screen_diff,
    resolve_jev_chosen_target,
    resolve_ranked_pick,
    stable_element_identity,
)

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent
    from .run_state import RunState


class JevBackend:
    """Stateless single-action executor powered by the Jev choice model."""

    name = "jev"

    def decide(
        self,
        *,
        agent: HarmonyMobileJevAgent,
        state: RunState,
        screen: NormalizedScreen,
        subgoal: str,
        input_text: str | None,
        step_num: int,
        shot_path: str | None,
        allow_input_extract: bool = True,
    ) -> BackendDecision:
        served = datetime_ms()
        if agent.jev is None:
            return BackendDecision(
                backend=self.name,
                error="Jev client is not configured",
                abstain=True,
                abstain_reason="unsupported",
            )

        if allow_input_extract:
            input_text = input_text or extract_input_text_from_goal(subgoal)
        excluded = _excluded_targets(state, screen, subgoal=subgoal)
        visited_targets = [s.target_label for s in state.steps if s.target_label]
        editable_els = [e for e in screen.elements if e.editable and e.index not in excluded]
        need_input = bool(input_text and editable_els)

        max_items = resolve_jev_max_candidates()
        interactive_criteria = build_jev_candidates(
            screen,
            max_items=max_items,
            goal=subgoal,
            visited_targets=visited_targets,
            excluded_indices=excluded,
            compact=True,
            max_text_len=36,
        )

        cache_key = (
            subgoal,
            screen.fingerprint,
            compute_page_signature(screen),
            input_text or "",
        )
        if (
            getattr(agent, "jev_reuse", False)
            and getattr(agent, "jev_ranking_cache", False)
            and not need_input
        ):
            entry = state.jev_ranking_cache.get(cache_key)
            if entry is not None and entry.reuses < int(getattr(agent, "jev_reuse_max", 2)):
                pick = resolve_ranked_pick(
                    entry,
                    screen=screen,
                    excluded=excluded,
                    extra_tried=entry.tried_stable_ids,
                )
                if pick is not None:
                    idx, prob = pick
                    el = screen.find_by_index(idx)
                    if el is not None:
                        min_conf_override = float(getattr(agent, "jev_min_confidence", 0.0) or 0.0)
                        enforce_calibrated = bool(
                            min_conf_override > 0.0
                            or (getattr(agent, "brain", "") == "hybrid" and getattr(agent, "llm", None) is not None)
                        )
                        gate_abstain = None
                        if enforce_calibrated:
                            base_thresh = (
                                min_conf_override
                                if min_conf_override > 0.0
                                else float(getattr(agent, "hybrid_conf_threshold", 0.35) or 0.35)
                            )
                            act_conf_cached = float(entry.action_probs.get(ActionType.TAP.value, prob))
                            rem_probs = {
                                f"k{i}": float(p)
                                for i, (sid, p) in enumerate(entry.ranked)
                                if sid not in entry.tried_stable_ids
                            }
                            if not rem_probs:
                                rem_probs = {str(idx): float(prob)}
                            dense_cells = ProgressWatchdog.count_homogeneous_grid_cells(screen)
                            gate_abstain, _, _ = evaluate_jev_confidence_gate(
                                chosen_act=ActionType.TAP.value,
                                act_conf=act_conf_cached,
                                action_probs=entry.action_probs,
                                target_conf=float(prob),
                                target_probs=rem_probs,
                                target_count=max(2, len(rem_probs)),
                                picked_element=el,
                                dense_grid_cells=dense_cells,
                                base_thresh=base_thresh,
                            )
                        if gate_abstain is None:
                            entry.reuses += 1
                            entry.tried_stable_ids.add(stable_element_identity(el, screen))
                            state.metrics["jev_reused_steps"] = (
                                int(state.metrics.get("jev_reused_steps", 0)) + 1
                            )
                            state.last_decision_source = "jev_reused"
                            return BackendDecision(
                                action=AgentAction(
                                    action=ActionType.TAP,
                                    target_index=idx,
                                    confidence=prob,
                                    source="jev",
                                    note=f"jev_reuse:{subgoal[:32]}"[:80],
                                ),
                                backend=self.name,
                                abstain=False,
                                confidence=prob,
                                confidence_raw=prob,
                                selected_label=el.to_jev_label(max_text_len=24),
                                latency_ms=0.0,
                                jev_tokens=0,
                                description=f"Jev ranking reused (#{entry.reuses}) target={idx}",
                                raw_action={
                                    "action": ActionType.TAP.value,
                                    "target_index": idx,
                                    "confidence": prob,
                                    "reused": True,
                                    "reuse_of_step": entry.created_step,
                                },
                            )

        literal_tokens = extract_target_literals(subgoal)
        literal_missing_diag = False
        if literal_tokens and interactive_criteria and not need_input:
            label_blob = " ".join(interactive_criteria.values())
            literal_missing_diag = not any(literal_matches_text(tok, label_blob) for tok in literal_tokens)

        single_choice = bool(getattr(agent, "jev_single_choice", False) and interactive_criteria)
        allow_long_press = bool(re.search(r"(?:长按|long[\s_-]*press)", subgoal, re.IGNORECASE))
        constraints = extract_global_constraints(state.goal, subgoal)
        progress_note = build_jev_progress_note(state.steps, screen, state.action_history)

        action_criteria: dict[str, str] = {}
        if single_choice:
            sc_cap = min(len(interactive_criteria), 248)
            for idx_str, desc in list(interactive_criteria.items())[:sc_cap]:
                el_obj = screen.find_by_index(int(idx_str)) if idx_str.isdigit() else None
                if need_input and el_obj is not None and el_obj.editable:
                    action_criteria[f"type:{idx_str}"] = f"type_into [{idx_str}] {desc[:52]} text='{input_text[:16]}'"
                elif allow_long_press and el_obj is not None:
                    action_criteria[f"long_press:{idx_str}"] = f"long_press [{idx_str}] {desc[:64]}"
                else:
                    action_criteria[f"tap:{idx_str}"] = f"tap_element [{idx_str}] {desc[:68]}"
        else:
            if interactive_criteria:
                action_criteria[ActionType.TAP.value] = "tap_element: tap one listed candidate control"
                if allow_long_press:
                    action_criteria[ActionType.LONG_PRESS.value] = "long_press: long-press a listed control"
            if need_input:
                action_criteria[ActionType.TYPE_TEXT.value] = f"type_into field with '{input_text[:16]}'"

        action_criteria[ActionType.SCROLL_DOWN.value] = "scroll down (show content further down; finger moves up)"
        action_criteria[ActionType.SCROLL_UP.value] = "scroll up (show content further up; finger moves down)"
        action_criteria[ActionType.BACK.value] = "press back (return to previous screen)"
        action_criteria["BLOCKED"] = BLOCKED_CRITERION_TEXT

        action_instructions = build_jev_action_instructions(
            subgoal,
            can_type=need_input,
            can_scroll=True,
            single_choice=single_choice,
            has_constraints=bool(constraints),
        )
        questions: dict[str, dict[str, Any]] = {
            "action": make_choice(action_instructions, action_criteria),
        }
        if not single_choice and len(interactive_criteria) >= 2:
            questions["target"] = make_choice(
                build_jev_target_instructions(),
                interactive_criteria,
            )

        prio_indices = {int(k) for k in interactive_criteria if k.isdigit()}
        has_target_q = "target" in questions
        jev_max_elements = resolve_jev_max_elements(default=22 if has_target_q else 36)
        state_payload: dict[str, Any] = {
            "goal": subgoal[:180],
            "screen": screen.to_jev_state(
                max_elements=jev_max_elements,
                max_text_len=28,
                priority_indices=prio_indices or None,
                exclude_indices=excluded or None,
            ),
        }
        if state.goal and state.goal.strip() != subgoal.strip():
            state_payload["overall_goal"] = state.goal[:180]
        if constraints:
            state_payload["goal_constraints"] = constraints
        if progress_note:
            state_payload["previous_action"] = progress_note
        if literal_missing_diag:
            state_payload["candidate_note"] = "literal_not_in_batch"
        recent = agent._compact_recent_actions_for_jev(
            state.steps,
            limit=2,
            current_fingerprint=screen.fingerprint,
            current_element_count=len(screen.elements),
            current_bundle=screen.foreground_bundle,
        )
        if recent:
            state_payload["recent_actions"] = recent
        mem = state.memory.summary_for_jev()
        if mem:
            state_payload["working_memory"] = mem
        if screen.ime_window_visible:
            state_payload["ui_mode"] = "ime_open"
        elif screen.overlay_window_visible or screen.window_count > 1:
            state_payload["ui_mode"] = "modal_open"

        req_id = uuid.uuid4().hex[:10]
        agent._emit_event(
            "jev_request",
            step=step_num,
            subgoal=subgoal,
            candidate_count=len(interactive_criteria),
            action_whitelist=sorted(action_criteria.keys()),
            request_id=req_id,
        )

        state.metrics["jev_calls"] = int(state.metrics.get("jev_calls", 0)) + 1
        try:
            jev_resp = agent._call_jev(state_payload, questions, shot_path)
        except JevClientError as exc:
            return BackendDecision(
                backend=self.name,
                error=str(exc)[:200],
                abstain=False,
                confidence=0.0,
                latency_ms=max(0.0, datetime_ms() - served),
            )
        except Exception as exc:
            return BackendDecision(
                backend=self.name,
                error=f"Jev invocation failed: {exc}"[:200],
                abstain=False,
                confidence=0.0,
                latency_ms=max(0.0, datetime_ms() - served),
            )

        act_res = jev_resp.choices.get("action")
        raw_choice = act_res.choice if act_res else ""
        chosen_act = raw_choice
        confidence = act_res.confidence if act_res else 0.0
        t_res = jev_resp.choices.get("target")
        target_probs = dict(t_res.probabilities) if t_res is not None else {}
        action_probs = dict(act_res.probabilities) if act_res is not None else {}
        ranking_on = bool(getattr(agent, "jev_ranking_cache", False))

        single_choice_target_idx: int | None = None
        if single_choice and ":" in raw_choice:
            prefix_kind, idx_part = raw_choice.split(":", 1)
            prefix_map = {
                "tap": ActionType.TAP.value,
                "type": ActionType.TYPE_TEXT.value,
                "long_press": ActionType.LONG_PRESS.value,
            }
            if prefix_kind in prefix_map and idx_part.isdigit():
                chosen_act = prefix_map[prefix_kind]
                single_choice_target_idx = int(idx_part)
                target_probs = {
                    k.split(":", 1)[1]: float(v)
                    for k, v in action_probs.items()
                    if ":" in k and k.split(":", 1)[1].isdigit()
                }

        confidence_raw = confidence
        act_margin: float | None = None
        target_margin: float | None = None

        def _abstain(reason: str) -> BackendDecision:
            raw = (
                build_jev_raw_action(
                    action=chosen_act,
                    target_index=None,
                    confidence=confidence,
                    ranking_on=True,
                    target_probs=target_probs,
                    action_probs=action_probs,
                    act_margin=act_margin,
                    target_margin=target_margin,
                )
                if ranking_on
                else {}
            )
            return BackendDecision(
                backend=self.name,
                abstain=True,
                abstain_reason=reason,
                confidence=confidence,
                confidence_raw=confidence_raw,
                latency_ms=jev_resp.latency_ms,
                server_latency_ms=jev_resp.server_latency_ms,
                jev_tokens=jev_resp.input_tokens,
                raw_action=raw,
            )

        if chosen_act == "BLOCKED":
            return _abstain("blocked")
        if chosen_act not in {a.value for a in ActionType}:
            return _abstain("no_action")

        if single_choice_target_idx is not None:
            picked = screen.find_by_index(single_choice_target_idx)
            if picked is None or not (picked.clickable or picked.editable):
                return _abstain("invalid_target")
            if chosen_act == ActionType.TYPE_TEXT.value and not picked.editable:
                if editable_els:
                    single_choice_target_idx = editable_els[0].index
                    picked = editable_els[0]
                else:
                    return _abstain("no_editable_target")
            target_idx = single_choice_target_idx
            selected_label = picked.to_jev_label(max_text_len=24)
            if not (picked.text or picked.hint or picked.description or "").strip():
                selected_label = apply_borrowed_jev_label(
                    selected_label, picked, infer_borrowed_text_map(screen)
                )
        else:
            target_idx, confidence, selected_label, abstain_reason = resolve_jev_chosen_target(
                chosen_act=chosen_act,
                t_res=t_res,
                interactive_criteria=interactive_criteria,
                screen=screen,
                editable_els=editable_els,
                confidence=confidence,
            )
            if abstain_reason is not None:
                return _abstain(abstain_reason)

        if (
            chosen_act == ActionType.BACK.value
            and _CONDITIONAL_SUBGOAL_RE.search(subgoal)
            and getattr(agent, "brain", "") == "hybrid"
            and getattr(agent, "llm", None) is not None
        ):
            has_popup_cues = (
                screen.overlay_window_visible
                or screen.window_count > 1
                or (
                    len(screen.elements) <= 28
                    and any(
                        _POPUP_SCREEN_CUE_RE.search(f"{el.text} {el.description}")
                        for el in screen.elements
                    )
                )
            )
            if not has_popup_cues:
                return _abstain("conditional_guard_untriggered")

        if (
            chosen_act == ActionType.BACK.value
            and getattr(agent, "brain", "") == "hybrid"
            and getattr(agent, "llm", None) is not None
            and not screen.needs_visual_fallback
            and len(interactive_criteria) >= 2
            and not _BACK_SUBGOAL_RE.search(subgoal)
        ):
            root_blocked = bool(
                state.nav_guard is not None
                and state.nav_guard.would_exit_expected_app(
                    AgentAction(action=ActionType.BACK),
                    screen,
                    expected_app_bundles=state.expected_app_bundles,
                )
            )
            if not root_blocked:
                return _abstain("semantic_back_mismatch")

        min_conf_override = float(getattr(agent, "jev_min_confidence", 0.0) or 0.0)
        enforce_calibrated = bool(
            min_conf_override > 0.0
            or (getattr(agent, "brain", "") == "hybrid" and getattr(agent, "llm", None) is not None)
        )
        if enforce_calibrated:
            base_thresh = (
                min_conf_override
                if min_conf_override > 0.0
                else float(getattr(agent, "hybrid_conf_threshold", 0.35) or 0.35)
            )
            needs_target = chosen_act in {
                ActionType.TAP.value,
                ActionType.LONG_PRESS.value,
                ActionType.TYPE_TEXT.value,
            }
            picked_el = screen.find_by_index(target_idx) if (needs_target and target_idx is not None) else None
            dense_cells = ProgressWatchdog.count_homogeneous_grid_cells(screen)
            t_conf_arg = (
                confidence_raw
                if (needs_target and single_choice_target_idx is not None)
                else (t_res.confidence if (needs_target and t_res is not None) else None)
            )
            gate_abstain, act_margin, target_margin = evaluate_jev_confidence_gate(
                chosen_act=chosen_act,
                act_conf=confidence_raw,
                action_probs=action_probs,
                target_conf=t_conf_arg,
                target_probs=(target_probs if needs_target else {}),
                target_count=(len(interactive_criteria) if needs_target else 0),
                picked_element=picked_el,
                dense_grid_cells=dense_cells,
                base_thresh=base_thresh,
            )
            if gate_abstain is not None:
                return _abstain(gate_abstain)

        if ranking_on and chosen_act == ActionType.TAP.value and target_idx is not None and not need_input:
            ranking = build_jev_ranking(
                screen=screen,
                item_key=f"{subgoal}|{input_text or ''}",
                step_num=step_num,
                target_probs=target_probs,
                action_probs=action_probs,
                chosen_target_index=target_idx,
            )
            if ranking is not None:
                state.jev_ranking_cache[cache_key] = ranking

        action = AgentAction(
            action=ActionType(chosen_act),
            target_index=target_idx,
            text=input_text if chosen_act == ActionType.TYPE_TEXT.value else None,
            confidence=confidence,
            source="jev",
            note=f"subgoal:{subgoal[:40]}"[:80],
        )
        return BackendDecision(
            action=action,
            backend=self.name,
            abstain=False,
            confidence=confidence,
            confidence_raw=confidence_raw,
            selected_label=selected_label,
            latency_ms=jev_resp.latency_ms,
            server_latency_ms=jev_resp.server_latency_ms,
            jev_tokens=jev_resp.input_tokens,
            description=f"Jev chose {chosen_act}" + (f" target={target_idx}" if target_idx is not None else ""),
            raw_action=build_jev_raw_action(
                action=chosen_act,
                target_index=target_idx,
                confidence=confidence,
                ranking_on=ranking_on,
                target_probs=target_probs,
                action_probs=action_probs,
                act_margin=act_margin,
                target_margin=target_margin,
            ),
        )


class LlmBackend:
    """Fallback single-action executor driven by the LLM (Mobilerun ExecutorAgent)."""

    name = "llm"

    def decide(
        self,
        *,
        agent: HarmonyMobileJevAgent,
        state: RunState,
        screen: NormalizedScreen,
        subgoal: str,
        input_text: str | None,
        step_num: int,
        shot_path: str | None,
        fallback_reason: str = "",
    ) -> BackendDecision:
        if agent.llm is None:
            return BackendDecision(backend=self.name, error="LLM client is not configured")
        hint = (
            f"Execute ONLY this single atomic subgoal on the current screen: {subgoal}. "
            "Choose one immediate action and target_index; do not plan multi-step sequences."
        )
        if input_text:
            hint += f" Literal input_text for TYPE_TEXT: {input_text!r}."
        if fallback_reason:
            hint += f" (fallback reason: {fallback_reason})"
            if "premature" in fallback_reason or "copy" in fallback_reason:
                hint += " Do NOT return DONE or OPEN_APP; execute LONG_PRESS or TAP on the current screen now."
        served = datetime_ms()
        try:
            action, dec = agent._decide_with_llm(
                mode="goal",
                goal=state.goal,
                screen=screen,
                steps=state.steps,
                installed_apps=state.installed_apps,
                shot_path=shot_path,
                hybrid_hint=hint,
                working_memory=state.memory,
                plan_steps=None,
                force_vision=False,
                role="executor",
                expected_app_bundles=state.expected_app_bundles,
                session_summary=state.session_summary,
            )
        except LLMClientError as exc:
            return BackendDecision(
                backend=self.name,
                error=str(exc)[:200],
                latency_ms=max(0.0, datetime_ms() - served),
            )
        if action.action == ActionType.DONE:
            return BackendDecision(
                backend=self.name,
                abstain=True,
                abstain_reason="executor_done_refused",
                confidence=0.0,
                llm_input_tokens=dec.input_tokens,
                llm_output_tokens=dec.output_tokens,
                latency_ms=dec.latency_ms,
            )
        if action.action == ActionType.TYPE_TEXT and not action.text:
            action.text = input_text
        action.source = "llm"
        return BackendDecision(
            action=action,
            backend=self.name,
            confidence=0.90,
            selected_label="",
            latency_ms=dec.latency_ms,
            server_latency_ms=dec.server_latency_ms,
            llm_input_tokens=dec.input_tokens,
            llm_output_tokens=dec.output_tokens,
            description=f"LLM chose {action.action.value}",
            thought=dec.reasoning,
            raw_action=action.to_dict(),
        )


__all__ = [
    "BackendDecision", "JevBackend", "JevRanking", "LlmBackend", "ProgressWatchdog",
    "_excluded_targets", "build_jev_ranking", "compare_screens",
    "describe_action_for_ledger", "format_screen_diff", "resolve_ranked_pick",
    "stable_element_identity",
]
