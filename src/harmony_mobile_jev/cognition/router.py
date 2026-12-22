"""Unified System One (Jev) <-> System Two (LLM) Pre-Gate & Post-Gate escalation router."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..core.models import ActionType, NormalizedScreen
from .router_memory import SystemTwoLease, WorkingMemory
from .watchdog import ExcludedTargetResult, ProgressWatchdog, detect_unchecked_action_cycle


@dataclass
class EscalationDecision:
    reasons: list[str] = field(default_factory=list)
    request_vision: bool = False

    @property
    def should_escalate(self) -> bool:
        return bool(self.reasons)


class EscalationRouter:
    """Threshold-free Pre-Gate & Post-Gate router for System One (Jev) -> System Two (LLM)."""

    _NON_DRIFT_BUNDLES = frozenset({"visual_ocr", "visual_only"})
    HIGH_ENTROPY_ELEMENT_THRESHOLD = 25

    @classmethod
    def is_unexpected_app_drift(
        cls,
        screen: NormalizedScreen,
        *,
        expected_app_bundles: set[str] | None = None,
        confirmed_non_drift_bundles: set[str] | None = None,
        launcher_bundles: frozenset[str] = frozenset(),
    ) -> bool:
        """Return True when the foreground app unexpectedly left expected_app_bundles."""
        fg = screen.foreground_bundle
        if not expected_app_bundles or not fg:
            return False
        if (
            fg in launcher_bundles
            or fg in cls._NON_DRIFT_BUNDLES
            or fg in (confirmed_non_drift_bundles or ())
            or fg in expected_app_bundles
            or "permissionmanager" in fg.lower()
        ):
            return False
        hosted_compat_app = bool(
            fg == "com.huawei.shell_assistant"
            and any(
                el.node_type.startswith("android.") or ":id/" in el.element_id
                for el in screen.elements
            )
        )
        return not hosted_compat_app

    def evaluate_pre_gate(
        self,
        *,
        screen: NormalizedScreen,
        unchanged_streak: int = 0,
        oscillating_loop: bool = False,
        step_budget_exceeded: bool = False,
        need_input: bool = False,
        has_nav_subgoal: bool = False,
        prev_was_jev_tap: bool = False,
        in_unexpected_app_drift: bool = False,
        expected_app_bundles: set[str] | None = None,
        need_app_launch_reason: str | None = None,
        allow_ondemand_screenshots: bool = True,
        has_coord_hints: bool = False,
        interactive_count: int = 0,
        has_anchor_hit: bool = False,
        has_strong_text_match: bool = False,
        on_launcher: bool = False,
        in_loop_step: bool = False,
        is_delegated_jev: bool = False,
        action_history: list[tuple[str, str] | tuple[str, str, str]] | None = None,
        dense_matrix_cells: int = 0,
        macro_loop_hit: tuple[int, str] | None = None,
        delegated_mode: bool = False,
    ) -> EscalationDecision:
        """Deterministic Pre-Jev Gate: skip Jev altogether on blind/stalled/high-entropy/out-of-scope states."""
        reasons: list[str] = []
        request_vision = False

        has_any_interactive = any(e.clickable or e.editable for e in screen.elements)
        if (
            screen.needs_visual_fallback
            and not has_coord_hints
            and (allow_ondemand_screenshots or not has_any_interactive)
        ):
            reasons.append("visual_fallback")
            request_vision = True

        if (
            interactive_count >= self.HIGH_ENTROPY_ELEMENT_THRESHOLD
            and not on_launcher
            and not in_loop_step
            and not is_delegated_jev
            and not need_input
            and not has_anchor_hit
            and not has_coord_hints
        ):
            if dense_matrix_cells >= 10:
                reasons.append(
                    f"dense_selection_matrix(interactive={interactive_count},grid={dense_matrix_cells})"
                )
                request_vision = True
            elif not has_strong_text_match:
                reasons.append(f"high_entropy_no_anchor(interactive={interactive_count})")
                request_vision = True

        if macro_loop_hit is not None:
            m_count, m_sig = macro_loop_hit
            reasons.append(f"macro_loop({m_count}x[{m_sig[:24]}])")
            request_vision = True

        if unchanged_streak >= 2:
            reasons.append("stuck_loop")
            request_vision = True
        elif oscillating_loop:
            reasons.append("oscillating_loop")
            request_vision = True
        elif unchanged_streak == 1 and need_input:
            reasons.append("need_text_input")

        if (has_nav_subgoal or delegated_mode) and unchanged_streak >= 1 and prev_was_jev_tap:
            reasons.append("nav_subgoal_unchanged" if has_nav_subgoal else "delegated_tap_unchanged")

        if action_history:
            cycle_hit = detect_unchecked_action_cycle(action_history, min_cycles=3)
            if cycle_hit is not None:
                cycles, pat = cycle_hit
                reasons.append(f"repeat_cycle_check({cycles}x[{'->'.join(pat)}])")

        if step_budget_exceeded:
            reasons.append("step_budget_exceeded")

        if in_unexpected_app_drift and expected_app_bundles:
            expected_label = (
                next(iter(expected_app_bundles))
                if len(expected_app_bundles) == 1
                else "|".join(sorted(expected_app_bundles))
            )
            reasons.append(f"app_drift({screen.foreground_bundle}!={expected_label})")

        if need_app_launch_reason:
            reasons.append(need_app_launch_reason)

        return EscalationDecision(reasons=reasons, request_vision=request_vision)

    def evaluate(
        self,
        *,
        mode: str,
        screen: NormalizedScreen,
        chosen_act: ActionType,
        conf: float = 1.0,
        hybrid_conf_threshold: float = 0.0,
        unchanged_streak: int = 0,
        scroll_streak: int = 0,
        need_input: bool = False,
        need_search_bar: bool = False,
        has_top_search_candidate: bool = False,
        expected_app_bundles: set[str] | None = None,
        confirmed_non_drift_bundles: set[str] | None = None,
        launcher_bundles: frozenset[str] = frozenset(),
        grey_zone_noul: bool = False,
        action_history: list[tuple[str, str] | tuple[str, str, str]] | None = None,
        step_budget_exceeded: bool = False,
        jev_blocked: bool = False,
        target_invalid: bool = False,
        missing_input_text: bool = False,
        open_app_invalid: bool = False,
        tapping_editable_to_focus: bool = False,
        allow_escape: bool | None = None,
        unverified_done: bool = False,
        ungrounded_delegated_tap: bool = False,
        prob_margin: float | None = None,
        target_conf: float | None = None,
        target_margin: float | None = None,
        target_count: int = 0,
        target_is_anchor: bool = False,
    ) -> EscalationDecision:
        """Threshold-free Post-Jev Gate: escalate only on explicit BLOCKED or hard action/progress invariants."""
        del conf, hybrid_conf_threshold, prob_margin, target_conf, target_margin, target_count, target_is_anchor
        reasons: list[str] = []
        request_vision = False

        if jev_blocked:
            reasons.append("jev_blocked")
            request_vision = True

        if screen.needs_visual_fallback:
            reasons.append("visual_fallback")
            request_vision = True

        if target_invalid:
            reasons.append("invalid_target")
        if missing_input_text:
            reasons.append("missing_input_text")
        if open_app_invalid:
            reasons.append("invalid_open_app")

        if chosen_act in {ActionType.BACK, ActionType.HOME}:
            last_was_llm = bool(action_history and len(action_history[-1]) >= 2 and action_history[-1][1] == "llm")
            if allow_escape is False or (last_was_llm and unchanged_streak == 0):
                reasons.append("unsafe_escape")

        if unchanged_streak >= 2:
            reasons.append("stuck_loop")
            request_vision = True

        if step_budget_exceeded:
            reasons.append("step_budget_exceeded")

        if mode == "goal":
            if ungrounded_delegated_tap:
                reasons.append("ungrounded_delegated_tap")
                request_vision = True
            if unverified_done and chosen_act == ActionType.DONE:
                reasons.append("unverified_done")
            if need_input and chosen_act != ActionType.TYPE_TEXT and not tapping_editable_to_focus:
                reasons.append("need_text_input")

            if chosen_act in {ActionType.SCROLL_DOWN, ActionType.SCROLL_UP}:
                if scroll_streak >= 3 or (scroll_streak >= 2 and unchanged_streak >= 1):
                    reasons.append("scroll_loop")
                elif scroll_streak == 0 and need_search_bar and has_top_search_candidate:
                    reasons.append("need_search_bar")

            if chosen_act != ActionType.DONE and action_history:
                cycle_hit = detect_unchecked_action_cycle(action_history, min_cycles=3)
                if cycle_hit is not None:
                    cycles, pat = cycle_hit
                    reasons.append(f"repeat_cycle_check({cycles}x[{'->'.join(pat)}])")

            fg = screen.foreground_bundle
            if self.is_unexpected_app_drift(
                screen,
                expected_app_bundles=expected_app_bundles,
                confirmed_non_drift_bundles=confirmed_non_drift_bundles,
                launcher_bundles=launcher_bundles,
            ):
                assert expected_app_bundles is not None
                expected_label = (
                    next(iter(expected_app_bundles))
                    if len(expected_app_bundles) == 1
                    else "|".join(sorted(expected_app_bundles))
                )
                reasons.append(f"app_drift({fg}!={expected_label})")
        elif mode == "audit":
            if grey_zone_noul:
                reasons.append("grey_zone_compliance")

        return EscalationDecision(reasons=reasons, request_vision=request_vision)


__all__ = [
    "EscalationDecision",
    "EscalationRouter",
    "ExcludedTargetResult",
    "ProgressWatchdog",
    "SystemTwoLease",
    "WorkingMemory",
    "detect_unchecked_action_cycle",
]
