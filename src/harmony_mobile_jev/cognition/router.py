"""Unified System One (Jev) <-> System Two (LLM) routing, sticky lease, and shared memory."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..core.models import ActionType, NormalizedScreen


@dataclass
class WorkingMemory:
    """Bounded cross-step scratchpad shared between System Two (LLM) and System One (Jev)."""

    max_items: int = 12
    items: list[str] = field(default_factory=list)

    def update(self, new_items: list[str] | None) -> None:
        if not new_items:
            return
        for raw in new_items:
            clean = str(raw).strip()
            if not clean:
                continue
            if len(clean) > 140:
                clean = clean[:138] + ".."
            if clean in self.items:
                # Move refreshed fact to the tail
                self.items.remove(clean)
            self.items.append(clean)
        if len(self.items) > self.max_items:
            self.items = self.items[-self.max_items :]

    def snapshot(self) -> list[str]:
        return list(self.items)

    def summary_for_jev(self, max_items: int = 3, max_item_len: int = 28) -> list[str]:
        out: list[str] = []
        for item in self.items[-max_items:]:
            out.append(item if len(item) <= max_item_len else item[: max_item_len - 2] + "..")
        return out


@dataclass
class SystemTwoLease:
    """Allows System Two (LLM) a brief surgical lease without hijacking the entire run.

    Defaults keep System One (Jev) as the primary driver: after an escalation, LLM may
    optionally hold at most 1 follow-up step (`max_lease_steps=1`) before handing control
    back to fast System One Jev.
    """

    max_lease_steps: int = 1
    max_consecutive_llm: int = 2
    remaining_steps: int = 0
    consecutive_llm_steps: int = 0
    reason: str = ""

    def is_active(self) -> bool:
        return (
            self.remaining_steps > 0
            and self.consecutive_llm_steps < self.max_consecutive_llm
        )

    def consume(self) -> str:
        if self.remaining_steps > 0:
            self.remaining_steps -= 1
        self.consecutive_llm_steps += 1
        return self.reason or "llm_handoff"

    def on_llm_decision(self, handoff: str, *, reason: str = "") -> None:
        norm = (handoff or "jev").strip().lower()
        if norm == "llm" and self.consecutive_llm_steps < self.max_consecutive_llm:
            budget = self.max_consecutive_llm - self.consecutive_llm_steps
            # Only grant remaining lease budget without endlessly refreshing it
            self.remaining_steps = min(self.max_lease_steps, budget)
            if reason:
                self.reason = reason[:80]
            elif not self.reason:
                self.reason = "multi_step_subplan"
        else:
            self.remaining_steps = 0
            self.reason = ""

    def on_jev_step(self) -> None:
        self.remaining_steps = 0
        self.consecutive_llm_steps = 0
        self.reason = ""


def detect_unchecked_action_cycle(
    action_history: list[tuple[str, str]],
    *,
    min_cycles: int = 3,
) -> tuple[int, list[str]] | None:
    """Detect repeating 2- or 3-step System One action cycles without a recent LLM check-in.

    Each item in `action_history` is `(action_name, source)` in chronological order.
    Example: `[(SCROLL_DOWN, jev), (WAIT, jev)] * 3` -> returns `(3, ['SCROLL_DOWN', 'WAIT'])`.
    Returns None if any step inside the trailing window was already verified by `llm`.
    """
    n = len(action_history)
    for period in (2, 3):
        window = period * min_cycles
        if n < window:
            continue
        tail = action_history[-window:]
        if any(src == "llm" for _, src in tail):
            continue
        pattern = [act for act, _ in tail[:period]]
        # Ignore trivial 1-action repeats (already handled by scroll_streak / unchanged_streak)
        if len(set(pattern)) < 2:
            continue
        if all(tail[i][0] == pattern[i % period] for i in range(window)):
            # Count total consecutive matching cycles from the end
            cycles = min_cycles
            while n >= period * (cycles + 1):
                prev_chunk = action_history[-period * (cycles + 1) : -period * cycles]
                if any(src == "llm" for _, src in prev_chunk):
                    break
                if all(prev_chunk[j][0] == pattern[j] for j in range(period)):
                    cycles += 1
                else:
                    break
            return cycles, pattern
    return None


@dataclass
class EscalationDecision:
    reasons: list[str] = field(default_factory=list)
    request_vision: bool = False

    @property
    def should_escalate(self) -> bool:
        return bool(self.reasons)


class EscalationRouter:
    """Single source of truth for System One -> System Two escalation in goal & audit modes."""

    _NON_DRIFT_BUNDLES = frozenset({"visual_ocr", "visual_only"})

    def evaluate(
        self,
        *,
        mode: str,
        screen: NormalizedScreen,
        chosen_act: ActionType,
        conf: float,
        hybrid_conf_threshold: float,
        unchanged_streak: int = 0,
        scroll_streak: int = 0,
        need_input: bool = False,
        need_search_bar: bool = False,
        has_top_search_candidate: bool = False,
        expected_app_bundles: set[str] | None = None,
        launcher_bundles: frozenset[str] = frozenset(),
        grey_zone_noul: bool = False,
        action_history: list[tuple[str, str]] | None = None,
        step_budget_exceeded: bool = False,
        prob_margin: float | None = None,
    ) -> EscalationDecision:
        reasons: list[str] = []
        request_vision = False

        # Signal 1: Visual blind spot / calibrated uncertainty
        if screen.needs_visual_fallback:
            reasons.append("visual_fallback")
            request_vision = True

        if conf < hybrid_conf_threshold:
            reasons.append(f"low_conf({conf:.2f})")
        elif prob_margin is not None and prob_margin < 0.06 and conf < 0.48:
            reasons.append(f"ambiguous_margin({prob_margin:.2f})")

        # Signal 2: Universal progress watchdog (stuck / unchanged / budget exceeded)
        if unchanged_streak >= 2:
            reasons.append("stuck_loop")
            request_vision = True
        elif unchanged_streak == 1 and conf < 0.85:
            reasons.append("repeat_unchanged")

        if step_budget_exceeded:
            reasons.append("step_budget_exceeded")

        if mode == "goal":
            if need_input and chosen_act != ActionType.TYPE_TEXT and conf < 0.90:
                reasons.append("need_text_input")

            if chosen_act in {ActionType.SCROLL_DOWN, ActionType.SCROLL_UP}:
                # Only treat repeated scrolling as a loop when truly stuck or scrolling blindly;
                # allow Jev to freely scroll on feed/video-browsing tasks where the screen changes!
                if scroll_streak >= 3 or (scroll_streak >= 2 and (unchanged_streak >= 1 or conf < 0.50)):
                    reasons.append("scroll_loop")
                elif scroll_streak == 0 and need_search_bar and has_top_search_candidate and conf < 0.55:
                    reasons.append("need_search_bar")

            if chosen_act != ActionType.DONE and action_history:
                cycle_hit = detect_unchecked_action_cycle(action_history, min_cycles=3)
                if cycle_hit is not None:
                    cycles, pat = cycle_hit
                    reasons.append(f"repeat_cycle_check({cycles}x[{'->'.join(pat)}])")

            fg = screen.foreground_bundle
            if (
                expected_app_bundles
                and fg
                and fg not in launcher_bundles
                and fg not in self._NON_DRIFT_BUNDLES
                and fg not in expected_app_bundles
                and conf < 0.92
            ):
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
