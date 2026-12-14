"""Unified System One (Jev) <-> System Two (LLM) routing, sticky lease, and shared memory."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..core.models import ActionType, NormalizedScreen


@dataclass
class WorkingMemory:
    """Bounded cross-step scratchpad shared between System Two (LLM) and System One (Jev)."""

    max_items: int = 12
    items: list[str] = field(default_factory=list)
    text_bindings: dict[str, str] = field(default_factory=dict)
    coord_hints: dict[str, list[tuple[str, int, int]]] = field(default_factory=dict)

    def bind_texts(self, bindings: dict[str, str] | None) -> None:
        """Store named text bindings (`slot -> concrete text`) for downstream TYPE_TEXT candidates."""
        if not bindings:
            return
        for raw_k, raw_v in bindings.items():
            key = str(raw_k or "").strip()[:28]
            val = str(raw_v or "").strip()[:120]
            if not key or not val:
                continue
            if key in self.text_bindings:
                del self.text_bindings[key]
            self.text_bindings[key] = val
        while len(self.text_bindings) > self.max_items:
            oldest = next(iter(self.text_bindings))
            del self.text_bindings[oldest]

    _NON_TYPING_SLOTS_RE = re.compile(
        r"(?:日期|时间|日历|筛选|排序|开关|单选|复选|选项|标签|date|time|calendar|filter|sort|toggle|radio|checkbox|option)",
        re.IGNORECASE,
    )

    def resolve_text_binding(self, intent: str) -> str | None:
        """Resolve a concrete bound text matching `intent`, or the sole binding on input intents."""
        if not self.text_bindings:
            return None
        intent_low = (intent or "").lower()
        explicit_type = any(
            kw in intent_low
            for kw in ("搜索", "检索", "查询", "输入", "粘贴", "填入", "填写", "search", "type", "paste", "enter", "input")
        )
        typing_candidates = [
            (slot, val)
            for slot, val in self.text_bindings.items()
            if not self._NON_TYPING_SLOTS_RE.search(slot)
        ]
        for slot, val in reversed(list(self.text_bindings.items())):
            s_low = slot.lower()
            if self._NON_TYPING_SLOTS_RE.search(slot) and not any(kw in intent_low for kw in ("输入", "键入", "type")):
                continue
            if s_low in intent_low or (len(s_low) >= 2 and any(tok in intent_low for tok in s_low.split() if len(tok) >= 2)):
                return val
        if len(typing_candidates) == 1 and explicit_type:
            return typing_candidates[0][1]
        return None

    def add_coord_hint(self, bundle: str, label: str, x: int, y: int) -> None:
        """Cache a VLM-grounded coordinate `(label, x, y)` for widget-free Jev candidate selection."""
        b = (bundle or "").strip() or "*"
        lbl = " ".join(str(label or "").split()).strip()[:20] or f"({x},{y})"
        cur = [
            item
            for item in self.coord_hints.get(b, [])
            if item[0] != lbl and (abs(item[1] - x) > 40 or abs(item[2] - y) > 40)
        ]
        cur.append((lbl, int(x), int(y)))
        self.coord_hints[b] = cur[-4:]

    def get_coord_hints(self, bundle: str) -> list[tuple[str, int, int]]:
        return list(self.coord_hints.get((bundle or "").strip(), []))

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
    action_history: list[tuple[str, str] | tuple[str, str, str]],
    *,
    min_cycles: int = 3,
) -> tuple[int, list[str]] | None:
    """Detect repeating 1-, 2-, or 3-step System One action cycles without a recent LLM check-in.

    Each item in `action_history` is `(action_name, source)` or `(action_name, source, target_key)`
    in chronological order. Single-step repeats (`period=1`) trigger only when `target_key` is
    non-empty and identical across `min_cycles` consecutive non-LLM actions (e.g. repeated TAP on
    the same element across index shifts). Returns None if any step in the window was verified by `llm`.
    """
    norm: list[tuple[str, str, str]] = [
        (item[0], item[1], item[2] if len(item) >= 3 else "")
        for item in action_history
    ]
    n = len(norm)
    if n >= min_cycles:
        tail1 = norm[-min_cycles:]
        act0, _, key0 = tail1[0]
        if (
            key0
            and act0 in {"TAP", "TYPE_TEXT"}
            and all(src != "llm" and act == act0 and key == key0 for act, src, key in tail1)
        ):
            cycles1 = min_cycles
            while n >= cycles1 + 1:
                act_p, src_p, key_p = norm[-(cycles1 + 1)]
                if src_p == "llm" or act_p != act0 or key_p != key0:
                    break
                cycles1 += 1
            return cycles1, [f"{act0}:{key0[:16]}"]

    for period in (2, 3):
        window = period * min_cycles
        if n < window:
            continue
        tail = norm[-window:]
        if any(src == "llm" for _, src, _ in tail):
            continue
        pattern_pairs = [(act, key) for act, _, key in tail[:period]]
        # Ignore trivial 1-action repeats without distinct targets (handled by scroll_streak / unchanged_streak)
        if len(set(pattern_pairs)) < 2:
            continue
        if all((tail[i][0], tail[i][2]) == pattern_pairs[i % period] for i in range(window)):
            # Count total consecutive matching cycles from the end
            cycles = min_cycles
            while n >= period * (cycles + 1):
                prev_chunk = norm[-period * (cycles + 1) : -period * cycles]
                if any(src == "llm" for _, src, _ in prev_chunk):
                    break
                if all((prev_chunk[j][0], prev_chunk[j][2]) == pattern_pairs[j] for j in range(period)):
                    cycles += 1
                else:
                    break
            pattern_labels = [f"{a}:{k[:16]}" if k else a for a, k in pattern_pairs]
            return cycles, pattern_labels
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
        confirmed_non_drift_bundles: set[str] | None = None,
        launcher_bundles: frozenset[str] = frozenset(),
        grey_zone_noul: bool = False,
        action_history: list[tuple[str, str] | tuple[str, str, str]] | None = None,
        step_budget_exceeded: bool = False,
        prob_margin: float | None = None,
        target_conf: float | None = None,
        target_margin: float | None = None,
        target_count: int = 0,
        target_is_anchor: bool = False,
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

        if target_conf is not None and target_count >= 2:
            uniform_p = 1.0 / max(2, target_count)
            target_floor = min(hybrid_conf_threshold, max(0.20, 2.5 * uniform_p))
            allow_diluted = chosen_act == ActionType.TAP
            if target_is_anchor and target_conf >= max(0.14, 1.8 * uniform_p):
                if target_margin is not None and target_margin < 0.02 and target_conf < hybrid_conf_threshold:
                    reasons.append(f"ambiguous_target({target_margin:.2f})")
            elif target_conf < target_floor:
                reasons.append(f"low_conf({target_conf:.2f})")
            elif target_conf < hybrid_conf_threshold:
                # Allow N-diluted target softmax on TAP if Top1 clearly leads Top2 (margin >= 0.08)
                if not allow_diluted or target_margin is None or target_margin < 0.08:
                    reasons.append(f"low_conf({target_conf:.2f})")
            elif target_margin is not None and target_margin < 0.04 and target_conf < 0.45:
                reasons.append(f"ambiguous_margin({target_margin:.2f})")

        eff_escape_conf = min(conf, target_conf) if target_conf is not None else conf
        if chosen_act in {ActionType.BACK, ActionType.HOME}:
            min_escape_conf = (
                0.70
                if (action_history and action_history[-1][1] == "llm")
                else max(hybrid_conf_threshold, 0.55)
            )
            if eff_escape_conf < min_escape_conf:
                reasons.append(f"low_conf_escape({eff_escape_conf:.2f})")

        # Signal 2: Universal progress watchdog (stuck / unchanged / budget exceeded)
        if unchanged_streak >= 2:
            reasons.append("stuck_loop")
            request_vision = True
        elif unchanged_streak == 1 and conf < 0.45:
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
                self.is_unexpected_app_drift(
                    screen,
                    expected_app_bundles=expected_app_bundles,
                    confirmed_non_drift_bundles=confirmed_non_drift_bundles,
                    launcher_bundles=launcher_bundles,
                )
                and conf < 0.92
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
