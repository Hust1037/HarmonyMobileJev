"""Unified System One (Jev) <-> System Two (LLM) routing, sticky lease, and shared memory."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .anchor_memory import _is_synthetic_element_id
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


@dataclass
class DelegationContract:
    """Bounded explicit delegation issued by Manager (System Two) to Executor (Jev).

    In Manager-Owned mode (Route 1), Manager holds primary state ownership and only
    enters `DELEGATED_JEV` when explicitly issuing a bounded delegation contract.
    """

    active: bool = False
    subgoal: str = ""
    done_when: str = ""
    step_id: int | None = None
    budget: int = 3
    steps_used: int = 0
    reason: str = ""
    ledger: list[dict[str, Any]] = field(default_factory=list)
    last_exit_summary: str = ""

    def start(
        self,
        *,
        subgoal: str,
        done_when: str = "",
        step_id: int | None = None,
        budget: int = 3,
        reason: str = "",
    ) -> None:
        clean_goal = (subgoal or "").strip()
        if not clean_goal:
            self.clear()
            return
        self.active = True
        self.subgoal = clean_goal
        self.done_when = (done_when or "").strip()
        self.step_id = step_id
        self.budget = max(1, min(int(budget), 6))
        self.steps_used = 0
        self.reason = (reason or "")[:80]
        self.ledger = []
        self.last_exit_summary = ""

    def record_step(
        self,
        *,
        step_num: int,
        action: str,
        target: str = "",
        before_fp: str = "",
        after_fp: str = "",
        before_el: int = 0,
        after_el: int = 0,
        outcome: str = "ok",
    ) -> None:
        self.ledger.append(
            {
                "step": step_num,
                "action": action,
                "target": target[:24],
                "obs": f"{before_fp[:4]}->{after_fp[:4]}" if before_fp or after_fp else "",
                "el": f"{before_el}->{after_el}" if (before_el or after_el) else "",
                "outcome": outcome[:24],
            }
        )
        if len(self.ledger) > 6:
            self.ledger = self.ledger[-6:]

    def consume_step(self) -> int:
        if self.active:
            self.steps_used += 1
        return self.steps_used

    def exhausted(self) -> bool:
        return self.active and self.steps_used >= self.budget

    def finish_with_summary(self, exit_reason: str) -> str:
        """Finalize active delegation into a deterministic event-ledger string for Manager."""
        if self.ledger:
            entries: list[str] = []
            for item in self.ledger[-4:]:
                tgt = f"[{item['target']}]" if item.get("target") else ""
                obs = f" {item['obs']}" if item.get("obs") else ""
                el_delta = f" el={item['el']}" if item.get("el") else ""
                entries.append(f"#{item['step']} {item['action']}{tgt}{obs}{el_delta}({item['outcome']})")
            body = "; ".join(entries)
        else:
            body = "no_jev_steps"
        summary = (
            f"delegation_ledger(reason={exit_reason}, steps={self.steps_used}/{self.budget}, "
            f"subgoal={self.subgoal[:36]!r}): {body}"
        )
        self.active = False
        self.subgoal = ""
        self.done_when = ""
        self.step_id = None
        self.budget = 3
        self.steps_used = 0
        self.reason = ""
        self.ledger = []
        self.last_exit_summary = summary
        return summary

    def pop_exit_summary(self) -> str:
        summary = self.last_exit_summary
        self.last_exit_summary = ""
        return summary

    def clear(self) -> None:
        self.active = False
        self.subgoal = ""
        self.done_when = ""
        self.step_id = None
        self.budget = 3
        self.steps_used = 0
        self.reason = ""
        self.ledger = []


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
class ExcludedTargetResult:
    excluded_idxs: set[int]
    repeat_key_counts: dict[str, int]
    immediate_coord_match: bool


class ProgressWatchdog:
    """Single source of truth for step progress, target-repeat blocking, oscillation, and action cycles."""

    @staticmethod
    def build_action_history(
        steps: list[Any],
        step_target_keys: list[str],
        *,
        in_loop_step: bool = False,
    ) -> list[tuple[str, str, str]] | None:
        if in_loop_step or not steps:
            return None
        return [
            (
                s.action.action.value,
                s.action.source,
                step_target_keys[i] if i < len(step_target_keys) else "",
            )
            for i, s in enumerate(steps)
        ]

    @staticmethod
    def is_oscillating(
        screen: NormalizedScreen,
        steps: list[Any],
        *,
        in_loop_step: bool = False,
    ) -> bool:
        """Detect A <-> B screen oscillation across the last 3 non-WAIT/DONE Jev steps."""
        if in_loop_step or len(steps) < 3:
            return False
        s3, s2, s1 = steps[-3], steps[-2], steps[-1]
        return bool(
            s3.action.source == "jev"
            and s2.action.source == "jev"
            and s1.action.source == "jev"
            and s3.action.action not in {ActionType.WAIT, ActionType.DONE}
            and s2.action.action not in {ActionType.WAIT, ActionType.DONE}
            and s1.action.action not in {ActionType.WAIT, ActionType.DONE}
            and screen.foreground_bundle == s1.foreground_bundle == s2.foreground_bundle == s3.foreground_bundle
            and screen.fingerprint == s2.screen_fingerprint
            and s1.screen_fingerprint == s3.screen_fingerprint
            and screen.fingerprint != s1.screen_fingerprint
        )

    @staticmethod
    def compute_excluded_targets(
        screen: NormalizedScreen,
        *,
        steps: list[Any],
        base_excluded: set[int],
        recent_jev_taps: list[tuple[int | None, str, int, str, bool]],
        last_tapped_key: str,
        last_tapped_coords: tuple[int, int] | None,
        need_input_raw: bool,
        in_loop_step: bool = False,
        recent_tap_records: list[tuple[int, str, str, int, tuple[int, int] | None, str, int]] | None = None,
    ) -> ExcludedTargetResult:
        """Merge fingerprint dead-ends with stable repeated-target exclusions."""
        excluded_idxs = set(base_excluded)
        repeat_key_counts: dict[str, int] = {}
        immediate_coord_match = False

        if in_loop_step:
            return ExcludedTargetResult(
                excluded_idxs=excluded_idxs,
                repeat_key_counts=repeat_key_counts,
                immediate_coord_match=immediate_coord_match,
            )

        same_bundle_taps = [
            (idx_t, k_t)
            for _sid_t, b_t, idx_t, k_t, _is_tab in recent_jev_taps[-8:]
            if b_t == screen.foreground_bundle
        ]
        repeat_idxs = {
            idx_t
            for idx_t, _ in same_bundle_taps
            if sum(1 for i2, _ in same_bundle_taps if i2 == idx_t) >= 2
        }
        for _, k_t in same_bundle_taps:
            if k_t and k_t not in {"(unnamed)", "(icon)"}:
                repeat_key_counts[k_t] = repeat_key_counts.get(k_t, 0) + 1
        repeat_keys = {k_t for k_t, cnt in repeat_key_counts.items() if cnt >= 2}

        if steps:
            last_step = steps[-1]
            if (
                last_step.action.source == "jev"
                and last_step.action.action == ActionType.TAP
                and last_step.foreground_bundle == screen.foreground_bundle
                and last_tapped_key
                and last_tapped_key not in {"(unnamed)", "(icon)"}
            ):
                same_coords = bool(
                    last_tapped_coords is not None
                    and any(
                        (el.element_id or el.text or el.description or "").strip() == last_tapped_key
                        and abs(el.bounds.center[0] - last_tapped_coords[0]) <= 30
                        and abs(el.bounds.center[1] - last_tapped_coords[1]) <= 30
                        for el in screen.elements
                    )
                )
                if (
                    last_step.screen_fingerprint == screen.fingerprint
                    or abs(last_step.element_count - len(screen.elements)) <= 2
                    or same_coords
                ):
                    repeat_keys.add(last_tapped_key)
                    immediate_coord_match = same_coords

        short_window_blocks: list[tuple[str, tuple[int, int] | None]] = []
        if steps and recent_tap_records:
            rec_by_step = {rec[0]: rec for rec in recent_tap_records}
            max_back = min(4, len(steps))
            for off in range(1, max_back + 1):
                st = steps[-off]
                if st.action.source == "llm" or st.action.action in {
                    ActionType.OPEN_APP,
                    ActionType.TYPE_TEXT,
                }:
                    break
                if (
                    st.action.source in {"jev", "anchor", "planner"}
                    and st.action.action == ActionType.TAP
                    and st.foreground_bundle == screen.foreground_bundle
                ):
                    rec = rec_by_step.get(st.step)
                    if rec is None:
                        continue
                    _snum, _rsrc, _rbundle, _rel_cnt, r_coords, r_key, _ridx = rec
                    same_or_return_fp = st.screen_fingerprint == screen.fingerprint
                    near_el_count = abs(st.element_count - len(screen.elements)) <= 3
                    has_back_or_unchanged = bool(
                        off > 1
                        and any(
                            s2.action.action == ActionType.BACK
                            or s2.screen_fingerprint == screen.fingerprint
                            for s2 in steps[-off + 1 :]
                        )
                    )
                    if same_or_return_fp or near_el_count or has_back_or_unchanged:
                        short_window_blocks.append((r_key, r_coords))

        cand_extra: set[int] = set()
        for el in screen.elements:
            if not (el.clickable or el.editable):
                continue
            raw_id = (el.element_id or "").strip()
            stable_id = "" if _is_synthetic_element_id(raw_id) else raw_id
            ekey = (stable_id or el.text or el.description or raw_id).strip()
            is_rep = el.index in repeat_idxs or (ekey and ekey in repeat_keys)
            is_short_pingpong = False
            if not is_rep and short_window_blocks:
                cx, cy = el.bounds.center
                for b_key, b_coords in short_window_blocks:
                    key_match = bool(
                        b_key and b_key not in {"(unnamed)", "(icon)"} and ekey == b_key
                    )
                    coord_match = bool(
                        b_coords is not None
                        and abs(cx - b_coords[0]) <= 35
                        and abs(cy - b_coords[1]) <= 35
                        and (not b_key or not ekey or ekey == b_key)
                    )
                    if key_match or coord_match:
                        is_short_pingpong = True
                        break
            if not (is_rep or is_short_pingpong):
                continue
            # Allow editable boxes once when input is needed for TYPE_TEXT; block repeated TAPs otherwise
            if (
                el.editable
                and need_input_raw
                and repeat_key_counts.get(ekey, 0) < 2
                and not immediate_coord_match
                and not is_short_pingpong
            ):
                continue
            cand_extra.add(el.index)

        if cand_extra:
            remaining = [
                el
                for el in screen.elements
                if (el.clickable or el.editable) and el.index not in (excluded_idxs | cand_extra)
            ]
            if remaining:
                excluded_idxs = excluded_idxs | cand_extra

        return ExcludedTargetResult(
            excluded_idxs=excluded_idxs,
            repeat_key_counts=repeat_key_counts,
            immediate_coord_match=immediate_coord_match,
        )

    @staticmethod
    def count_homogeneous_grid_cells(screen: NormalizedScreen) -> int:
        """Count dense pure-numeric/time-slot/repeated cells typical of selection matrices (not prices/ratings)."""
        short_labels: list[str] = []
        numeric_hits = 0
        for el in screen.elements:
            if not (el.clickable or el.editable):
                continue
            raw = (el.text or el.description or "").strip()
            if not raw:
                continue
            compact = raw.replace(" ", "")
            # Exclude commercial list prices/ratings/distances like ¥389, 4.8分, 500m
            if any(sym in compact for sym in ("¥", "￥", "$", "元", "分", "折", "%", "k", "K", "w", "W", "万", "m", "M")):
                continue
            if compact.isdigit() and len(compact) <= 3:
                numeric_hits += 1
            elif re.match(r"^\d{1,2}:\d{2}$", compact):
                numeric_hits += 1
            if len(compact) <= 4:
                short_labels.append(compact.lower())
        label_counts: dict[str, int] = {}
        for lbl in short_labels:
            label_counts[lbl] = label_counts.get(lbl, 0) + 1
        repeated_hits = sum(cnt for cnt in label_counts.values() if cnt >= 3)
        return max(numeric_hits, repeated_hits)

    @staticmethod
    def detect_macro_loop(
        recent_page_goals: list[tuple[str, int | None, str]],
        *,
        min_repeats: int = 3,
        window: int = 12,
    ) -> tuple[int, str] | None:
        """Detect 4-12 step cross-modal/cross-page cycles revisiting the same `page_sig` + unfinished step/subgoal."""
        if not recent_page_goals or len(recent_page_goals) < min_repeats:
            return None
        tail = recent_page_goals[-window:]

        def _match_identity(item: tuple[str, int | None, str]) -> tuple[str, int | None]:
            return (item[0], item[1])

        # Collapse consecutive identical identities so multi-step scrolling in one view isn't miscounted
        visits: list[tuple[str, int | None]] = []
        for item in tail:
            ident = _match_identity(item)
            if not visits or ident != visits[-1]:
                visits.append(ident)
        if len(visits) < min_repeats:
            return None
        cur_ident = visits[-1]
        if not cur_ident[0]:
            return None
        repeat_count = sum(1 for ident in visits if ident == cur_ident)
        distinct_states = len({ident[0] for ident in visits})
        if repeat_count >= min_repeats and distinct_states >= 2:
            return repeat_count, cur_ident[0]
        return None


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
        # Deterministic Post-Gate invariants (replace all confidence/margin thresholds)
        jev_blocked: bool = False,
        target_invalid: bool = False,
        missing_input_text: bool = False,
        open_app_invalid: bool = False,
        tapping_editable_to_focus: bool = False,
        allow_escape: bool | None = None,
        unverified_done: bool = False,
        ungrounded_delegated_tap: bool = False,
        # Legacy optional kwargs preserved as no-op for caller backwards compatibility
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

        # Hard action precondition checks
        if target_invalid:
            reasons.append("invalid_target")
        if missing_input_text:
            reasons.append("missing_input_text")
        if open_app_invalid:
            reasons.append("invalid_open_app")

        # Safe escape check (replaces min_escape_conf threshold)
        if chosen_act in {ActionType.BACK, ActionType.HOME}:
            last_was_llm = bool(action_history and len(action_history[-1]) >= 2 and action_history[-1][1] == "llm")
            if allow_escape is False or (last_was_llm and unchanged_streak == 0):
                reasons.append("unsafe_escape")

        # Universal progress watchdog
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
