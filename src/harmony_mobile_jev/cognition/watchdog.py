"""Deterministic progress watchdog: target repeat exclusion, cycles, and macro loops."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..core.models import ActionType, NormalizedScreen, _is_synthetic_element_id


def detect_unchecked_action_cycle(
    action_history: list[tuple[str, str] | tuple[str, str, str]],
    *,
    min_cycles: int = 3,
) -> tuple[int, list[str]] | None:
    """Detect repeating 1-, 2-, or 3-step System One action cycles without a recent LLM check-in."""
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
        if len(set(pattern_pairs)) < 2:
            continue
        if all((tail[i][0], tail[i][2]) == pattern_pairs[i % period] for i in range(window)):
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
                if st.action.source == "llm" or st.action.action in {ActionType.OPEN_APP, ActionType.TYPE_TEXT}:
                    break
                if (
                    st.action.source in {"jev", "planner"}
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
                            s2.action.action == ActionType.BACK or s2.screen_fingerprint == screen.fingerprint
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
                    key_match = bool(b_key and b_key not in {"(unnamed)", "(icon)"} and ekey == b_key)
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
        """Count dense pure-numeric/time-slot/repeated cells typical of selection matrices."""
        short_labels: list[str] = []
        numeric_hits = 0
        for el in screen.elements:
            if not (el.clickable or el.editable):
                continue
            raw = (el.text or el.description or "").strip()
            if not raw:
                continue
            compact = raw.replace(" ", "")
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
        """Detect 4-12 step cross-modal/cross-page cycles revisiting the same `page_sig` + unfinished subgoal."""
        if not recent_page_goals or len(recent_page_goals) < min_repeats:
            return None
        tail = recent_page_goals[-window:]
        visits: list[tuple[str, int | None]] = []
        for item in tail:
            ident = (item[0], item[1])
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
