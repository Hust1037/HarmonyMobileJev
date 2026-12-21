"""Core typed data structures for harmony-mobile-jev."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


@dataclass(frozen=True)
class Bounds:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[int, int]:
        return ((self.left + self.right) // 2, (self.top + self.bottom) // 2)

    def to_str(self) -> str:
        return f"[{self.left},{self.top}][{self.right},{self.bottom}]"


@dataclass
class SanitizerAlert:
    rule_id: str
    severity: str  # "HIGH" | "MEDIUM"
    element_index: int | None
    snippet: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_GENERIC_JEV_NODE_TYPES = frozenset({
    "Column",
    "Row",
    "Flex",
    "Stack",
    "RelativeContainer",
    "genericContainer",
    "ListItem",
    "listItem",
    "GridItem",
    "FlowItem",
    "WaterFlow",
    "TabBar",
    "Tabs",
    "Text",
    "Image",
    "View",
    "Unknown",
    "android.widget.TextView",
    "android.widget.ImageView",
})


def compact_pipe_text(raw: str, max_len: int = 18) -> str:
    """Deduplicate ArkUI `a | b | a` segments and compact cleanly for Jev."""
    if not raw:
        return ""
    parts = [p.strip() for p in str(raw).split("|") if p.strip()]
    if not parts:
        cleaned = " ".join(str(raw).split())
    else:
        kept: list[str] = []
        for idx, p in enumerate(parts):
            low_p = p.lower()
            if any(p == k or (len(low_p) >= 2 and low_p in k.lower()) for k in kept):
                continue
            # Also skip if a later segment strictly supersedes this shorter exact duplicate
            if any(
                j != idx and len(parts[j]) > len(p) and len(low_p) >= 2 and low_p in parts[j].lower()
                for j in range(len(parts))
            ):
                continue
            kept.append(p)
        cleaned = "|".join(kept) if kept else parts[0]
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max(1, max_len - 2)] + ".."


@dataclass
class UIElement:
    index: int
    node_type: str
    text: str
    element_id: str
    description: str
    bounds: Bounds
    clickable: bool
    scrollable: bool
    editable: bool
    enabled: bool = True
    checked: bool = False
    selected: bool = False
    bundle_name: str = ""
    window_id: str = ""
    raw_text_sanitized: bool = False

    def to_compact_str(
        self,
        *,
        include_bounds: bool = False,
        include_id: bool = False,
        max_text_len: int = 42,
        deduplicate_pipe: bool = False,
        zone_hint: str = "",
    ) -> str:
        """Compact single-line representation fed into Jev/LLM state."""
        flags = []
        if self.clickable:
            flags.append("click")
        if self.editable:
            flags.append("input")
        if self.scrollable:
            flags.append("scroll")
        if self.checked:
            flags.append("checked")
        if self.selected:
            flags.append("selected")
        flag_str = ",".join(flags) if flags else "view"
        raw_label = self.text or self.description or self.element_id or "(unnamed)"
        if deduplicate_pipe:
            label = compact_pipe_text(raw_label, max_len=max_text_len)
        elif len(raw_label) <= max_text_len:
            label = raw_label
        else:
            label = raw_label[: max_text_len - 2] + ".."
        id_part = ""
        if include_id and self.element_id:
            short_id = self.element_id if len(self.element_id) <= 28 else self.element_id[:26] + ".."
            id_part = f" id={short_id}"
        bounds_part = f" bounds={self.bounds.to_str()}" if include_bounds else ""
        zone_part = f" {zone_hint}" if zone_hint else ""
        return f'[{self.index}] {self.node_type}({flag_str}){zone_part} "{label}"{id_part}{bounds_part}'

    def to_brief_label(self, max_text_len: int = 28) -> str:
        """Ultra-short label for Jev Choice criteria (avoids duplicating full state)."""
        raw_label = self.text or self.description or self.element_id or "(unnamed)"
        label = raw_label if len(raw_label) <= max_text_len else raw_label[: max_text_len - 2] + ".."
        type_tag = f"{self.node_type}(input)" if self.editable else self.node_type
        hint = ""
        if self.element_id:
            low_id = self.element_id.lower()
            if any(k in low_id for k in ("search", "query", "find")) and "search" not in label.lower() and "搜索" not in label:
                hint = " [search]"
        return f'{type_tag}: "{label}"{hint}'

    @staticmethod
    def _semantic_id_hint(element_id: str) -> str:
        low_id = (element_id or "").strip().lower()
        if not low_id:
            return ""
        tail = low_id.split("/")[-1].split(":")[-1]
        tokens = [t for t in re.split(r"[^a-z0-9]+", tail) if t and not t.isdigit() and t not in {"iv", "tv", "btn", "img", "icon", "rl", "ll", "fl", "cl", "view", "container", "layout"}]
        for kw in (
            "calendar", "date", "search", "query", "back", "close", "dismiss",
            "city", "location", "filter", "sort", "create", "add", "new",
            "more", "share", "setting", "profile", "mine", "submit", "confirm",
            "clear", "delete", "edit", "hotel", "cart", "home",
        ):
            if kw in low_id:
                return kw
        return tokens[-1][:12] if tokens else ""

    def to_jev_label(self, max_text_len: int = 16) -> str:
        """Minimal-token criterion label for Jev (dedups segments, drops container noise)."""
        raw_label = self.text or self.description or ""
        if not raw_label.strip():
            hint_tok = self._semantic_id_hint(self.element_id)
            raw_label = f"icon({hint_tok})" if hint_tok else (self.element_id or "(icon)")
        label = compact_pipe_text(raw_label, max_len=max_text_len)
        prefix = ""
        if self.editable:
            prefix = "in:"
        elif self.node_type not in _GENERIC_JEV_NODE_TYPES:
            short_type = self.node_type.split(".")[-1]
            if short_type in {"Button", "Toggle", "Switch", "Checkbox", "Radio", "MenuItem"}:
                prefix = "" if len(label) >= 2 and label != "(icon)" else f"{short_type}:"
        suffix = ""
        if self.element_id:
            low_id = self.element_id.lower()
            if (
                any(k in low_id for k in ("search", "query", "find"))
                and "search" not in label.lower()
                and "搜索" not in label
            ):
                suffix = " [search]"
        if self.checked and "已选" not in label and "checked" not in label.lower():
            suffix += " [chk]"
        elif self.selected and "已选" not in label and "selected" not in label.lower():
            suffix += " [sel]"
        return f"{prefix}{label}{suffix}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "node_type": self.node_type,
            "text": self.text,
            "element_id": self.element_id,
            "description": self.description,
            "bounds": self.bounds.to_str(),
            "center": list(self.bounds.center),
            "area": self.bounds.area,
            "clickable": self.clickable,
            "scrollable": self.scrollable,
            "editable": self.editable,
            "enabled": self.enabled,
            "checked": self.checked,
            "selected": self.selected,
            "raw_text_sanitized": self.raw_text_sanitized,
        }


@dataclass
class NormalizedScreen:
    elements: list[UIElement]
    fingerprint: str
    foreground_bundle: str = ""
    foreground_ability: str = ""
    screen_width: int = 1260
    screen_height: int = 2720
    needs_visual_fallback: bool = False
    visual_fallback_reasons: list[str] = field(default_factory=list)
    sanitizer_alerts: list[SanitizerAlert] = field(default_factory=list)
    total_raw_nodes: int = 0
    window_count: int = 1
    ime_window_visible: bool = False
    overlay_window_visible: bool = False

    def find_by_index(self, idx: int) -> UIElement | None:
        for el in self.elements:
            if el.index == idx:
                return el
        return None

    def is_horizontal_tab_like(self, el: UIElement) -> bool:
        """Detect top-header horizontal tab/filter chips shared across search/feed pages."""
        if (
            not el.clickable
            or el.editable
            or self.screen_height <= 0
            or self.screen_width <= 0
            or el.bounds.top > int(self.screen_height * 0.24)
            or el.bounds.height > int(self.screen_height * 0.065)
            or el.bounds.width >= int(self.screen_width * 0.35)
        ):
            return False
        el_cy = el.bounds.center[1]
        row_tol = max(45, el.bounds.height)
        peers = sum(
            1
            for other in self.elements
            if other.index != el.index
            and other.clickable
            and not other.editable
            and other.bounds.width < int(self.screen_width * 0.35)
            and abs(other.bounds.center[1] - el_cy) <= row_tol
        )
        return peers >= 2

    def _horizontal_row_slot(self, el: UIElement) -> tuple[int, int] | None:
        """Return 1-based `(rank, total)` left-to-right position among horizontal clickable peers."""
        if (
            not el.clickable
            or el.editable
            or self.screen_width <= 0
            or self.screen_height <= 0
            or el.bounds.width >= int(self.screen_width * 0.45)
        ):
            return None
        el_cy = el.bounds.center[1]
        row_tol = max(45, el.bounds.height)
        row_items = [
            other
            for other in self.elements
            if other.clickable
            and not other.editable
            and other.bounds.width < int(self.screen_width * 0.45)
            and abs(other.bounds.center[1] - el_cy) <= row_tol
        ]
        if len(row_items) < 2:
            return None
        row_items.sort(key=lambda item: (item.bounds.center[0], item.index))
        for idx, item in enumerate(row_items, start=1):
            if item.index == el.index:
                return idx, len(row_items)
        return None

    def element_zone_tag(self, el: UIElement, *, compact_for_jev: bool = False) -> str:
        """Concise vertical + horizontal/row-slot cue for spatial disambiguation."""
        if self.screen_height <= 0:
            return ""
        has_label = bool((el.text or el.description).strip())
        x_pct = (
            max(0, min(99, int(round(el.bounds.center[0] * 100 / self.screen_width))))
            if self.screen_width > 0
            else 50
        )
        y_pct = max(0, min(99, int(round(el.bounds.center[1] * 100 / self.screen_height))))
        slot = self._horizontal_row_slot(el) if not has_label else None
        slot_tag = ""
        if slot is not None:
            rank, total = slot
            edge = "L" if rank == 1 else ("R" if rank == total else "")
            slot_tag = f"{rank}/{total}{edge}"

        if compact_for_jev:
            if self.is_horizontal_tab_like(el):
                return f"[tab {slot_tag}]" if slot_tag else "[tab]"
            if el.clickable and not el.editable and el.bounds.bottom >= int(self.screen_height * 0.86):
                if slot_tag:
                    return f"[nav {slot_tag}]"
                return f"[nav @{x_pct}%]" if not has_label else "[nav]"
            if not has_label and (el.clickable or el.editable):
                return f"[@{x_pct}%,{y_pct}% {slot_tag}]" if slot_tag else f"[@{x_pct}%,{y_pct}%]"
            return ""
        if self.is_horizontal_tab_like(el):
            if not has_label:
                return f"@{x_pct}%,{y_pct}%,tab({slot_tag})" if slot_tag else f"@{x_pct}%,{y_pct}%,tab"
            return f"@{y_pct}%,tab"
        if el.clickable and not el.editable and el.bounds.bottom >= int(self.screen_height * 0.86):
            if not has_label:
                return f"@{x_pct}%,{y_pct}%,nav({slot_tag})" if slot_tag else f"@{x_pct}%,{y_pct}%,nav"
            return f"@{y_pct}%,nav"
        if (
            self.screen_width > 0
            and el.bounds.width >= int(self.screen_width * 0.50)
            and el.bounds.height >= int(self.screen_height * 0.055)
            and el.bounds.top >= int(self.screen_height * 0.16)
        ):
            return f"@{y_pct}%,card"
        if not has_label and (el.clickable or el.editable):
            return f"@{x_pct}%,{y_pct}%({slot_tag})" if slot_tag else f"@{x_pct}%,{y_pct}%"
        return f"@{y_pct}%"

    def to_prompt_state(
        self,
        max_elements: int = 40,
        *,
        include_bounds: bool = False,
        include_id: bool = False,
        max_text_len: int = 42,
        prioritize_interactive: bool = True,
        deduplicate_pipe: bool = False,
        include_zone: bool = True,
    ) -> str:
        if len(self.elements) <= max_elements or not prioritize_interactive:
            selected = self.elements[:max_elements]
        else:
            def _pick_head_mid_tail(items: list[UIElement], cap: int) -> list[UIElement]:
                if len(items) <= cap:
                    return list(items)
                if cap <= 2:
                    return list(items[:cap])
                tail_n = min(max(2, cap // 5), len(items) // 3)
                head_n = min(max(2, cap // 3), len(items) - tail_n)
                mid_n = max(0, cap - head_n - tail_n)
                chosen = list(items[:head_n])
                if mid_n > 0:
                    mid_pool = items[head_n : len(items) - tail_n]
                    if len(mid_pool) <= mid_n:
                        chosen.extend(mid_pool)
                    else:
                        step = len(mid_pool) / float(mid_n)
                        chosen.extend(mid_pool[int(i * step)] for i in range(mid_n))
                if tail_n > 0:
                    chosen.extend(items[-tail_n:])
                return chosen

            interactive = [el for el in self.elements if el.clickable or el.editable]
            static_ctx = [
                el for el in self.elements
                if not (el.clickable or el.editable) and (el.text or el.description)
            ]
            # Reserve slots for top headers and bottom summary text so dense screens stay readable
            static_reserve = min(len(static_ctx), max(0, max_elements // 6)) if static_ctx else 0
            interactive_cap = max(1, max_elements - static_reserve)

            def _has_digits(el: UIElement) -> bool:
                return bool(re.search(r"\d", f"{el.text} {el.description}"))

            def _is_state_control(el: UIElement) -> bool:
                return bool(el.selected or el.checked or el.editable)

            state_els = [el for el in interactive if _is_state_control(el)]
            digit_els = [el for el in interactive if not _is_state_control(el) and _has_digits(el)]
            rest_els = [
                el for el in interactive
                if not _is_state_control(el) and not _has_digits(el)
            ]
            hard_budget = min(len(state_els), max(1, interactive_cap // 2)) if state_els else 0
            rest_quota = max(1, interactive_cap // 4) if rest_els else 0
            digit_budget = (
                min(len(digit_els), max(0, interactive_cap - hard_budget - rest_quota))
                if digit_els
                else 0
            )
            selected: list[UIElement] = []
            if state_els and hard_budget > 0:
                selected.extend(_pick_head_mid_tail(state_els, hard_budget))
            if digit_els and digit_budget > 0:
                selected.extend(_pick_head_mid_tail(digit_els, digit_budget))
            seen_selected = {el.index for el in selected}
            remaining = max(0, interactive_cap - len(selected))
            if remaining > 0:
                others = [el for el in rest_els if el.index not in seen_selected]
                selected.extend(_pick_head_mid_tail(others, remaining))
                if len(selected) < interactive_cap:
                    extra = [
                        el for el in interactive
                        if el.index not in {e.index for e in selected}
                    ]
                    selected.extend(_pick_head_mid_tail(extra, interactive_cap - len(selected)))
            selected = selected[:interactive_cap]
            chosen_ids = {el.index for el in selected}
            for el in _pick_head_mid_tail(static_ctx, max_elements - len(selected)):
                if len(selected) >= max_elements:
                    break
                if el.index not in chosen_ids:
                    selected.append(el)
                    chosen_ids.add(el.index)
            for el in self.elements:
                if len(selected) >= max_elements:
                    break
                if el.index not in chosen_ids:
                    selected.append(el)
                    chosen_ids.add(el.index)
            selected.sort(key=lambda el: el.index)

        lines = [
            f"Foreground: {self.foreground_bundle or 'unknown'}",
            f"Screen: {self.screen_width}x{self.screen_height} | Elements: {len(selected)}/{len(self.elements)}",
        ]
        if self.needs_visual_fallback:
            lines.append(
                f"VisualFallbackHint: {', '.join(self.visual_fallback_reasons)}"
            )
        lines.append("Elements:")
        for el in selected:
            zone_hint = self.element_zone_tag(el) if (include_zone and not include_bounds) else ""
            lines.append(
                "  "
                + el.to_compact_str(
                    include_bounds=include_bounds,
                    include_id=include_id,
                    max_text_len=max_text_len,
                    deduplicate_pipe=deduplicate_pipe,
                    zone_hint=zone_hint,
                )
            )
        return "\n".join(lines)

    def to_jev_state(
        self,
        *,
        max_elements: int = 11,
        max_text_len: int = 16,
        priority_indices: set[int] | list[int] | None = None,
        exclude_indices: set[int] | list[int] | None = None,
    ) -> str:
        """Ultra-compact single-pass screen summary for Jev `/v1/systemone`.

        Designed to keep expanded_input_tokens well under 6K-8K while retaining both:
        - Key non-interactive page headers & status text (needed for DONE detection)
        - Editable inputs & actionable context not already listed in `questions["target"]`
        """
        header = f"App: {self.foreground_bundle or 'unknown'}"
        if self.ime_window_visible:
            header += " [IME]"
        elif self.overlay_window_visible:
            header += " [Overlay]"
        if self.needs_visual_fallback:
            header += " [VisualFallbackHint]"

        prio = set(priority_indices or ())
        excl = set(exclude_indices or ())
        if excl and self.screen_height > 0:
            # Preserve compact top-bar status snippets (e.g. city/date/title) even when excluded from screen list
            top_cut = int(self.screen_height * 0.16)
            status_bits: list[str] = []
            for el in self.elements:
                if el.index in excl and el.bounds.top <= top_cut:
                    txt = compact_pipe_text(el.text or el.description or "", max_len=16)
                    if txt and txt not in status_bits and txt != "(icon)":
                        status_bits.append(txt)
                        if len(status_bits) >= 2:
                            break
            if status_bits:
                header += f" | Status: {' / '.join(status_bits)}"
        chosen: list[UIElement] = []
        chosen_ids: set[int] = set()

        def _add(el: UIElement) -> None:
            if el.index not in chosen_ids and len(chosen) < max_elements:
                chosen_ids.add(el.index)
                chosen.append(el)

        # 1. Preserve informative static context texts (page titles, values, states)
        static_budget = (
            min(16, max(4, max_elements // 5))
            if max_elements > 20
            else min(4, max(1, max_elements // 3))
        )
        static_added = 0
        for el in self.elements:
            if static_added >= static_budget:
                break
            if not (el.clickable or el.editable) and (el.text or el.description):
                _add(el)
                static_added += 1

        # 2. All editable boxes + prioritized interactive targets (excluding items already in questions["target"])
        for el in self.elements:
            if el.editable:
                _add(el)
        for el in self.elements:
            if el.index in prio and el.index not in excl:
                _add(el)

        # 3. Fill remaining budget with non-duplicated labeled interactive then static elements
        for el in self.elements:
            if len(chosen) >= max_elements:
                break
            if el.index in excl:
                continue
            if (el.clickable or el.editable) and (el.text or el.description or el.element_id):
                _add(el)
        for el in self.elements:
            if len(chosen) >= max_elements:
                break
            if el.index in excl:
                continue
            if el.text or el.description or el.element_id:
                _add(el)

        chosen.sort(key=lambda el: el.index)
        lines = [header]
        for el in chosen:
            lbl = el.to_jev_label(max_text_len=max_text_len)
            tag = "|in" if el.editable else ""
            zone_tag = self.element_zone_tag(el)
            zone_suffix = f" {zone_tag}" if zone_tag else ""
            lines.append(f"[{el.index}{tag}] {lbl}{zone_suffix}")
        return "\n".join(lines)


class ActionType(str, Enum):
    OPEN_APP = "OPEN_APP"
    TAP = "TAP"
    LONG_PRESS = "LONG_PRESS"
    TYPE_TEXT = "TYPE_TEXT"
    PRESS_ENTER = "PRESS_ENTER"
    SCROLL_DOWN = "SCROLL_DOWN"
    SCROLL_UP = "SCROLL_UP"
    SWIPE_LEFT = "SWIPE_LEFT"
    SWIPE_RIGHT = "SWIPE_RIGHT"
    BACK = "BACK"
    HOME = "HOME"
    WAIT = "WAIT"
    DONE = "DONE"


@dataclass
class AgentAction:
    action: ActionType
    target_index: int | None = None
    tap_xy: tuple[int, int] | None = None
    grid_cell: str | None = None
    text: str | None = None
    bundle_name: str | None = None
    ability_name: str | None = None
    submit: bool = False
    confidence: float = 1.0
    source: str = "jev"  # "jev" | "llm" | "grid_vlm" | "scripted_probe" | "guard"
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = {
            "action": self.action.value,
            "target_index": self.target_index,
            "tap_xy": list(self.tap_xy) if self.tap_xy else None,
            "grid_cell": self.grid_cell,
            "text": self.text,
            "bundle_name": self.bundle_name,
            "ability_name": self.ability_name,
            "confidence": round(self.confidence, 4),
            "source": self.source,
            "note": self.note,
        }
        if self.submit:
            d["submit"] = True
        return d


@dataclass
class JevChoiceResult:
    choice: str
    probabilities: dict[str, float]
    confidence: float


@dataclass
class JevNoulResult:
    noul: float  # Calibrated probability in [0.0, 1.0]


@dataclass
class JevScoreResult:
    score: float
    probabilities: dict[str, float]
    confidence: float


@dataclass
class JevResponse:
    model: str
    choices: dict[str, JevChoiceResult] = field(default_factory=dict)
    nouls: dict[str, JevNoulResult] = field(default_factory=dict)
    scores: dict[str, JevScoreResult] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    server_latency_ms: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class ComplianceFinding:
    step: int
    category: str
    severity: str  # "HIGH" | "MEDIUM" | "LOW"
    probability: float
    evidence: str
    rule_ref: str  # e.g. "华为应用市场审核指南 7.5 / 工信部26号文"
    screenshot_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StepTrace:
    step: int
    timestamp: str
    screen_fingerprint: str
    foreground_bundle: str
    element_count: int
    action: AgentAction
    executed: bool
    observe_ms: float
    decide_ms: float
    execute_ms: float
    server_decide_ms: float | None = None
    jev_input_tokens: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    jev_nouls: dict[str, float] = field(default_factory=dict)
    sanitizer_alerts: list[SanitizerAlert] = field(default_factory=list)
    screenshot_path: str | None = None
    error: str | None = None
    target_label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "timestamp": self.timestamp,
            "screen_fingerprint": self.screen_fingerprint,
            "foreground_bundle": self.foreground_bundle,
            "element_count": self.element_count,
            "action": self.action.to_dict(),
            "executed": self.executed,
            "latency_ms": {
                "observe": round(self.observe_ms, 1),
                "decide": round(self.decide_ms, 1),
                "server_decide": round(self.server_decide_ms, 1) if self.server_decide_ms is not None else None,
                "execute": round(self.execute_ms, 1),
            },
            "jev_input_tokens": self.jev_input_tokens,
            "llm_input_tokens": self.llm_input_tokens,
            "llm_output_tokens": self.llm_output_tokens,
            "jev_nouls": {k: round(v, 4) for k, v in self.jev_nouls.items()},
            "sanitizer_alerts": [a.to_dict() for a in self.sanitizer_alerts],
            "screenshot_path": self.screenshot_path,
            "error": self.error,
        }


@dataclass
class RunResult:
    mode: str  # "goal" | "audit"
    goal: str
    success: bool
    stop_reason: str
    brain: str = "jev"  # "jev" | "llm" | "hybrid" | "grid_vlm" | "ocr_hybrid"
    steps: list[StepTrace] = field(default_factory=list)
    findings: list[ComplianceFinding] = field(default_factory=list)
    visited_screens: int = 0
    total_input_tokens: int = 0
    total_llm_tokens: int = 0
    avg_decide_ms: float = 0.0
    avg_server_decide_ms: float | None = None
    trace_jsonl_path: str | None = None
    report_html_path: str | None = None
    plan_events: list[dict[str, Any]] = field(default_factory=list)
    final_plan: list[dict[str, Any]] = field(default_factory=list)
    memory_snapshot: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = {
            "mode": self.mode,
            "brain": self.brain,
            "goal": self.goal,
            "success": self.success,
            "stop_reason": self.stop_reason,
            "total_steps": len(self.steps),
            "visited_screens": self.visited_screens,
            "total_input_tokens": self.total_input_tokens,
            "total_llm_tokens": self.total_llm_tokens,
            "avg_decide_ms": round(self.avg_decide_ms, 1),
            "avg_server_decide_ms": round(self.avg_server_decide_ms, 1) if self.avg_server_decide_ms is not None else None,
            "findings": [f.to_dict() for f in self.findings],
            "steps": [s.to_dict() for s in self.steps],
            "trace_jsonl_path": self.trace_jsonl_path,
            "report_html_path": self.report_html_path,
        }
        if self.final_plan:
            out["final_plan"] = self.final_plan
        if self.memory_snapshot:
            out["memory"] = self.memory_snapshot
        if self.plan_events:
            out["plan_events"] = self.plan_events
        if self.metrics:
            out["metrics"] = self.metrics
        return out


_SIG_NUM_NORMALIZE_RE = re.compile(r"\d+")
_SYNTHETIC_ARKUI_ID_RE = re.compile(
    r"^(?:View|Text|Row|Column|Flex|Stack)\([^)]*\)(?:@0x[0-9a-f]+)?$",
    re.IGNORECASE,
)


def _is_synthetic_element_id(el_id: str) -> bool:
    """Return True for auto-generated ArkUI/numeric IDs rather than stable developer IDs."""
    clean = (el_id or "").strip()
    if not clean or clean.isdigit():
        return True
    return bool(_SYNTHETIC_ARKUI_ID_RE.match(clean))


def compute_page_signature(screen: NormalizedScreen) -> str:
    """Build a stable compact signature from top/bottom structural elements."""
    if not screen.elements:
        return "empty"
    h = screen.screen_height or 2720
    top_cut = int(h * 0.18)
    bot_cut = int(h * 0.84)
    tokens: list[str] = []
    for el in screen.elements:
        if el.bounds.top <= top_cut or el.bounds.bottom >= bot_cut:
            el_id = (el.element_id or "").strip()
            raw = "" if _is_synthetic_element_id(el_id) else el_id
            if not raw:
                raw = (el.text or el.description or "").strip()
            if not raw:
                continue
            cleaned = _SIG_NUM_NORMALIZE_RE.sub("#", compact_pipe_text(raw, max_len=14))
            if not re.sub(r"[#\W_]+", "", cleaned):
                continue
            if cleaned not in tokens:
                tokens.append(cleaned)
                if len(tokens) >= 4:
                    break
    if not tokens:
        for el in screen.elements[:8]:
            el_id = (el.element_id or "").strip()
            raw = "" if _is_synthetic_element_id(el_id) else el_id
            if not raw:
                raw = (el.text or el.description or "").strip()
            if not raw:
                continue
            cleaned = _SIG_NUM_NORMALIZE_RE.sub("#", compact_pipe_text(raw, max_len=14))
            if re.sub(r"[#\W_]+", "", cleaned) and cleaned not in tokens:
                tokens.append(cleaned)
                if len(tokens) >= 4:
                    break
    return "|".join(tokens) if tokens else "generic"
