"""Shared cross-step WorkingMemory and System Two control lease."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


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
    """Allows System Two (LLM) a brief surgical lease without hijacking the entire run."""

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
