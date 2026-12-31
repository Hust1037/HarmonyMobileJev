"""UIElement and NormalizedScreen representations for parsed HarmonyOS screens."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .screen_format import (
    _SYNTHETIC_ARKUI_ID_RE,
    _is_synthetic_element_id,
    compute_page_signature,
    element_zone_tag,
    format_jev_state,
    format_prompt_state,
    horizontal_row_slot,
    is_horizontal_tab_like,
)

if TYPE_CHECKING:
    from .models import Bounds, SanitizerAlert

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


_PUA_GLYPH_RE = re.compile(r"[\ue000-\uf8ff]+")


def _clean_comma_segments(text: str) -> str:
    """Strip PUA iconfont glyphs, drop empty/synthetic chunks, and deduplicate comma-joined text."""
    if not text:
        return ""
    no_pua = _PUA_GLYPH_RE.sub("", str(text))
    raw_segs = [s.strip() for s in re.split(r"[,，]+", no_pua)]
    kept: list[str] = []
    seen: set[str] = set()
    for seg in raw_segs:
        if not seg or _SYNTHETIC_ARKUI_ID_RE.match(seg):
            continue
        low = seg.lower()
        if low in seen:
            continue
        seen.add(low)
        kept.append(seg)
    return ", ".join(kept)


def compact_pipe_text(raw: str, max_len: int = 18) -> str:
    """Deduplicate ArkUI `a | b | a` / comma segments, strip PUA glyphs & pointers for Jev/LLM."""
    if not raw:
        return ""
    parts = [_clean_comma_segments(p) for p in str(raw).split("|")]
    parts = [p for p in parts if p]
    if not parts:
        cleaned = ""
    else:
        kept: list[str] = []
        for idx, p in enumerate(parts):
            low_p = p.lower()
            if any(p == k or (len(low_p) >= 2 and low_p in k.lower()) for k in kept):
                continue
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
    hint: str = ""
    parent_index: int | None = None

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
        raw_text = compact_pipe_text(self.text, max_len=1024) if self.text else ""
        raw_desc = compact_pipe_text(self.description, max_len=1024) if self.description else ""
        raw_hint = compact_pipe_text(self.hint, max_len=1024) if self.hint else ""
        if raw_text:
            raw_label = raw_text
        elif raw_desc:
            raw_label = raw_desc
        elif raw_hint:
            raw_label = f"hint:{raw_hint}" if self.editable else raw_hint
        else:
            clean_id = self.element_id if (self.element_id and not _is_synthetic_element_id(self.element_id)) else ""
            raw_label = clean_id or "(unnamed)"
        if deduplicate_pipe:
            label = compact_pipe_text(raw_label, max_len=max_text_len)
        elif len(raw_label) <= max_text_len:
            label = raw_label
        else:
            label = raw_label[: max_text_len - 2] + ".."
        id_part = ""
        if include_id and self.element_id and not _is_synthetic_element_id(self.element_id):
            short_id = self.element_id if len(self.element_id) <= 28 else self.element_id[:26] + ".."
            id_part = f" id={short_id}"
        bounds_part = f" bounds={self.bounds.to_str()}" if include_bounds else ""
        zone_part = f" {zone_hint}" if zone_hint else ""
        return f'[{self.index}] {self.node_type}({flag_str}){zone_part} "{label}"{id_part}{bounds_part}'

    def to_brief_label(self, max_text_len: int = 28) -> str:
        """Ultra-short label for Jev Choice criteria (avoids duplicating full state)."""
        clean_id = self.element_id if (self.element_id and not _is_synthetic_element_id(self.element_id)) else ""
        raw_label = self.text or self.hint or self.description or clean_id or "(unnamed)"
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
        raw_id = (element_id or "").strip()
        if not raw_id or _is_synthetic_element_id(raw_id):
            return ""
        low_id = raw_id.lower()
        tail = low_id.split("/")[-1].split(":")[-1]
        tokens = [
            t
            for t in re.split(r"[^a-z0-9]+", tail)
            if t
            and not t.isdigit()
            and t not in {"iv", "tv", "btn", "img", "icon", "rl", "ll", "fl", "cl", "view", "container", "layout"}
        ]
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
        """Minimal-token criterion label for Jev (dedups segments, strips PUA/pointer noise)."""
        raw_label = (
            _clean_comma_segments(self.text)
            or _clean_comma_segments(self.hint)
            or _clean_comma_segments(self.description)
            or ""
        )
        if not raw_label.strip():
            hint_tok = self._semantic_id_hint(self.element_id)
            clean_id = self.element_id if (self.element_id and not _is_synthetic_element_id(self.element_id)) else ""
            raw_label = f"icon({hint_tok})" if hint_tok else (clean_id or "(icon)")
        label = compact_pipe_text(raw_label, max_len=max_text_len)
        if label.strip() in {"✕", "×", "✖", "✗", "✘", "╳"}:
            label = f"关闭/取消({label.strip()})"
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
            suffix += " [已选中]"
        elif self.selected and "已选" not in label and "selected" not in label.lower():
            suffix += " [已选中]"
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
        return is_horizontal_tab_like(self, el)

    def _horizontal_row_slot(self, el: UIElement) -> tuple[int, int] | None:
        return horizontal_row_slot(self, el)

    def element_zone_tag(
        self,
        el: UIElement,
        *,
        compact_for_jev: bool = False,
        dup_labels: set[str] | None = None,
    ) -> str:
        return element_zone_tag(self, el, compact_for_jev=compact_for_jev, dup_labels=dup_labels)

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
        return format_prompt_state(
            self,
            max_elements=max_elements,
            include_bounds=include_bounds,
            include_id=include_id,
            max_text_len=max_text_len,
            prioritize_interactive=prioritize_interactive,
            deduplicate_pipe=deduplicate_pipe,
            include_zone=include_zone,
        )

    def to_jev_state(
        self,
        *,
        max_elements: int = 11,
        max_text_len: int = 16,
        priority_indices: set[int] | list[int] | None = None,
        exclude_indices: set[int] | list[int] | None = None,
    ) -> str:
        return format_jev_state(
            self,
            max_elements=max_elements,
            max_text_len=max_text_len,
            priority_indices=priority_indices,
            exclude_indices=exclude_indices,
        )


__all__ = [
    "NormalizedScreen",
    "UIElement",
    "_GENERIC_JEV_NODE_TYPES",
    "_is_synthetic_element_id",
    "compact_pipe_text",
    "compute_page_signature",
]
