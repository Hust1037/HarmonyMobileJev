"""Serialize Set-of-Mark (SoM) bounding boxes for the Web Inspector SVG overlay."""

from __future__ import annotations

import re
from typing import Any

from ..core.models import NormalizedScreen
from ..perception.som_overlay import _som_category, select_som_elements

_PUA_RE = re.compile(r"[\ue000-\uf8ff\U000f0000-\U000ffffd\U00100000-\U0010fffd]+")

_CAT_META: dict[int, tuple[str, str]] = {
    0: ("editable", "#16a34a"),
    1: ("clickable", "#dc2626"),
    2: ("text", "#2563eb"),
}


def serialize_som_boxes(
    screen: NormalizedScreen,
    *,
    allowed_indices: set[int] | None = None,
    max_boxes: int = 80,
) -> list[dict[str, Any]]:
    """Return JSON-serializable SoM boxes aligned 1:1 with `som_overlay.py`."""
    screen_area = max(1, int(screen.screen_width) * int(screen.screen_height))
    elements = select_som_elements(
        screen,
        allowed_indices=allowed_indices,
        max_boxes=max_boxes,
    )
    boxes: list[dict[str, Any]] = []
    for el in elements:
        cat_info = _som_category(el, screen_area)
        cat_id = cat_info[0] if cat_info is not None else 1
        cat_name, color_hex = _CAT_META.get(cat_id, ("clickable", "#dc2626"))
        raw_label = el.text or el.hint or el.description or ""
        clean_label = _PUA_RE.sub("", raw_label).strip().replace("\n", " ")
        boxes.append(
            {
                "index": el.index,
                "cat": cat_name,
                "color": color_hex,
                "node_type": el.node_type,
                "label": clean_label[:48],
                "bounds": [
                    int(el.bounds.left),
                    int(el.bounds.top),
                    int(el.bounds.right),
                    int(el.bounds.bottom),
                ],
            }
        )
    return boxes


def build_step_inspector_base(screen: NormalizedScreen) -> dict[str, Any]:
    """Build the base per-step inspector payload containing screen size and SoM boxes."""
    return {
        "screen_size": [int(screen.screen_width or 1260), int(screen.screen_height or 2720)],
        "som_boxes": serialize_som_boxes(screen),
    }


__all__ = ["build_step_inspector_base", "serialize_som_boxes"]
