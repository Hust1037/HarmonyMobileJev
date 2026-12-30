"""Set-of-Mark (SoM) screenshot annotation layer for VLM visual grounding."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from ..core.models import NormalizedScreen, UIElement

SOM_DEFAULT_MAX_DIM = 768
SOM_JPEG_QUALITY = 82

_PUA_RE = re.compile(r"[\ue000-\uf8ff\U000f0000-\U000ffffd\U00100000-\U0010fffd]+")

# Category colors (R, G, B): editable=green, clickable=red, compact text=blue.
_COLOR_EDITABLE = (22, 163, 74)
_COLOR_CLICKABLE = (220, 38, 38)
_COLOR_TEXT = (37, 99, 235)


def som_enabled() -> bool:
    """Return True unless explicitly disabled via `HMJEV_SOM_VISION=0/false/no/off`."""
    raw = os.getenv("HMJEV_SOM_VISION", "").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _som_category(el: UIElement, screen_area: int) -> tuple[int, tuple[int, int, int]] | None:
    if el.editable:
        return 0, _COLOR_EDITABLE
    if el.clickable:
        return 1, _COLOR_CLICKABLE
    raw_label = el.text or el.hint or el.description or ""
    clean_label = _PUA_RE.sub("", raw_label).strip()
    if 1 <= len(clean_label) <= 24 and (el.bounds.area / screen_area) < 0.15:
        return 2, _COLOR_TEXT
    return None


def select_som_elements(
    screen: NormalizedScreen,
    *,
    allowed_indices: set[int] | None = None,
    max_boxes: int = 80,
) -> list[UIElement]:
    """Select enabled, non-fullscreen elements aligned with `allowed_indices`."""
    screen_area = max(1, int(screen.screen_width) * int(screen.screen_height))
    ranked: list[tuple[int, UIElement]] = []
    for el in screen.elements:
        if not el.enabled or el.bounds.width <= 0 or el.bounds.height <= 0:
            continue
        if allowed_indices is not None and el.index not in allowed_indices:
            continue
        if (el.bounds.area / screen_area) >= 0.55:
            continue
        cat = _som_category(el, screen_area)
        if cat is None:
            continue
        ranked.append((cat[0], el))
    if len(ranked) > max_boxes:
        ranked.sort(key=lambda pair: (pair[0], pair[1].index))
        ranked = ranked[:max_boxes]
    selected = [el for _, el in ranked]
    selected.sort(key=lambda el: el.index)
    return selected


def _rects_overlap(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> bool:
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def _load_badge_font(ImageFont: Any) -> Any:
    for font_name in (
        "DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "arial.ttf",
    ):
        try:
            return ImageFont.truetype(font_name, size=12)
        except Exception:
            continue
    return ImageFont.load_default()


def _draw_ruler_ticks(
    draw: Any, width: int, height: int, font: Any
) -> None:
    """Draw subtle 0..1000 coordinate ticks along top and left edges for blind spots."""
    bg = (15, 23, 42)
    fg = (255, 255, 255)
    for norm_val in (200, 400, 600, 800):
        tx = int(round(norm_val * width / 1000.0))
        ty = int(round(norm_val * height / 1000.0))
        lbl = str(norm_val)
        bbox = draw.textbbox((0, 0), lbl, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]

        # Top edge tick
        if 0 <= tx < width:
            draw.line([(tx, 0), (tx, 8)], fill=bg, width=2)
            px = max(0, min(width - tw - 4, tx - (tw // 2) - 2))
            draw.rectangle([px, 2, px + tw + 4, th + 6], fill=bg)
            draw.text((px + 2, 3), lbl, fill=fg, font=font)

        # Left edge tick
        if 0 <= ty < height:
            draw.line([(0, ty), (8, ty)], fill=bg, width=2)
            py = max(0, min(height - th - 4, ty - (th // 2) - 2))
            draw.rectangle([2, py, tw + 6, py + th + 4], fill=bg)
            draw.text((4, py + 1), lbl, fill=fg, font=font)


def _place_badge(
    x1: int,
    y1: int,
    bw: int,
    bh: int,
    img_w: int,
    img_h: int,
    placed: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int]:
    bx = max(0, min(img_w - bw, x1))
    by = max(0, min(img_h - bh, y1))
    rect = (bx, by, bx + bw, by + bh)
    if not any(_rects_overlap(rect, p) for p in placed):
        return rect
    # Nudge right/down in bounded steps to avoid covering another badge.
    offsets = (
        (bw + 2, 0),
        (0, bh + 2),
        (bw + 2, bh + 2),
        (-bw - 2, 0),
        (0, -bh - 2),
    )
    for dx, dy in offsets:
        nx = max(0, min(img_w - bw, bx + dx))
        ny = max(0, min(img_h - bh, by + dy))
        cand = (nx, ny, nx + bw, ny + bh)
        if not any(_rects_overlap(cand, p) for p in placed):
            return cand
    return rect


def render_som_screenshot(
    screenshot_path: Path,
    screen: NormalizedScreen,
    *,
    output_path: Path | None = None,
    allowed_indices: set[int] | None = None,
    max_dim: int = SOM_DEFAULT_MAX_DIM,
    max_boxes: int = 80,
    draw_ruler: bool = False,
) -> Path:
    """Render numbered Set-of-Mark boxes onto a downscaled copy of `screenshot_path`.

    Never overwrites the original screenshot. Silently returns `screenshot_path` on error.
    """
    try:
        if (
            not screenshot_path.is_file()
            or screen.screen_width <= 0
            or screen.screen_height <= 0
        ):
            return screenshot_path

        from PIL import Image, ImageDraw, ImageFont

        out_path = output_path or screenshot_path.with_name(f"{screenshot_path.stem}_som.jpg")
        with Image.open(screenshot_path) as raw_im:
            im = raw_im.convert("RGB")
            im.thumbnail((max_dim, max_dim))
            img_w, img_h = im.width, im.height
            if img_w <= 0 or img_h <= 0:
                return screenshot_path

            sx = img_w / float(screen.screen_width)
            sy = img_h / float(screen.screen_height)
            screen_area = max(1, int(screen.screen_width) * int(screen.screen_height))

            draw = ImageDraw.Draw(im)
            font = _load_badge_font(ImageFont)
            selected = select_som_elements(
                screen, allowed_indices=allowed_indices, max_boxes=max_boxes
            )
            placed_badges: list[tuple[int, int, int, int]] = []

            for el in selected:
                cat = _som_category(el, screen_area)
                color = cat[1] if cat is not None else _COLOR_CLICKABLE
                x1 = max(0, min(img_w - 1, int(round(el.bounds.left * sx))))
                y1 = max(0, min(img_h - 1, int(round(el.bounds.top * sy))))
                x2 = max(0, min(img_w - 1, int(round(el.bounds.right * sx))))
                y2 = max(0, min(img_h - 1, int(round(el.bounds.bottom * sy))))
                if x2 <= x1 or y2 <= y1:
                    continue
                draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

                label = str(el.index)
                bbox = draw.textbbox((0, 0), label, font=font)
                tw = max(1, bbox[2] - bbox[0])
                th = max(1, bbox[3] - bbox[1])
                bw = min(img_w, tw + 6)
                bh = min(img_h, th + 4)
                bx1, by1, bx2, by2 = _place_badge(
                    x1, y1, bw, bh, img_w, img_h, placed_badges
                )
                placed_badges.append((bx1, by1, bx2, by2))
                draw.rectangle([bx1, by1, bx2, by2], fill=color)
                draw.text((bx1 + 3 - bbox[0], by1 + 2 - bbox[1]), label, fill=(255, 255, 255), font=font)

            if draw_ruler:
                _draw_ruler_ticks(draw, img_w, img_h, font)

            out_path.parent.mkdir(parents=True, exist_ok=True)
            im.save(out_path, format="JPEG", quality=SOM_JPEG_QUALITY)
            return out_path
    except Exception:
        return screenshot_path


__all__ = [
    "SOM_DEFAULT_MAX_DIM",
    "SOM_JPEG_QUALITY",
    "render_som_screenshot",
    "select_som_elements",
    "som_enabled",
]
