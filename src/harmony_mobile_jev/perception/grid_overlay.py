"""PC-side screenshot grid overlay for zero-tree UIs (Flutter / XComponent / Games).

Draws a non-intrusive 6x12 coordinate grid (A1..F12) onto screenshots in memory/disk
so VLM models only need to pick a grid cell (e.g. `A2` or `D8.B`) instead of guessing
raw pixel coordinates on high-DPI HarmonyOS screens.
"""

from __future__ import annotations

import re
import string
from pathlib import Path

CELL_RE = re.compile(
    r"^\s*([A-Za-z]+)\s*(\d+)(?:\.(C|T|B|L|R|TL|TR|BL|BR))?\s*$",
    re.IGNORECASE,
)

SUB_OFFSETS: dict[str, tuple[float, float]] = {
    "C": (0.50, 0.50),
    "T": (0.50, 0.22),
    "B": (0.50, 0.78),
    "L": (0.22, 0.50),
    "R": (0.78, 0.50),
    "TL": (0.25, 0.25),
    "TR": (0.75, 0.25),
    "BL": (0.25, 0.75),
    "BR": (0.75, 0.75),
}


def grid_cell_to_xy(
    cell_id: str,
    width: int,
    height: int,
    cols: int = 6,
    rows: int = 12,
) -> tuple[int, int]:
    """Convert a grid cell label like 'B2' or 'D8.T' to absolute screen (x, y)."""
    m = CELL_RE.match(cell_id or "")
    if not m:
        raise ValueError(f"Invalid grid cell id: {cell_id!r}")

    col_letter = m.group(1).upper()
    row_num = int(m.group(2))
    sub = (m.group(3) or "C").upper()

    if len(col_letter) != 1 or col_letter not in string.ascii_uppercase[:cols]:
        raise ValueError(f"Grid column out of range (A..{string.ascii_uppercase[cols-1]}): {cell_id!r}")
    if not (1 <= row_num <= rows):
        raise ValueError(f"Grid row out of range (1..{rows}): {cell_id!r}")

    col_idx = string.ascii_uppercase.index(col_letter)
    row_idx = row_num - 1

    cell_w = width / cols
    cell_h = height / rows
    ox, oy = SUB_OFFSETS.get(sub, (0.5, 0.5))

    x = int(round((col_idx + ox) * cell_w))
    y = int(round((row_idx + oy) * cell_h))
    x = max(1, min(width - 2, x))
    y = max(1, min(height - 2, y))
    return x, y


def draw_grid_overlay(
    image_path: Path,
    out_path: Path | None = None,
    cols: int = 6,
    rows: int = 12,
    max_width: int = 900,
) -> tuple[Path, int, int]:
    """Overlay a semi-transparent A1..F12 grid on image_path.

    Returns (output_path, original_width, original_height).
    Note: Resizes only the output copy if wider than `max_width` to save VLM tokens,
    while returning original (width, height) so `grid_cell_to_xy` maps to real device pixels.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        raise RuntimeError(
            "draw_grid_overlay requires Pillow (`pip install pillow`)."
        ) from exc

    with Image.open(image_path) as src:
        orig_w, orig_h = src.size
        base = src.convert("RGBA")

    if base.width > max_width:
        scale = max_width / base.width
        base = base.resize((max_width, int(round(base.height * scale))), Image.Resampling.LANCZOS)

    w, h = base.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    cell_w = w / cols
    cell_h = h / rows

    try:
        font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", max(13, int(w * 0.019)))
    except Exception:
        font = ImageFont.load_default()

    # Draw grid lines (semi-transparent cyan)
    line_clr = (0, 210, 255, 130)
    for c in range(1, cols):
        x = int(round(c * cell_w))
        draw.line([(x, 0), (x, h)], fill=line_clr, width=2)
    for r in range(1, rows):
        y = int(round(r * cell_h))
        draw.line([(0, y), (w, y)], fill=line_clr, width=2)

    # Draw compact cell badges at top-left of each grid cell
    for r in range(rows):
        for c in range(cols):
            label = f"{string.ascii_uppercase[c]}{r + 1}"
            x0 = int(round(c * cell_w)) + 4
            y0 = int(round(r * cell_h)) + 4
            bbox = draw.textbbox((0, 0), label, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            draw.rounded_rectangle(
                [x0, y0, x0 + tw + 10, y0 + th + 6],
                radius=4,
                fill=(15, 23, 42, 165),
            )
            draw.text((x0 + 5, y0 + 2), label, font=font, fill=(248, 250, 252, 235))

    combined = Image.alpha_composite(base, overlay).convert("RGB")
    target = out_path or image_path.with_name(image_path.stem + "_grid.jpg")
    target.parent.mkdir(parents=True, exist_ok=True)
    combined.save(target, format="JPEG", quality=86)
    return target, orig_w, orig_h
