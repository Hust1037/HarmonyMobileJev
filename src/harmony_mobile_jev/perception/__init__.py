"""Perception layer: ArkUI layout normalization, L1 anti-injection, OCR & visual grid overlay."""

from .grid_overlay import draw_grid_overlay, grid_cell_to_xy
from .ocr_extractor import OcrBackend, build_default_ocr_backend, ocr_image_to_screen
from .ui_normalizer import (
    normalize_harmony_layout,
    normalize_portal_state,
    parse_bounds,
    sanitize_ui_text,
)

__all__ = [
    "OcrBackend",
    "build_default_ocr_backend",
    "draw_grid_overlay",
    "grid_cell_to_xy",
    "normalize_harmony_layout",
    "normalize_portal_state",
    "ocr_image_to_screen",
    "parse_bounds",
    "sanitize_ui_text",
]
