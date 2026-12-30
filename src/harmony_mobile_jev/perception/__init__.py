"""Perception layer: ArkUI layout normalization and L1 anti-injection sanitization."""

from .som_overlay import (
    SOM_DEFAULT_MAX_DIM,
    render_som_screenshot,
    select_som_elements,
    som_enabled,
)
from .ui_normalizer import (
    normalize_harmony_layout,
    normalize_portal_state,
    parse_bounds,
    sanitize_ui_text,
)

__all__ = [
    "SOM_DEFAULT_MAX_DIM",
    "normalize_harmony_layout",
    "normalize_portal_state",
    "parse_bounds",
    "render_som_screenshot",
    "sanitize_ui_text",
    "select_som_elements",
    "som_enabled",
]
