"""Command-line interface package for `hmjev` / `hmrun`."""

from .main import VALID_BRAINS, _resolve_brain, _resolve_vision_flags, build_parser, main
from .setup_tui import TerminalSetupWizard
from .setup_web import create_setup_server, launch_setup_web

__all__ = [
    "TerminalSetupWizard",
    "VALID_BRAINS",
    "_resolve_brain",
    "_resolve_vision_flags",
    "build_parser",
    "create_setup_server",
    "launch_setup_web",
    "main",
]
