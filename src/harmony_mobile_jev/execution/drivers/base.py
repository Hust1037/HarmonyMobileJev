"""Abstract driver interface for HarmonyOS NEXT device automation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol


class HarmonyDriver(Protocol):
    """Unified HarmonyOS device adapter mirroring mobile-jev's device bridge."""

    def list_installed_apps(self) -> list[str]:
        """Return installed bundle names on the HarmonyOS device."""
        ...

    def get_foreground_app(self) -> tuple[str, str]:
        """Return (bundle_name, ability_name) currently in the foreground."""
        ...

    def dump_layout(self) -> dict[str, Any]:
        """Dump the current ArkUI accessibility / layout JSON tree."""
        ...

    def start_app(self, bundle_name: str, ability_name: str = "EntryAbility") -> None:
        """Launch a HarmonyOS application ability."""
        ...

    def force_stop_app(self, bundle_name: str) -> None:
        """Force-stop an application by bundle name."""
        ...

    def tap(self, x: int, y: int) -> None:
        """Simulate a single tap at absolute screen coordinates (x, y)."""
        ...

    def input_text(self, x: int, y: int, text: str) -> None:
        """Focus (x, y) and input text (supporting Chinese via clipboard fallback)."""
        ...

    def swipe(
        self, x1: int, y1: int, x2: int, y2: int, speed: int = 1200
    ) -> None:
        """Swipe from (x1, y1) to (x2, y2)."""
        ...

    def press_back(self) -> None:
        """Press system Back key."""
        ...

    def press_home(self) -> None:
        """Press system Home key."""
        ...

    def screenshot(self, save_path: Path) -> Path | None:
        """Capture current screen PNG to save_path; return Path or None if unavailable."""
        ...
