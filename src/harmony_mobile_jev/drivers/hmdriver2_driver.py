"""High-speed HarmonyOS NEXT driver wrapping optional `hmdriver2` daemon RPC."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class HmDriver2Adapter:
    """Adapter for `hmdriver2` (install via `pip install -e '.[hmdriver]'`)."""

    def __init__(self, serial: str | None = None) -> None:
        try:
            from hmdriver2.driver import Driver  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "hmdriver2 is not installed. Run `pip install hmdriver2` "
                "or switch to `--driver hdc`."
            ) from exc
        self._driver = Driver(serial) if serial else Driver()

    def list_installed_apps(self) -> list[str]:
        if hasattr(self._driver, "list_apps"):
            return sorted(self._driver.list_apps())
        return []

    def get_foreground_app(self) -> tuple[str, str]:
        if hasattr(self._driver, "current_app"):
            info = self._driver.current_app()
            if isinstance(info, tuple) and len(info) >= 2:
                return str(info[0]), str(info[1])
            if isinstance(info, dict):
                return str(info.get("bundleName", "")), str(info.get("abilityName", ""))
        return "", ""

    def dump_layout(self) -> dict[str, Any]:
        return self._driver.dump_hierarchy()

    def start_app(self, bundle_name: str, ability_name: str = "EntryAbility") -> None:
        self._driver.start_app(bundle_name, ability_name)

    def force_stop_app(self, bundle_name: str) -> None:
        if hasattr(self._driver, "stop_app"):
            self._driver.stop_app(bundle_name)

    def tap(self, x: int, y: int) -> None:
        self._driver.click(int(x), int(y))

    def input_text(self, x: int, y: int, text: str) -> None:
        self._driver.click(int(x), int(y))
        self._driver.input_text(text)

    def swipe(
        self, x1: int, y1: int, x2: int, y2: int, speed: int = 1200
    ) -> None:
        self._driver.swipe(int(x1), int(y1), int(x2), int(y2), speed=int(speed))

    def press_back(self) -> None:
        self._driver.go_back()

    def press_home(self) -> None:
        self._driver.go_home()

    def screenshot(self, save_path: Path) -> Path | None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        self._driver.screenshot(str(save_path))
        return save_path if save_path.exists() else None
