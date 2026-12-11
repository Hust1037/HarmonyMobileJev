"""High-speed HarmonyOS NEXT driver wrapping optional `hmdriver2` daemon RPC."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

from .hdc_driver import (
    HdcUitestDriver,
    match_bundle_label_in_meta,
    resolve_main_ability_from_meta,
)


class HmDriver2Adapter:
    """Persistent RPC driver for `hmdriver2` with complete app-label & ability resolution."""

    def __init__(
        self,
        serial: str | None = None,
        *,
        driver_instance: Any | None = None,
        hdc_helper: HdcUitestDriver | None = None,
    ) -> None:
        self.serial = serial
        self._bundle_meta_cache: dict[str, str] = {}
        self._app_label_cache: dict[str, str] = {}
        self._hdc_helper = hdc_helper
        if driver_instance is not None:
            self._driver = driver_instance
            return
        try:
            from hmdriver2.driver import Driver  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "hmdriver2 is not installed. Run `pip install hmdriver2` "
                "or switch to `--driver hdc`."
            ) from exc
        self._driver = Driver(serial) if serial else Driver()

    def _get_hdc_helper(self) -> HdcUitestDriver:
        if self._hdc_helper is None:
            self._hdc_helper = HdcUitestDriver(serial=self.serial)
        return self._hdc_helper

    def _get_bundle_meta(self, bundle_name: str) -> str:
        cached = self._bundle_meta_cache.get(bundle_name)
        if cached is not None:
            return cached

        raw = ""
        cmd = f"bm dump -n {shlex.quote(bundle_name)}"
        shell_fn = getattr(self._driver, "shell", None)
        if not callable(shell_fn) and getattr(self._driver, "hdc", None) is not None:
            shell_fn = getattr(self._driver.hdc, "shell", None)
        if callable(shell_fn):
            try:
                out = shell_fn(cmd)
                if isinstance(out, tuple) and out:
                    raw = str(out[0] or "")
                elif out is not None:
                    raw = str(out)
            except Exception:
                raw = ""
        if not raw:
            try:
                raw = self._get_hdc_helper()._get_bundle_meta(bundle_name)
            except Exception:
                raw = ""

        self._bundle_meta_cache[bundle_name] = raw
        return raw

    def _get_app_label_via_driver(self, bundle_name: str) -> str | None:
        if bundle_name in self._app_label_cache:
            return self._app_label_cache[bundle_name] or None
        for attr in ("get_app_info", "app_info"):
            fn = getattr(self._driver, attr, None)
            if not callable(fn):
                continue
            try:
                info = fn(bundle_name)
                if isinstance(info, dict):
                    for key in ("label", "appName", "name", "app_name"):
                        val = str(info.get(key) or "").strip()
                        if val and not val.startswith("$string:"):
                            self._app_label_cache[bundle_name] = val
                            return val
            except Exception:
                continue
        self._app_label_cache[bundle_name] = ""
        return None

    def _resolve_main_ability(self, bundle_name: str) -> str | None:
        return resolve_main_ability_from_meta(self._get_bundle_meta(bundle_name))

    def list_installed_apps(self) -> list[str]:
        if hasattr(self._driver, "list_apps"):
            return sorted(set(str(b) for b in (self._driver.list_apps() or [])))
        return self._get_hdc_helper().list_installed_apps()

    def get_foreground_app(self) -> tuple[str, str]:
        if hasattr(self._driver, "current_app"):
            info = self._driver.current_app()
            if isinstance(info, tuple) and len(info) >= 2:
                return str(info[0] or ""), str(info[1] or "")
            if isinstance(info, dict):
                return str(info.get("bundleName", "")), str(info.get("abilityName", ""))
        return "", ""

    def dump_layout(self) -> dict[str, Any]:
        raw = self._driver.dump_hierarchy()
        if isinstance(raw, str):
            return json.loads(raw)
        return raw if isinstance(raw, dict) else {}

    def observe_snapshot(self) -> tuple[str, str, dict[str, Any]]:
        """Fast RPC observation via persistent daemon (avoids subprocess `hdc` overhead)."""
        fg_bundle, fg_ability = self.get_foreground_app()
        return fg_bundle, fg_ability, self.dump_layout()

    def start_app(self, bundle_name: str, ability_name: str = "EntryAbility") -> None:
        try:
            self._driver.start_app(bundle_name, ability_name)
            return
        except Exception:
            pass
        if ability_name == "EntryAbility":
            resolved = self._resolve_main_ability(bundle_name)
            if resolved and resolved != ability_name:
                try:
                    self._driver.start_app(bundle_name, resolved)
                    return
                except Exception:
                    pass
        if hasattr(self._driver, "start_app"):
            self._driver.start_app(bundle_name)

    def force_stop_app(self, bundle_name: str) -> None:
        if hasattr(self._driver, "stop_app"):
            self._driver.stop_app(bundle_name)

    def find_app_bundle(self, app_query: str, installed_apps: list[str] | None = None) -> str | None:
        """Resolve human app names via bundle substring, hmdriver2 app info, or cached `bm dump -n`."""
        q = app_query.strip().lower()
        if not q:
            return None
        bundles = installed_apps if installed_apps is not None else self.list_installed_apps()
        non_atomic = [b for b in bundles if not b.startswith("com.atomicservice.")]
        third_party = [
            b for b in non_atomic
            if not b.startswith(("com.ohos.", "com.huawei.ohos."))
        ]

        # 1. Fast path: substring match against third-party bundle names (zero RPC/shell overhead)
        for b in third_party:
            if q in b.lower():
                return b

        # 2. Label lookup via hmdriver2 native app_info (if exposed) or cached `bm dump -n` metadata
        for b in third_party:
            label = self._get_app_label_via_driver(b)
            if label and q in label.lower():
                return b
            if match_bundle_label_in_meta(self._get_bundle_meta(b), q):
                return b

        # 3. System bundle substring fallback
        for b in non_atomic:
            if q in b.lower():
                return b
        return None

    def tap(self, x: int, y: int) -> None:
        self._driver.click(int(x), int(y))

    def long_press(self, x: int, y: int) -> None:
        if hasattr(self._driver, "long_click"):
            self._driver.long_click(int(x), int(y))
        else:
            self._driver.click(int(x), int(y))

    def press_enter(self) -> None:
        if hasattr(self._driver, "press_key"):
            self._driver.press_key(2054)

    def input_text(
        self,
        x: int,
        y: int,
        text: str,
        *,
        clear: bool = False,
        submit: bool = False,
    ) -> None:
        self._driver.click(int(x), int(y))
        if clear and hasattr(self._driver, "clear_text"):
            self._driver.clear_text()
        self._driver.input_text(text)
        if submit:
            self.press_enter()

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
