"""High-speed HarmonyOS NEXT driver wrapping optional `hmdriver2` daemon RPC."""

from __future__ import annotations

import json
import os
import shlex
import time
from pathlib import Path
from typing import Any

from .base import resolve_app_bundle_with_lookup
from .hdc_driver import (
    _AUXILIARY_FG_BUNDLES,
    HdcUitestDriver,
    match_bundle_label_in_meta,
    parse_all_foreground_missions_from_aa_dump,
    parse_foreground_from_aa_dump,
    resolve_hdc_bin,
    resolve_main_ability_from_meta,
)


def _ensure_hdc_in_path() -> None:
    """Expose resolved `hdc` directory on PATH so `hmdriver2`'s `/bin/sh -c hdc ...` succeeds."""
    hdc_bin = resolve_hdc_bin()
    if hdc_bin and os.path.isabs(hdc_bin):
        hdc_dir = str(Path(hdc_bin).parent)
        cur_path = os.environ.get("PATH", "")
        parts = cur_path.split(os.pathsep) if cur_path else []
        if hdc_dir not in parts:
            os.environ["PATH"] = f"{hdc_dir}{os.pathsep}{cur_path}" if cur_path else hdc_dir


def _install_framed_recv_patch(client: Any) -> bool:
    """Wrap HmClient._recv_msg with newline/JSON-framed reading so >4KB payloads never truncate."""
    if (
        client is None
        or not callable(getattr(client, "_recv_msg", None))
        or not hasattr(client, "sock")
    ):
        return False
    if getattr(client, "_hmjev_framed_recv_installed", False):
        return True

    def _framed_recv_msg(buff_size: int = 4096, decode: bool = False, print: bool = True):
        sock = getattr(client, "sock", None)
        if sock is None:
            return "" if decode else bytearray()
        if getattr(client, "_hmjev_rx_sock", None) is not sock:
            client._hmjev_rx_sock = sock
            client._hmjev_rx_buf = bytearray()
        rx_buf: bytearray = client._hmjev_rx_buf
        read_chunk = max(int(buff_size or 4096), 65536)
        decoder = json.JSONDecoder()

        try:
            while True:
                nl_idx = rx_buf.find(b"\n")
                if nl_idx != -1:
                    frame = bytes(rx_buf[:nl_idx])
                    del rx_buf[: nl_idx + 1]
                    return frame.decode("utf-8", errors="replace") if decode else bytearray(frame)
                if rx_buf:
                    try:
                        txt = rx_buf.decode("utf-8")
                        stripped = txt.lstrip()
                        if stripped.startswith("{"):
                            lead = len(txt) - len(stripped)
                            _, end_pos = decoder.raw_decode(stripped)
                            consumed = len(txt[: lead + end_pos].encode("utf-8"))
                            frame = bytes(rx_buf[:consumed])
                            del rx_buf[:consumed]
                            return frame.decode("utf-8", errors="replace") if decode else bytearray(frame)
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        pass
                chunk = sock.recv(read_chunk)
                if not chunk:
                    frame = bytes(rx_buf)
                    rx_buf.clear()
                    return frame.decode("utf-8", errors="replace") if decode else bytearray(frame)
                rx_buf.extend(chunk)
        except Exception:
            rx_buf.clear()
            return "" if decode else bytearray()

    client._recv_msg = _framed_recv_msg
    client._hmjev_framed_recv_installed = True
    return True


def _dominant_bundle_from_layout(tree: dict[str, Any]) -> tuple[str, str]:
    """Infer active non-auxiliary `(bundle, ability)` directly from a raw layout tree."""
    counts: dict[str, int] = {}
    abilities: dict[str, str] = {}
    stack: list[Any] = [tree]
    while stack:
        node = stack.pop()
        if not isinstance(node, dict):
            continue
        attrs = node.get("attributes") or {}
        if attrs.get("visible") is not False:
            bundle = str(attrs.get("bundleName") or "").strip()
            low_b = bundle.lower()
            if (
                bundle
                and bundle not in _AUXILIARY_FG_BUNDLES
                and "permissionmanager" not in low_b
                and not any(tok in low_b for tok in ("inputmethod", "keyboard", ".ime"))
            ):
                counts[bundle] = counts.get(bundle, 0) + 1
                ab = str(attrs.get("abilityName") or "").strip()
                if ab and bundle not in abilities:
                    abilities[bundle] = ab
        children = node.get("children")
        if isinstance(children, list):
            stack.extend(children)
    if not counts:
        return "", ""
    best = max(counts, key=lambda b: counts[b])
    return best, abilities.get(best, "")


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
        self._capture_layout_supported: bool | None = None
        self._socket_layout_api: str | None = None
        self._last_obs_fg: tuple[str, str] = ("", "")
        self._last_obs_monotonic: float = 0.0
        self._last_aa_fg_bundles: frozenset[str] = frozenset()
        if driver_instance is not None:
            self._driver = driver_instance
            _install_framed_recv_patch(getattr(self._driver, "_client", None))
            return
        _ensure_hdc_in_path()
        try:
            from hmdriver2.driver import Driver  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "hmdriver2 is not installed. Run `pip install hmdriver2` "
                "or switch to `--driver hdc`."
            ) from exc
        self._driver = Driver(serial) if serial else Driver()
        _install_framed_recv_patch(getattr(self._driver, "_client", None))

    def _get_hdc_helper(self) -> HdcUitestDriver:
        if self._hdc_helper is None:
            self._hdc_helper = HdcUitestDriver(serial=self.serial)
        return self._hdc_helper

    def _run_driver_shell(self, cmd: str) -> str | None:
        shell_fn = getattr(self._driver, "shell", None)
        if not callable(shell_fn) and getattr(self._driver, "hdc", None) is not None:
            shell_fn = getattr(self._driver.hdc, "shell", None)
        if not callable(shell_fn):
            return None
        try:
            out = shell_fn(cmd)
            if isinstance(out, tuple) and out:
                return str(out[0] or "")
            return "" if out is None else str(out)
        except Exception:
            return None

    def _get_bundle_meta(self, bundle_name: str) -> str:
        cached = self._bundle_meta_cache.get(bundle_name)
        if cached is not None:
            return cached

        raw = self._run_driver_shell(f"bm dump -n {shlex.quote(bundle_name)}") or ""
        if not raw:
            try:
                raw = self._get_hdc_helper()._get_bundle_meta(bundle_name)
            except Exception:
                raw = ""

        self._bundle_meta_cache[bundle_name] = raw
        return raw

    def _get_app_label_via_driver(self, bundle_name: str) -> tuple[str | None, bool]:
        """Return `(readable_label, driver_returned_metadata)` without duplicate `bm dump -n` calls."""
        if bundle_name in self._app_label_cache:
            cached = self._app_label_cache[bundle_name]
            if cached == "__META_CHECKED_EMPTY__":
                return None, True
            return (cached or None), bool(cached)
        saw_non_empty_dict = False
        for attr in ("get_app_info", "app_info"):
            fn = getattr(self._driver, attr, None)
            if not callable(fn):
                continue
            try:
                info = fn(bundle_name)
                if isinstance(info, dict) and info:
                    saw_non_empty_dict = True
                    for key in ("label", "appName", "name", "app_name"):
                        val = str(info.get(key) or "").strip()
                        if val and not val.startswith("$string:"):
                            self._app_label_cache[bundle_name] = val
                            return val, True
            except Exception:
                continue
        if saw_non_empty_dict:
            self._app_label_cache[bundle_name] = "__META_CHECKED_EMPTY__"
            return None, True
        return None, False

    def _resolve_main_ability(self, bundle_name: str) -> str | None:
        return resolve_main_ability_from_meta(self._get_bundle_meta(bundle_name))

    def list_installed_apps(self) -> list[str]:
        if hasattr(self._driver, "list_apps"):
            fn = self._driver.list_apps
            apps: Any = None
            try:
                # hmdriver2 defaults to include_system_apps=False and filters out
                # `com.huawei*` system bundles such as Settings; request all apps.
                apps = fn(include_system_apps=True)
            except TypeError:
                try:
                    apps = fn(True)
                except TypeError:
                    apps = fn()
            except Exception:
                apps = None
            if apps:
                return sorted(set(str(b) for b in apps if str(b).strip()))
        return self._get_hdc_helper().list_installed_apps()

    def get_foreground_app(self) -> tuple[str, str]:
        fg_bundle, fg_ability = "", ""
        if hasattr(self._driver, "current_app"):
            info = self._driver.current_app()
            if isinstance(info, tuple) and len(info) >= 2:
                fg_bundle, fg_ability = str(info[0] or ""), str(info[1] or "")
            elif isinstance(info, dict):
                fg_bundle, fg_ability = (
                    str(info.get("bundleName", "")),
                    str(info.get("abilityName", "")),
                )
        # hmdriver2's current_app() returns `results[0]`, which can pick an auxiliary
        # system/shell `#FOREGROUND` mission ahead of the active user app.
        if fg_bundle in _AUXILIARY_FG_BUNDLES:
            aa_text = self._run_driver_shell("aa dump -l")
            if aa_text:
                alt_b, alt_a = parse_foreground_from_aa_dump(aa_text)
                if alt_b and alt_b not in _AUXILIARY_FG_BUNDLES:
                    return alt_b, alt_a
        return fg_bundle, fg_ability

    def _dump_layout_via_socket(self) -> dict[str, Any] | None:
        if self._capture_layout_supported is False:
            return None
        client = getattr(self._driver, "_client", None)
        if client is None or not callable(getattr(client, "invoke_captures", None)):
            return None
        if not _install_framed_recv_patch(client):
            return None
        apis_to_try = (
            (self._socket_layout_api,)
            if self._socket_layout_api
            else ("dumpLayout", "captureLayout")
        )
        for api_name in apis_to_try:
            try:
                resp = client.invoke_captures(api_name)
                raw = getattr(resp, "result", None)
                if isinstance(raw, str):
                    raw = json.loads(raw)
                if isinstance(raw, dict) and raw:
                    self._capture_layout_supported = True
                    self._socket_layout_api = api_name
                    return raw
            except Exception as exc:
                low_err = str(exc).lower()
                if hasattr(client, "_hmjev_rx_buf"):
                    client._hmjev_rx_buf.clear()
                if "illegal capture api" in low_err or "not support" in low_err:
                    continue
                if self._capture_layout_supported is None:
                    self._capture_layout_supported = False
                return None
        if self._capture_layout_supported is None:
            self._capture_layout_supported = False
        return None

    def dump_layout(self) -> dict[str, Any]:
        sock_layout = self._dump_layout_via_socket()
        if sock_layout is not None:
            return sock_layout
        raw = self._driver.dump_hierarchy()
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"hmdriver2 dump_hierarchy returned malformed JSON: {exc}") from exc
        else:
            parsed = raw
        if not isinstance(parsed, dict) or not parsed:
            raise RuntimeError("hmdriver2 dump_hierarchy returned empty layout")
        return parsed

    def _record_observation_cache(
        self, fg_bundle: str, fg_ability: str, aa_out: str = ""
    ) -> None:
        self._last_obs_fg = (str(fg_bundle or ""), str(fg_ability or ""))
        self._last_obs_monotonic = time.monotonic()
        if aa_out:
            missions = parse_all_foreground_missions_from_aa_dump(aa_out)
            self._last_aa_fg_bundles = frozenset(b for b, _ in missions if b)
        elif fg_bundle:
            self._last_aa_fg_bundles = frozenset({str(fg_bundle)})
        else:
            self._last_aa_fg_bundles = frozenset()

    def _invalidate_observation_cache(self) -> None:
        self._last_obs_fg = ("", "")
        self._last_obs_monotonic = 0.0
        self._last_aa_fg_bundles = frozenset()

    def get_cached_foreground_app(
        self, max_age_sec: float = 2.5
    ) -> tuple[str, str] | None:
        """Return cached `(bundle, ability)` if observed within `max_age_sec`, else None."""
        if (
            self._last_obs_fg[0]
            and self._last_obs_monotonic > 0.0
            and (time.monotonic() - self._last_obs_monotonic) <= max_age_sec
        ):
            return self._last_obs_fg
        return None

    def is_bundle_in_foreground(
        self, expected_bundle: str, *, max_cache_age_sec: float = 2.5
    ) -> tuple[bool, str]:
        """Check whether `expected_bundle` is still active foreground without spurious shell dumps."""
        expected = str(expected_bundle or "").strip()
        if not expected:
            return True, ""
        if (
            self._last_obs_monotonic > 0.0
            and (time.monotonic() - self._last_obs_monotonic) <= max_cache_age_sec
            and (
                expected == self._last_obs_fg[0]
                or expected in self._last_aa_fg_bundles
            )
        ):
            return True, expected

        aa_text = self._run_driver_shell("aa dump -l")
        if aa_text:
            missions = parse_all_foreground_missions_from_aa_dump(aa_text)
            if missions:
                if any(b == expected for b, _ in missions):
                    return True, expected
                primary_b, _ = parse_foreground_from_aa_dump(aa_text)
                return False, primary_b

        cur_b, _ = self.get_foreground_app()
        return (not cur_b or cur_b == expected), cur_b

    def observe_snapshot(self) -> tuple[str, str, dict[str, Any]]:
        """Prefer framed 8012 socket layout capture; fall back to merged shell + recv."""
        if type(self).dump_layout is HmDriver2Adapter.dump_layout:
            sock_layout = self._dump_layout_via_socket()
            if sock_layout is not None:
                if type(self).get_foreground_app is HmDriver2Adapter.get_foreground_app:
                    tree_b, tree_a = _dominant_bundle_from_layout(sock_layout)
                    if tree_b:
                        self._record_observation_cache(tree_b, tree_a)
                        return tree_b, tree_a, sock_layout
                fg_bundle, fg_ability = self.get_foreground_app()
                self._record_observation_cache(fg_bundle, fg_ability)
                return fg_bundle, fg_ability, sock_layout
        if (
            type(self).get_foreground_app is HmDriver2Adapter.get_foreground_app
            and type(self).dump_layout is HmDriver2Adapter.dump_layout
        ):
            hdc_helper = self._get_hdc_helper()
            marker = "__HMJEV_SPLIT__"
            combined = self._run_driver_shell(
                f"aa dump -l; echo {marker}; rm -f {hdc_helper.REMOTE_LAYOUT_PATH} && uitest dumpLayout -p {hdc_helper.REMOTE_LAYOUT_PATH}"
            )
            if combined and marker in combined:
                aa_out, _, dump_out = combined.partition(marker)
                fg_bundle, fg_ability = parse_foreground_from_aa_dump(aa_out)
                self._record_observation_cache(fg_bundle, fg_ability, aa_out=aa_out)
                if "error" not in dump_out.lower() or "saved" in dump_out.lower():
                    try:
                        return fg_bundle, fg_ability, hdc_helper._recv_remote_layout()
                    except Exception:
                        pass
                return fg_bundle, fg_ability, self.dump_layout()
        fg_bundle, fg_ability = self.get_foreground_app()
        self._record_observation_cache(fg_bundle, fg_ability)
        return fg_bundle, fg_ability, self.dump_layout()

    def start_app(self, bundle_name: str, ability_name: str = "EntryAbility") -> None:
        self._invalidate_observation_cache()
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
        self._invalidate_observation_cache()
        if hasattr(self._driver, "stop_app"):
            self._driver.stop_app(bundle_name)

    def find_app_bundle(self, app_query: str, installed_apps: list[str] | None = None) -> str | None:
        """Resolve human app names via bundle substring, hmdriver2 app info, or cached `bm dump -n`."""
        q = app_query.strip().lower()
        bundles = installed_apps if installed_apps is not None else self.list_installed_apps()

        def _lookup(bundle_name: str) -> bool:
            label, driver_checked_meta = self._get_app_label_via_driver(bundle_name)
            if label and q in label.lower():
                return True
            if driver_checked_meta:
                return False
            return match_bundle_label_in_meta(self._get_bundle_meta(bundle_name), q)

        return resolve_app_bundle_with_lookup(q, bundles, label_lookup=_lookup)

    def tap(self, x: int, y: int) -> None:
        self._invalidate_observation_cache()
        self._driver.click(int(x), int(y))

    def long_press(self, x: int, y: int) -> None:
        self._invalidate_observation_cache()
        if hasattr(self._driver, "long_click"):
            self._driver.long_click(int(x), int(y))
            return
        raise RuntimeError("hmdriver2 driver does not expose `long_click`")

    def press_enter(self) -> None:
        self._invalidate_observation_cache()
        if hasattr(self._driver, "press_key"):
            self._driver.press_key(2054)
            return
        raise RuntimeError("hmdriver2 driver does not expose `press_key`")

    def input_text(
        self,
        x: int,
        y: int,
        text: str,
        *,
        clear: bool = False,
        submit: bool = False,
    ) -> None:
        self._invalidate_observation_cache()
        self._driver.click(int(x), int(y))
        if clear:
            if hasattr(self._driver, "clear_text"):
                self._driver.clear_text()
            elif hasattr(self._driver, "shell"):
                self._driver.shell("uitest uiInput keyEvent 2072 2017")
                self._driver.shell("uitest uiInput keyEvent 2055")
            elif hasattr(self._driver, "press_key"):
                self._driver.press_key(2055)
        self._driver.input_text(text)
        if submit:
            self.press_enter()

    def swipe(
        self, x1: int, y1: int, x2: int, y2: int, speed: int = 1200
    ) -> None:
        self._invalidate_observation_cache()
        self._driver.swipe(int(x1), int(y1), int(x2), int(y2), speed=int(speed))

    def press_back(self) -> None:
        self._invalidate_observation_cache()
        self._driver.go_back()

    def press_home(self) -> None:
        self._invalidate_observation_cache()
        self._driver.go_home()

    def screenshot(self, save_path: Path) -> Path | None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        self._driver.screenshot(str(save_path))
        return save_path if save_path.exists() else None
