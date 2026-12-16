"""High-speed device driver talking to on-device HarmonyPortal HTTP Keep-Alive daemon."""

from __future__ import annotations

import http.client
import json
import os
import shlex
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from ...perception.ui_normalizer import DEFAULT_MAX_ELEMENTS
from .base import resolve_app_bundle_with_lookup
from .hdc_driver import resolve_hdc_bin


class PortalError(RuntimeError):
    """Raised when communication with the HarmonyPortal device daemon fails."""


class PortalDriver:
    """Persistent HTTP Keep-Alive driver for `hm_portal` running on rooted HarmonyOS/OpenHarmony."""

    REMOTE_BIN_PATH = "/data/local/tmp/hm_portal"
    REMOTE_LOG_PATH = "/data/local/tmp/hm_portal.log"

    def __init__(
        self,
        serial: str | None = None,
        *,
        host: str = "127.0.0.1",
        local_port: int | None = None,
        remote_port: int = 8015,
        hdc_bin: str = "hdc",
        timeout_sec: float = 10.0,
        auto_forward: bool = True,
        auto_launch_daemon: bool = True,
    ) -> None:
        self.serial = serial
        self.host = host
        self.local_port = int(local_port or os.getenv("HMJEV_PORTAL_PORT", str(remote_port)))
        self.remote_port = int(remote_port)
        self.hdc_bin = resolve_hdc_bin(hdc_bin)
        self.timeout_sec = float(timeout_sec)
        self.auto_forward = auto_forward
        self.auto_launch_daemon = auto_launch_daemon

        self._conn_lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None
        self._app_labels: dict[str, str] = {}
        self._app_abilities: dict[str, str] = {}
        self._apps_loaded = False
        self._last_fg: tuple[str, str] = ("", "")

        if self.auto_forward:
            self._ensure_ready()

    def _base_hdc_cmd(self) -> list[str]:
        cmd = [self.hdc_bin]
        if self.serial:
            cmd.extend(["-t", self.serial])
        return cmd

    def _run_hdc(self, args: list[str], timeout: float = 10.0) -> tuple[int, str, str]:
        proc = subprocess.run(
            self._base_hdc_cmd() + args,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr

    def _ensure_forward(self) -> None:
        rc, out, err = self._run_hdc(
            ["fport", f"tcp:{self.local_port}", f"tcp:{self.remote_port}"],
            timeout=8.0,
        )
        combined = f"{out}\n{err}".lower()
        if rc != 0 and "already" not in combined and "exist" not in combined:
            raise PortalError(
                f"Failed to forward port tcp:{self.local_port} -> tcp:{self.remote_port}: {out or err}"
            )

    def _launch_remote_daemon(self) -> None:
        rc, out, _ = self._run_hdc(["shell", f"ls -l {shlex.quote(self.REMOTE_BIN_PATH)}"], timeout=8.0)
        if rc != 0 or "No such file" in out:
            raise PortalError(
                f"Device daemon {self.REMOTE_BIN_PATH} not found. Build and push `native/hm_portal` first."
            )
        start_cmd = (
            f"chmod +x {shlex.quote(self.REMOTE_BIN_PATH)} && "
            f"param set persist.ace.testmode.enabled 1 >/dev/null 2>&1 || true; "
            f"nohup {shlex.quote(self.REMOTE_BIN_PATH)} --port {self.remote_port} "
            f">{shlex.quote(self.REMOTE_LOG_PATH)} 2>&1 &"
        )
        self._run_hdc(["shell", start_cmd], timeout=8.0)

    def _ensure_ready(self) -> None:
        self._ensure_forward()
        try:
            self.health()
            return
        except Exception:
            if not self.auto_launch_daemon:
                raise
        self._launch_remote_daemon()
        deadline = time.monotonic() + 4.0
        last_exc: Exception | None = None
        while time.monotonic() < deadline:
            time.sleep(0.25)
            try:
                self.health()
                return
            except Exception as exc:
                last_exc = exc
        raise PortalError(f"Portal daemon failed to respond on {self.host}:{self.local_port}: {last_exc}")

    def close(self) -> None:
        with self._conn_lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    def _close_locked(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _request(
        self,
        method: str,
        path: str,
        json_body: dict[str, Any] | None = None,
    ) -> tuple[int, str, bytes]:
        payload_bytes = (
            json.dumps(json_body, ensure_ascii=False).encode("utf-8")
            if json_body is not None
            else b""
        )
        headers = {"Connection": "keep-alive"}
        if json_body is not None:
            headers["Content-Type"] = "application/json; charset=utf-8"

        with self._conn_lock:
            last_exc: Exception | None = None
            for attempt in range(2):
                try:
                    if self._conn is None:
                        self._conn = http.client.HTTPConnection(
                            self.host,
                            self.local_port,
                            timeout=self.timeout_sec,
                        )
                    self._conn.request(method, path, body=payload_bytes, headers=headers)
                    resp = self._conn.getresponse()
                    raw = resp.read()
                    ctype = resp.getheader("Content-Type", "")
                    if (resp.getheader("Connection") or "").lower() == "close":
                        self._close_locked()
                    return int(resp.status), ctype, raw
                except (
                    http.client.HTTPException,
                    ConnectionError,
                    TimeoutError,
                    OSError,
                ) as exc:
                    last_exc = exc
                    self._close_locked()
                    if attempt == 0:
                        continue
            raise PortalError(f"Portal request {method} {path} failed: {last_exc}") from last_exc

    def _request_json(
        self,
        method: str,
        path: str,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        status, _, raw = self._request(method, path, json_body=json_body)
        try:
            parsed = json.loads(raw.decode("utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            raise PortalError(f"Portal returned invalid JSON on {path}: {exc}") from exc
        if status >= 400 or (isinstance(parsed, dict) and parsed.get("ok") is False):
            err_msg = parsed.get("error") if isinstance(parsed, dict) else raw.decode("utf-8", errors="replace")
            raise PortalError(f"Portal HTTP {status} on {path}: {err_msg}")
        if not isinstance(parsed, dict):
            raise PortalError(f"Portal returned non-object JSON on {path}")
        return parsed

    def health(self) -> dict[str, Any]:
        return self._request_json("GET", "/health")

    def _ensure_apps_loaded(self, refresh: bool = False) -> None:
        if self._apps_loaded and not refresh:
            return
        data = self._request_json("GET", "/apps?refresh=1" if refresh else "/apps")
        labels: dict[str, str] = {}
        abilities: dict[str, str] = {}
        for item in data.get("apps") or []:
            if not isinstance(item, dict):
                continue
            b = str(item.get("bundle") or "").strip()
            if not b:
                continue
            lbl = str(item.get("label") or "").strip()
            ab = str(item.get("main_ability") or "").strip()
            if lbl:
                labels[b] = lbl
            if ab:
                abilities[b] = ab
        self._app_labels = labels
        self._app_abilities = abilities
        self._apps_loaded = True

    def list_installed_apps(self) -> list[str]:
        self._ensure_apps_loaded()
        return sorted(self._app_labels.keys() | self._app_abilities.keys())

    def find_app_bundle(
        self,
        app_query: str,
        installed_apps: list[str] | None = None,
    ) -> str | None:
        self._ensure_apps_loaded()
        q = app_query.strip().lower()
        bundles = installed_apps if installed_apps is not None else self.list_installed_apps()

        def _lookup(bundle_name: str) -> bool:
            lbl = self._app_labels.get(bundle_name, "")
            return bool(lbl and q in lbl.lower())

        return resolve_app_bundle_with_lookup(q, bundles, label_lookup=_lookup)

    def observe_snapshot(self, max_elements: int = DEFAULT_MAX_ELEMENTS) -> tuple[str, str, dict[str, Any]]:
        payload = self._request_json("GET", f"/state?max_elements={int(max_elements)}")
        fg_bundle = str(payload.get("fg_bundle") or "")
        fg_ability = str(payload.get("fg_ability") or "")
        self._last_fg = (fg_bundle, fg_ability)
        return fg_bundle, fg_ability, payload

    def get_foreground_app(self) -> tuple[str, str]:
        fg_bundle, fg_ability, _ = self.observe_snapshot(max_elements=1)
        return fg_bundle, fg_ability

    def dump_layout(self) -> dict[str, Any]:
        _, _, payload = self.observe_snapshot(max_elements=DEFAULT_MAX_ELEMENTS)
        return payload

    def start_app(self, bundle_name: str, ability_name: str = "EntryAbility") -> None:
        resolved_ab = ability_name
        if resolved_ab == "EntryAbility":
            resolved_ab = self._app_abilities.get(bundle_name) or ability_name
        self._request_json(
            "POST",
            "/action",
            {"op": "launch_app", "bundle": bundle_name, "ability": resolved_ab},
        )

    def force_stop_app(self, bundle_name: str) -> None:
        self._request_json("POST", "/action", {"op": "force_stop", "bundle": bundle_name})

    def tap(self, x: int, y: int) -> None:
        self._request_json("POST", "/action", {"op": "tap", "x": int(x), "y": int(y)})

    def long_press(self, x: int, y: int) -> None:
        self._request_json("POST", "/action", {"op": "long_press", "x": int(x), "y": int(y)})

    def press_enter(self) -> None:
        self._request_json("POST", "/action", {"op": "press_enter"})

    def input_text(
        self,
        x: int,
        y: int,
        text: str,
        *,
        clear: bool = False,
        submit: bool = False,
    ) -> None:
        self._request_json(
            "POST",
            "/action",
            {
                "op": "input_text",
                "x": int(x),
                "y": int(y),
                "text": str(text),
                "clear": bool(clear),
                "submit": bool(submit),
            },
        )

    def swipe(self, x1: int, y1: int, x2: int, y2: int, speed: int = 1200) -> None:
        self._request_json(
            "POST",
            "/action",
            {
                "op": "swipe",
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
                "speed": int(speed),
            },
        )

    def press_back(self) -> None:
        self._request_json("POST", "/action", {"op": "back"})

    def press_home(self) -> None:
        self._request_json("POST", "/action", {"op": "home"})

    def screenshot(self, save_path: Path) -> Path | None:
        try:
            status, _, raw = self._request("GET", "/screenshot")
            if status != 200 or not raw:
                return None
            save_path.parent.mkdir(parents=True, exist_ok=True)
            save_path.write_bytes(raw)
            return save_path if save_path.is_file() and save_path.stat().st_size > 0 else None
        except Exception:
            return None
