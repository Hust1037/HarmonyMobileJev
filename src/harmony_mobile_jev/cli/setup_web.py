"""Zero-dependency local Web setup dashboard (`hmjev ui` / `hmjev setup --web`).

Binds strictly to `127.0.0.1` so credentials never leave localhost, serves a modern
single-page configuration UI for Brain Mode (Hybrid / Pure Jev / Pure LLM), Jev API,
LLM API, and HarmonyOS devices, and persists directly to `~/.hmjev/config.json`.
"""

from __future__ import annotations

import json
import socket
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .setup_service import (
    apply_and_save_setup,
    get_setup_snapshot,
    list_online_devices,
    probe_jev_connection,
    probe_llm_connection,
)
from .setup_web_html import SETUP_PAGE_BODY, SETUP_PAGE_HEAD
from .setup_web_js import SETUP_PAGE_SCRIPT

SETUP_DASHBOARD_HTML = SETUP_PAGE_HEAD + SETUP_PAGE_BODY + SETUP_PAGE_SCRIPT


def _pick_free_port(host: str, preferred_port: int) -> int:
    for port in (preferred_port, *range(preferred_port + 1, preferred_port + 20), 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    return 0


def dispatch_setup_request(
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    *,
    config_path: Path | None = None,
) -> tuple[int, str, bytes]:
    """Transport-agnostic HTTP router for the local setup dashboard (socket-free & testable)."""
    m = method.upper()
    if m == "GET":
        if path in {"/", "/index.html"}:
            return HTTPStatus.OK, "text/html; charset=utf-8", SETUP_DASHBOARD_HTML.encode("utf-8")
        if path == "/api/state":
            data = json.dumps(get_setup_snapshot(config_path), ensure_ascii=False).encode("utf-8")
            return HTTPStatus.OK, "application/json; charset=utf-8", data
        if path == "/api/devices":
            data = json.dumps(list_online_devices(), ensure_ascii=False).encode("utf-8")
            return HTTPStatus.OK, "application/json; charset=utf-8", data
        err = json.dumps({"ok": False, "error": "Not found"}, ensure_ascii=False).encode("utf-8")
        return HTTPStatus.NOT_FOUND, "application/json; charset=utf-8", err

    if m == "POST":
        payload = body or {}
        try:
            if path == "/api/save":
                res = apply_and_save_setup(payload, config_path=config_path)
                return HTTPStatus.OK, "application/json; charset=utf-8", json.dumps(res, ensure_ascii=False).encode("utf-8")
            if path == "/api/test-jev":
                res = probe_jev_connection(
                    base_url=str(payload.get("base_url") or ""),
                    model=str(payload.get("model") or ""),
                    api_key=str(payload.get("api_key") or ""),
                    config_path=config_path,
                )
                return HTTPStatus.OK, "application/json; charset=utf-8", json.dumps(res, ensure_ascii=False).encode("utf-8")
            if path == "/api/test-llm":
                res = probe_llm_connection(
                    provider=str(payload.get("provider") or ""),
                    base_url=str(payload.get("base_url") or ""),
                    model=str(payload.get("model") or ""),
                    api_key=str(payload.get("api_key") or ""),
                    config_path=config_path,
                )
                return HTTPStatus.OK, "application/json; charset=utf-8", json.dumps(res, ensure_ascii=False).encode("utf-8")
            err = json.dumps({"ok": False, "error": "Not found"}, ensure_ascii=False).encode("utf-8")
            return HTTPStatus.NOT_FOUND, "application/json; charset=utf-8", err
        except Exception as exc:
            err = json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False).encode("utf-8")
            return HTTPStatus.BAD_REQUEST, "application/json; charset=utf-8", err

    err = json.dumps({"ok": False, "error": "Method not allowed"}, ensure_ascii=False).encode("utf-8")
    return HTTPStatus.METHOD_NOT_ALLOWED, "application/json; charset=utf-8", err


def create_setup_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    config_path: Path | None = None,
) -> ThreadingHTTPServer:
    """Create a localhost-only HTTP server hosting the visual setup dashboard."""
    chosen_port = _pick_free_port(host, port)

    class SetupRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # keep terminal clean

        def _write_response(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0 or length > 256_000:
                return {}
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            data = json.loads(raw) if raw.strip() else {}
            return data if isinstance(data, dict) else {}

        def do_GET(self) -> None:
            status, ctype, body = dispatch_setup_request("GET", self.path, config_path=config_path)
            self._write_response(status, ctype, body)

        def do_POST(self) -> None:
            try:
                req_body = self._read_json()
            except Exception as exc:
                err = json.dumps({"ok": False, "error": f"Invalid JSON: {exc}"}).encode("utf-8")
                self._write_response(HTTPStatus.BAD_REQUEST, "application/json; charset=utf-8", err)
                return
            status, ctype, body = dispatch_setup_request("POST", self.path, req_body, config_path=config_path)
            self._write_response(status, ctype, body)

    return ThreadingHTTPServer((host, chosen_port), SetupRequestHandler)


def launch_setup_web(
    *,
    port: int = 8765,
    open_browser: bool = True,
    config_path: Path | None = None,
) -> int:
    """Start the local Web setup dashboard and block until Ctrl+C."""
    server = create_setup_server(host="127.0.0.1", port=port, config_path=config_path)
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}"
    print(f"🌐 HarmonyMobileJev 可视化配置中心已启动：{url}")
    print("   仅监听本机 127.0.0.1，配置直接保存至 ~/.hmjev/config.json（按 Ctrl+C 退出）")
    if open_browser:
        threading.Timer(0.35, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n👋 配置中心已关闭。")
    finally:
        server.server_close()
    return 0
