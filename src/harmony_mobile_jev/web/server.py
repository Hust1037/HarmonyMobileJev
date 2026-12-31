"""Zero-dependency local HTTP + SSE server for `hmjev web` Live Inspector & SoM Workbench."""

from __future__ import annotations

import json
import mimetypes
import queue
import socket
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from .frontend_html import WORKBENCH_HTML_HEAD_AND_BODY
from .frontend_js import WORKBENCH_SCRIPT
from .session_manager import WorkbenchSessionManager
from .trace_store import list_traces, load_trace_detail, resolve_trace_file

WORKBENCH_HTML = WORKBENCH_HTML_HEAD_AND_BODY + WORKBENCH_SCRIPT


def _pick_free_port(host: str, preferred_port: int) -> int:
    for port in (preferred_port, *range(preferred_port + 1, preferred_port + 20), 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    return 0


def _json_response(status: int, payload: Any) -> tuple[int, str, bytes]:
    return (
        int(status),
        "application/json; charset=utf-8",
        json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8"),
    )


def dispatch_workbench_request(
    method: str,
    raw_path: str,
    body: dict[str, Any] | None = None,
    *,
    manager: WorkbenchSessionManager,
) -> tuple[int, str, bytes]:
    """Transport-agnostic router for the Web Workbench (testable without sockets)."""
    parsed = urlparse(raw_path)
    path = unquote(parsed.path or "/")
    query = parse_qs(parsed.query)
    m = method.upper()

    if m == "GET":
        if path in {"/", "/index.html"}:
            return HTTPStatus.OK, "text/html; charset=utf-8", WORKBENCH_HTML.encode("utf-8")
        if path == "/api/session":
            return _json_response(HTTPStatus.OK, manager.get_snapshot())
        if path == "/api/devices":
            return _json_response(HTTPStatus.OK, manager.list_devices())
        if path == "/api/apps":
            serial = (query.get("serial") or [None])[0]
            return _json_response(HTTPStatus.OK, {"ok": True, "apps": manager.list_apps(serial=serial)})
        if path == "/api/traces":
            return _json_response(HTTPStatus.OK, {"ok": True, "traces": list_traces(manager.traces_root)})
        if path == "/api/prompts":
            return _json_response(HTTPStatus.OK, manager.get_scenario_prompts())
        if path.startswith("/api/traces/"):
            rest = path[len("/api/traces/") :]
            if "/file/" in rest:
                trace_name, rel_path = rest.split("/file/", 1)
                target = resolve_trace_file(manager.traces_root, trace_name, rel_path)
                if target is None:
                    return _json_response(HTTPStatus.NOT_FOUND, {"ok": False, "error": "File not found"})
                ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                return HTTPStatus.OK, ctype, target.read_bytes()
            detail = load_trace_detail(manager.traces_root, rest)
            if detail is None:
                return _json_response(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Trace not found"})
            return _json_response(HTTPStatus.OK, {"ok": True, **detail})
        if path == "/api/live/frame.jpg":
            serial = (query.get("serial") or [None])[0]
            refresh = (query.get("refresh") or ["0"])[0] in {"1", "true", "yes"}
            img = manager.capture_live_frame(serial=serial, refresh=refresh)
            if not img:
                return _json_response(HTTPStatus.NO_CONTENT, {"ok": False})
            ctype = "image/png" if img.startswith(b"\x89PNG") else "image/jpeg"
            return HTTPStatus.OK, ctype, img
        return _json_response(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})

    if m == "POST":
        payload = body or {}
        if path == "/api/run/start":
            ok, res = manager.start_run(payload)
            return _json_response(HTTPStatus.OK if ok else HTTPStatus.CONFLICT, res)
        if path == "/api/run/stop":
            return _json_response(HTTPStatus.OK, manager.stop_run())
        if path == "/api/prompts":
            ok, res = manager.save_scenario_prompt(payload)
            return _json_response(HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST, res)
        return _json_response(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})

    return _json_response(HTTPStatus.METHOD_NOT_ALLOWED, {"ok": False, "error": "Method not allowed"})


def create_workbench_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8766,
    traces_root: Path | None = None,
    manager: WorkbenchSessionManager | None = None,
) -> ThreadingHTTPServer:
    """Create a localhost-only HTTP + SSE server hosting the Live Inspector Workbench."""
    mgr = manager or WorkbenchSessionManager(traces_root=traces_root)
    chosen_port = _pick_free_port(host, port)

    class WorkbenchHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _write_response(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if status != HTTPStatus.NO_CONTENT and body:
                self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0 or length > 512_000:
                return {}
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            data = json.loads(raw) if raw.strip() else {}
            return data if isinstance(data, dict) else {}

        def _stream_sse(self) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            sub = mgr.subscribe()
            try:
                self.wfile.write(b": connected\n\n")
                self.wfile.flush()
                while True:
                    try:
                        chunk = sub.get(timeout=15.0)
                        self.wfile.write(chunk.encode("utf-8"))
                        self.wfile.flush()
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                return
            finally:
                mgr.unsubscribe(sub)

        def do_GET(self) -> None:
            if urlparse(self.path).path == "/api/events":
                self._stream_sse()
                return
            status, ctype, body = dispatch_workbench_request("GET", self.path, manager=mgr)
            self._write_response(status, ctype, body)

        def do_POST(self) -> None:
            try:
                req_body = self._read_json()
            except Exception as exc:
                st, ct, bd = _json_response(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid JSON: {exc}"})
                self._write_response(st, ct, bd)
                return
            status, ctype, body = dispatch_workbench_request("POST", self.path, req_body, manager=mgr)
            self._write_response(status, ctype, body)

    server = ThreadingHTTPServer((host, chosen_port), WorkbenchHandler)
    server.daemon_threads = True
    return server


def launch_workbench_web(
    *,
    port: int = 8766,
    open_browser: bool = True,
    traces_root: Path | None = None,
) -> int:
    """Start the local Live Inspector & SoM Workbench and block until Ctrl+C."""
    server = create_workbench_server(host="127.0.0.1", port=port, traces_root=traces_root)
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}"
    print(f"🌐 HarmonyMobileJev Live Inspector 工作台已启动：{url}")
    print("   左栏：步骤轨迹 + Jev/LLM 提示词与概率 | 右栏：实时手机画面 + 交互式 SoM 标注（按 Ctrl+C 退出）")
    if open_browser:
        threading.Timer(0.35, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n👋 工作台已关闭。")
    finally:
        server.server_close()
    return 0


__all__ = [
    "WORKBENCH_HTML",
    "create_workbench_server",
    "dispatch_workbench_request",
    "launch_workbench_web",
]
