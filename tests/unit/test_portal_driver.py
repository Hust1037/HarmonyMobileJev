"""Unit tests for PortalDriver, normalize_portal_state, and --driver portal wiring."""

from __future__ import annotations

import http.client
import json
import socket
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from harmony_mobile_jev.execution.drivers import PortalDriver, create_harmony_driver
from harmony_mobile_jev.perception.ui_normalizer import normalize_harmony_layout


def _serve_fake_portal_on_sock(srv_sock: socket.socket, recorded_actions: list[dict]) -> None:
    """Minimal HTTP/1.1 keep-alive fake `hm_portal` server over a connected Unix socketpair."""
    buf = b""
    try:
        while True:
            while b"\r\n\r\n" not in buf:
                chunk = srv_sock.recv(8192)
                if not chunk:
                    return
                buf += chunk
            hdr_raw, buf = buf.split(b"\r\n\r\n", 1)
            lines = hdr_raw.decode("utf-8", errors="replace").split("\r\n")
            method, target, _ = lines[0].split(" ", 2)
            content_len = 0
            for hl in lines[1:]:
                if ":" in hl:
                    k, v = hl.split(":", 1)
                    if k.strip().lower() == "content-length":
                        content_len = int(v.strip())
            while len(buf) < content_len:
                chunk = srv_sock.recv(8192)
                if not chunk:
                    return
                buf += chunk
            body_bytes, buf = buf[:content_len], buf[content_len:]

            ctype = "application/json; charset=utf-8"
            status = 200
            status_txt = "OK"
            if method == "GET" and target == "/health":
                resp_bytes = json.dumps(
                    {"ok": True, "backend": "uitest_loopback", "screen": [1260, 2844]}
                ).encode("utf-8")
            elif method == "GET" and target.startswith("/apps"):
                resp_bytes = json.dumps(
                    {
                        "ok": True,
                        "apps": [
                            {"bundle": "com.wudaokou.hippo_hmos", "label": "盒马", "main_ability": "EntryAbility"},
                            {"bundle": "com.sankuai.hmeituan", "label": "美团", "main_ability": "MainAbility"},
                        ],
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
            elif method == "GET" and target.startswith("/state"):
                resp_bytes = json.dumps(
                    {
                        "portal": True,
                        "fg_bundle": "com.wudaokou.hippo_hmos",
                        "fg_ability": "EntryAbility",
                        "screen": [1260, 2844],
                        "ime_visible": True,
                        "overlay_visible": True,
                        "visual_blind_spot": False,
                        "raw_nodes": 48,
                        "windows": [
                            {"id": "2309", "bundle": "com.wudaokou.hippo_hmos", "kind": "app", "bounds": [0, 0, 1260, 2844]},
                            {"id": "3102", "bundle": "com.huawei.hmos.inputmethod", "kind": "ime", "bounds": [0, 1800, 1260, 2844]},
                        ],
                        "elements": [
                            {
                                "type": "TextInput",
                                "text": "",
                                "desc": "搜索盒马商品",
                                "id": "search_box",
                                "bounds": [100, 200, 960, 290],
                                "clickable": True,
                                "editable": True,
                                "scrollable": False,
                                "checked": False,
                                "enabled": True,
                                "bundle": "com.wudaokou.hippo_hmos",
                                "window_id": "2309",
                            },
                            {
                                "type": "Button",
                                "text": "盒马日日鲜",
                                "desc": "",
                                "id": "buy_btn",
                                "bounds": [100, 500, 500, 620],
                                "clickable": True,
                                "editable": False,
                                "scrollable": False,
                                "checked": False,
                                "enabled": True,
                                "bundle": "com.wudaokou.hippo_hmos",
                                "window_id": "2309",
                            },
                        ],
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
            elif method == "GET" and target.startswith("/screenshot"):
                ctype = "image/png"
                resp_bytes = b"\x89PNG\r\n\x1a\nFAKE"
            elif method == "POST" and target == "/action":
                act = json.loads(body_bytes.decode("utf-8"))
                recorded_actions.append(act)
                resp_bytes = json.dumps({"ok": True, "op": act.get("op"), "latency_ms": 12.0}).encode("utf-8")
            else:
                status = 404
                status_txt = "Not Found"
                resp_bytes = json.dumps({"ok": False, "error": "not found"}).encode("utf-8")

            hdr = (
                f"HTTP/1.1 {status} {status_txt}\r\n"
                f"Content-Type: {ctype}\r\n"
                f"Content-Length: {len(resp_bytes)}\r\n"
                f"Connection: keep-alive\r\n\r\n"
            ).encode("ascii")
            srv_sock.sendall(hdr + resp_bytes)
    finally:
        srv_sock.close()


class TestPortalDriverAndNormalizer(unittest.TestCase):
    def test_portal_driver_roundtrip_keepalive_and_normalization(self) -> None:
        recorded_actions: list[dict] = []
        cli_sock, srv_sock = socket.socketpair()
        th = threading.Thread(target=_serve_fake_portal_on_sock, args=(srv_sock, recorded_actions), daemon=True)
        th.start()

        drv = PortalDriver(
            host="127.0.0.1",
            local_port=8015,
            auto_forward=False,
            auto_launch_daemon=False,
        )
        conn = http.client.HTTPConnection("127.0.0.1", 8015, timeout=5.0)
        conn.sock = cli_sock
        drv._conn = conn
        try:
            h = drv.health()
            self.assertTrue(h["ok"])
            self.assertEqual(drv.find_app_bundle("盒马"), "com.wudaokou.hippo_hmos")
            fg_b, fg_a, raw = drv.observe_snapshot()
            self.assertEqual(fg_b, "com.wudaokou.hippo_hmos")
            self.assertEqual(fg_a, "EntryAbility")

            scr = normalize_harmony_layout(raw, foreground_bundle=fg_b, foreground_ability=fg_a)
            self.assertEqual(scr.window_count, 2)
            self.assertTrue(scr.ime_window_visible)
            self.assertEqual(scr.total_raw_nodes, 48)
            self.assertEqual(len(scr.elements), 2)
            self.assertTrue(scr.elements[0].editable)
            self.assertEqual(scr.elements[1].text, "盒马日日鲜")

            drv.tap(300, 560)
            drv.input_text(400, 245, "鲜牛奶", clear=True, submit=True)
            drv.start_app("com.wudaokou.hippo_hmos")
            drv.press_back()
            with tempfile.TemporaryDirectory() as td:
                shot = drv.screenshot(Path(td) / "shot.png")
                self.assertIsNotNone(shot)
                assert shot is not None
                self.assertTrue(shot.read_bytes().startswith(b"\x89PNG"))

            ops = [a["op"] for a in recorded_actions]
            self.assertEqual(ops, ["tap", "input_text", "launch_app", "back"])
            self.assertEqual(recorded_actions[2]["ability"], "EntryAbility")
        finally:
            drv.close()
            th.join(timeout=2.0)

    def test_create_harmony_driver_supports_portal_mode(self) -> None:
        with patch.object(PortalDriver, "_ensure_ready", return_value=None):
            drv, desc = create_harmony_driver("portal", serial="SN123")
            try:
                self.assertIsInstance(drv, PortalDriver)
                self.assertIn("hm_portal", desc)
            finally:
                drv.close()


if __name__ == "__main__":
    unittest.main()
