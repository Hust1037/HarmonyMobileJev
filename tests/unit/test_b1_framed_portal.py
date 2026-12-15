"""Unit tests for B1 framed 8012 socket layout streaming and hostWindowId multi-window awareness."""

from __future__ import annotations

import json
import socket
import threading
import unittest
from types import SimpleNamespace

from harmony_mobile_jev.execution.drivers.hmdriver2_driver import HmDriver2Adapter
from harmony_mobile_jev.perception.ui_normalizer import normalize_harmony_layout


class TestB1FramedPortalAndWindows(unittest.TestCase):
    def test_framed_8012_socket_handles_large_fragmented_layout_without_corrupting_next_rpc(self) -> None:
        client_sock, server_sock = socket.socketpair()
        try:
            large_children = [
                {
                    "attributes": {
                        "type": "Row",
                        "text": f"酒店条目_{i}_南京市政府附近全季酒店",
                        "clickable": "true",
                        "bounds": f"[40,{200 + i * 40}][1200,{236 + i * 40}]",
                        "hostWindowId": "2309",
                    },
                    "children": [],
                }
                for i in range(80)
            ]
            layout_payload = {
                "attributes": {"type": "RootNode", "bounds": "[0,0][1260,2720]"},
                "children": large_children,
            }
            wire_layout = json.dumps({"result": layout_payload}, ensure_ascii=False).encode("utf-8") + b"\n"
            wire_click = json.dumps({"result": None}).encode("utf-8") + b"\n"
            self.assertGreater(len(wire_layout), 10000)

            def _server_loop() -> None:
                buf = b""
                for _ in range(2):
                    while b"\n" not in buf:
                        part = server_sock.recv(4096)
                        if not part:
                            return
                        buf += part
                    line, buf = buf.split(b"\n", 1)
                    req = json.loads(line.decode("utf-8"))
                    if req.get("method") == "Captures":
                        # Deliberately fragment >10KB layout into 1024-byte chunks + append click frame boundary test
                        for off in range(0, len(wire_layout), 1024):
                            server_sock.sendall(wire_layout[off : off + 1024])
                    else:
                        server_sock.sendall(wire_click)

            srv_t = threading.Thread(target=_server_loop, daemon=True)
            srv_t.start()

            class _FakeHmClient:
                def __init__(self, s: socket.socket) -> None:
                    self.sock = s

                def _recv_msg(self, buff_size: int = 4096, decode: bool = False, print: bool = True):
                    # Deliberately buggy legacy recv(4096) that MUST be replaced by HmDriver2Adapter!
                    raw = self.sock.recv(4096)
                    return raw.decode("utf-8") if decode else bytearray(raw)

                def invoke_captures(self, api: str, args=None):
                    msg = json.dumps({"method": "Captures", "params": {"api": api, "args": args or []}}).encode("utf-8") + b"\n"
                    self.sock.sendall(msg)
                    raw = self._recv_msg(decode=True)
                    return SimpleNamespace(**json.loads(raw))

                def invoke_click(self):
                    msg = json.dumps({"method": "callHypiumApi", "params": {"api": "Driver.click"}}).encode("utf-8") + b"\n"
                    self.sock.sendall(msg)
                    raw = self._recv_msg(decode=True)
                    return json.loads(raw)

            class _FakeDriver:
                def __init__(self, client) -> None:
                    self._client = client
                    self.shell_calls: list[str] = []

                def current_app(self):
                    return ("com.sankuai.hmeituan", "MainAbility")

                def shell(self, cmd: str) -> str:
                    self.shell_calls.append(cmd)
                    return ""

                def click(self, x: int, y: int):
                    return self._client.invoke_click()

                def dump_hierarchy(self):
                    raise AssertionError("Should not fall back to dump_hierarchy when 8012 socket succeeds")

            fake_client = _FakeHmClient(client_sock)
            fake_drv = _FakeDriver(fake_client)
            adapter = HmDriver2Adapter(driver_instance=fake_drv)

            fg_b, fg_a, tree = adapter.observe_snapshot()
            self.assertEqual((fg_b, fg_a), ("com.sankuai.hmeituan", "MainAbility"))
            self.assertEqual(len(tree["children"]), 80)
            self.assertEqual(fake_drv.shell_calls, [])

            # Subsequent RPC on same socket must NOT see truncated leftover bytes
            click_res = fake_drv.click(630, 843)
            self.assertEqual(click_res, {"result": None})
            srv_t.join(timeout=2.0)
        finally:
            client_sock.close()
            server_sock.close()

    def test_host_window_id_detects_ime_and_overlay_without_hijacking_foreground_bundle(self) -> None:
        raw_tree = {
            "attributes": {"type": "RootNode", "bounds": "[0,0][1260,2720]"},
            "children": [
                {
                    "attributes": {
                        "type": "TextInput",
                        "text": "全季酒店",
                        "editable": "true",
                        "clickable": "true",
                        "bundleName": "com.sankuai.hmeituan",
                        "hostWindowId": "2309",
                        "bounds": "[80,150][1000,240]",
                    },
                    "children": [],
                },
                {
                    "attributes": {
                        "type": "Row",
                        "text": "全季酒店(南京新街口店)",
                        "clickable": "true",
                        "bundleName": "com.sankuai.hmeituan",
                        "hostWindowId": "2309",
                        "bounds": "[40,420][1220,560]",
                    },
                    "children": [],
                },
                {
                    "attributes": {
                        "type": "Button",
                        "text": "确认",
                        "clickable": "true",
                        "bundleName": "com.huawei.hmos.inputmethod",
                        "hostWindowId": "3105",
                        "bounds": "[950,2100][1220,2240]",
                    },
                    "children": [],
                },
                {
                    "attributes": {
                        "type": "Button",
                        "text": "粘贴",
                        "clickable": "true",
                        "bundleName": "com.huawei.hmos.inputmethod",
                        "hostWindowId": "3105",
                        "bounds": "[80,1900][280,1980]",
                    },
                    "children": [],
                },
            ],
        }
        scr = normalize_harmony_layout(raw_tree, foreground_bundle="com.huawei.hmos.inputmethod")
        self.assertEqual(scr.foreground_bundle, "com.sankuai.hmeituan")
        self.assertEqual(scr.window_count, 2)
        self.assertTrue(scr.ime_window_visible)
        self.assertIn("[IME]", scr.to_jev_state(max_elements=6))
        self.assertEqual(scr.elements[0].window_id, "2309")
        self.assertEqual(scr.elements[-1].window_id, "3105")

    def test_captures_probe_failure_caches_unsupported_state(self) -> None:
        calls = []

        class _NoCapClient:
            sock = None

            def _recv_msg(self, *args, **kwargs):
                return ""

            def invoke_captures(self, api: str, args=None):
                calls.append(api)
                raise RuntimeError("socket timeout or unsupported")

        class _FakeDriver:
            def __init__(self) -> None:
                self._client = _NoCapClient()

        adapter = HmDriver2Adapter(driver_instance=_FakeDriver())
        self.assertIsNone(adapter._dump_layout_via_socket())
        self.assertIs(adapter._capture_layout_supported, False)
        self.assertEqual(calls, ["dumpLayout"])
        # Second call skips RPC completely instead of probing on every step
        self.assertIsNone(adapter._dump_layout_via_socket())
        self.assertEqual(calls, ["dumpLayout"])


if __name__ == "__main__":
    unittest.main()
