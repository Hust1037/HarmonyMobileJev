"""Unit tests for Jev input pruning (<8K budget), single-pass criteria, and daemon-first drivers."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from unittest.mock import patch

from harmony_mobile_jev.cognition.criteria import build_interactive_criteria
from harmony_mobile_jev.cognition.jev_client import MockJevClient
from harmony_mobile_jev.core.models import Bounds, NormalizedScreen, UIElement, compact_pipe_text
from harmony_mobile_jev.execution.drivers import (
    HdcUitestDriver,
    HmDriver2Adapter,
    create_harmony_driver,
)
from harmony_mobile_jev.execution.drivers.mock_driver import MockHarmonyDriver
from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent


class TestJevPruningAndDrivers(unittest.TestCase):
    def test_compact_pipe_text_and_jev_state_prune_noise(self) -> None:
        raw = "正在充电 94%, 现在 | 正在充电 94% | 现在 | 充电时段 | 今日亮屏时长, 5 小时 | 今日亮屏时长"
        compacted = compact_pipe_text(raw, max_len=24)
        self.assertEqual(compacted.count("正在充电 94%"), 1)
        self.assertNotIn(" | ", compacted)
        self.assertLessEqual(len(compacted), 24)

        elements = [
            UIElement(
                index=0,
                node_type="Text",
                text="设置中心",
                element_id="",
                description="",
                bounds=Bounds(40, 140, 400, 220),
                clickable=False,
                scrollable=False,
                editable=False,
            ),
            *[
                UIElement(
                    index=i,
                    node_type="genericContainer",
                    text=f"列表项_{i} | 列表项_{i}",
                    element_id="",
                    description="",
                    bounds=Bounds(40, 260 + i * 90, 1200, 340 + i * 90),
                    clickable=True,
                    scrollable=False,
                    editable=False,
                )
                for i in range(1, 28)
            ],
        ]
        scr = NormalizedScreen(
            elements=elements,
            fingerprint="fp_settings",
            foreground_bundle="com.huawei.hmos.settings",
        )
        crit = build_interactive_criteria(scr, max_items=11, goal="打开蓝牙设置", compact=True)
        self.assertLessEqual(len(crit), 11)
        for lbl in crit.values():
            self.assertNotIn("genericContainer:", lbl)

        state_str = scr.to_jev_state(
            max_elements=14,
            max_text_len=16,
            priority_indices={int(k) for k in crit},
        )
        self.assertIn("App: com.huawei.hmos.settings", state_str)
        self.assertIn("[0] 设置中心", state_str)
        self.assertNotIn("1260x2720", state_str)
        self.assertLessEqual(len(re.findall(r"\[(\d+)(?:\|in)?\]", state_str)), 14)
        self.assertLessEqual(len(state_str.splitlines()), 18)

    def test_jev_loop_prunes_redundant_jev_fields_and_action_criteria(self) -> None:
        captured: list[dict] = []

        class CaptureJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                captured.append({"state": state, "questions": questions})
                return super().system_one(state, questions, **kwargs)

        class MultiStepSettingsDriver(MockHarmonyDriver):
            def list_installed_apps(self):
                return ["com.ohos.sceneboard", "com.huawei.hmos.settings"]

        agent = HarmonyMobileJevAgent(
            driver=MultiStepSettingsDriver(scenario="compliant"),
            jev_client=CaptureJev(),
            max_steps=4,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开设置并进入 WLAN 页面")
        self.assertTrue(res.success)
        self.assertGreaterEqual(len(captured), 2)

        for call in captured:
            st = call["state"]
            qs = call["questions"]
            self.assertNotIn("action_counts", st)
            self.assertNotIn("visited", st)
            self.assertNotIn("overall_goal", st)
            self.assertNotIn("step", st)
            if "recent_actions" in st:
                self.assertLessEqual(len(st["recent_actions"]), 2)
                for ra in st["recent_actions"]:
                    self.assertNotIn("note", ra)
                    self.assertNotIn("bundle", ra)
            # action_criteria must stay concise without embedding the user goal repeatedly
            for desc in qs["action"]["criteria"].values():
                self.assertNotIn("打开设置并进入 WLAN 页面", desc)
                self.assertLessEqual(len(desc), 48)
            # Serialized JSON stays ultra-compact (<1.2KB even before Bocha expansion)
            payload_chars = len(json.dumps(call, ensure_ascii=False))
            self.assertLess(payload_chars, 1200)
            # Keep clickable targets in state["screen"] so action/target choices see full page context.
            if "target" in qs:
                target_keys = set(qs["target"]["criteria"].keys())
                screen_indices = {
                    idx
                    for line in st["screen"].splitlines()[1:]
                    for idx in re.findall(r"\[(\d+)(?:\|in)?\]", line)
                }
                self.assertTrue(target_keys.intersection(screen_indices))

    def test_hmdriver2_app_label_lookup_and_main_ability_fallback(self) -> None:
        class FakeHmDriver:
            def __init__(self) -> None:
                self.shell_calls: list[str] = []
                self.started: list[tuple[str, ...]] = []

            def list_apps(self, include_system_apps: bool = False):
                self.include_system_apps_requested = include_system_apps
                if include_system_apps:
                    return [
                        "com.atomicservice.001",
                        "com.huawei.hmos.settings",
                        "com.placeholder.resapp",
                        "com.niche.hiddenapp",
                        "com.demo.ledger",
                    ]
                return ["com.atomicservice.001", "com.niche.hiddenapp", "com.demo.ledger"]

            def get_app_info(self, bundle_name: str):
                if bundle_name == "com.demo.ledger":
                    return {"label": "随手记账本"}
                if bundle_name == "com.placeholder.resapp":
                    return {"label": "$string:app_name"}
                return {}

            def shell(self, cmd: str):
                self.shell_calls.append(cmd)
                if "com.niche.hiddenapp" in cmd:
                    return '{"label": "极速小众工具", "mainElementName": "MainAbility"}'
                return "{}"

            def current_app(self):
                return ("com.niche.hiddenapp", "MainAbility")

            def dump_hierarchy(self):
                return json.dumps({
                    "attributes": {"type": "RootNode", "bounds": "[0,0][1260,2720]"},
                    "children": [],
                })

            def start_app(self, bundle_name: str, ability_name: str | None = None):
                self.started.append((bundle_name, ability_name or ""))
                if ability_name == "EntryAbility":
                    raise RuntimeError("EntryAbility not found")

        fake = FakeHmDriver()
        adapter = HmDriver2Adapter(driver_instance=fake)

        # 0. System apps must be included in list_installed_apps()
        installed = adapter.list_installed_apps()
        self.assertTrue(fake.include_system_apps_requested)
        self.assertIn("com.huawei.hmos.settings", installed)
        # 1. Native get_app_info lookup
        self.assertEqual(adapter.find_app_bundle("随手记账本"), "com.demo.ledger")
        # 2. Cached bm dump -n label lookup (and skip redundant shell bm dump when get_app_info returned $string:...)
        self.assertEqual(adapter.find_app_bundle("极速小众工具"), "com.niche.hiddenapp")
        self.assertFalse(any("com.placeholder.resapp" in cmd for cmd in fake.shell_calls))
        shell_count_after_first = len(fake.shell_calls)
        self.assertEqual(adapter.find_app_bundle("极速小众工具"), "com.niche.hiddenapp")
        self.assertEqual(len(fake.shell_calls), shell_count_after_first)
        # 3. MainAbility fallback on start_app
        adapter.start_app("com.niche.hiddenapp")
        self.assertEqual(
            fake.started,
            [("com.niche.hiddenapp", "EntryAbility"), ("com.niche.hiddenapp", "MainAbility")],
        )
        # 4. Fast RPC observe_snapshot handles JSON string hierarchy
        fg_b, fg_a, tree = adapter.observe_snapshot()
        self.assertEqual((fg_b, fg_a), ("com.niche.hiddenapp", "MainAbility"))
        self.assertEqual(tree["attributes"]["type"], "RootNode")

    def test_auto_driver_policy_prefers_hmdriver2_and_falls_back_to_hdc(self) -> None:
        class FakeAdapter:
            def __init__(self, serial=None) -> None:
                self.serial = serial

        with patch("harmony_mobile_jev.execution.drivers.HmDriver2Adapter", FakeAdapter):
            drv, label = create_harmony_driver("auto", serial="SN99")
            self.assertIsInstance(drv, FakeAdapter)
            self.assertIn("hmdriver2 daemon", label)
            self.assertIn("SN99", label)

        with patch(
            "harmony_mobile_jev.execution.drivers.HmDriver2Adapter",
            side_effect=RuntimeError("hmdriver2 is not installed"),
        ):
            drv_fb, label_fb = create_harmony_driver("auto", serial="SN99")
            self.assertIsInstance(drv_fb, HdcUitestDriver)
            self.assertIn("auto fallback", label_fb)

    def test_hdc_observe_snapshot_merges_aa_and_dumplayout_into_one_shell_call(self) -> None:
        shell_cmds: list[str] = []

        class SpyHdcDriver(HdcUitestDriver):
            def _shell(self, shell_cmd: str, check: bool = True) -> str:
                shell_cmds.append(shell_cmd)
                return (
                    "Mission ID #12\n"
                    "  bundle name [com.huawei.hmos.settings]\n"
                    "  main name [MainAbility]\n"
                    "  state #FOREGROUND\n"
                    "__HMJEV_SPLIT__\n"
                    "DumpLayout saved successfully\n"
                )

            def _recv_remote_layout(self):
                return {"attributes": {"type": "RootNode", "bounds": "[0,0][1260,2720]"}, "children": []}

        drv = SpyHdcDriver()
        fg_b, fg_a, layout = drv.observe_snapshot()
        self.assertEqual(len(shell_cmds), 1)
        self.assertIn("aa dump -l", shell_cmds[0])
        self.assertIn("uitest dumpLayout", shell_cmds[0])
        self.assertEqual((fg_b, fg_a), ("com.huawei.hmos.settings", "MainAbility"))
        self.assertEqual(layout["attributes"]["type"], "RootNode")

    def test_cli_and_setup_default_driver_is_auto(self) -> None:
        import os
        import tempfile

        from harmony_mobile_jev.cli.setup_service import get_setup_snapshot

        old_env = os.environ.copy()
        try:
            os.environ.pop("HARMONY_DRIVER", None)
            with tempfile.TemporaryDirectory() as tmpdir:
                snap = get_setup_snapshot(Path(tmpdir) / "missing_cfg.json")
                self.assertEqual(snap["settings"]["driver"], "auto")
        finally:
            os.environ.clear()
            os.environ.update(old_env)

    def test_hmdriver2_does_not_call_unsafe_capture_layout_rpc(self) -> None:
        class _ClientGuard:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def invoke_captures(self, api: str, args=None):
                self.calls.append(api)
                raise AssertionError("invoke_captures('captureLayout') corrupts HmClient socket")

        class _DriverWithRpc:
            def __init__(self, client) -> None:
                self._client = client
                self.shell_calls: list[str] = []

            def shell(self, cmd: str) -> str:
                self.shell_calls.append(cmd)
                return (
                    "Mission ID #1\n  bundle name [com.demo.rpc]\n  main name [MainAbility]\n  state #FOREGROUND\n"
                    "__HMJEV_SPLIT__\nDumpLayout saved\n"
                )

            def dump_hierarchy(self):
                return {"attributes": {"type": "RootNode", "id": "fallback"}, "children": []}

        class _StubHdc:
            REMOTE_LAYOUT_PATH = "/data/local/tmp/hmjev_layout.json"

            def _recv_remote_layout(self):
                return {"attributes": {"type": "RootNode", "id": "hdc_safe"}, "children": []}

        guard_client = _ClientGuard()
        drv = _DriverWithRpc(guard_client)
        adapter = HmDriver2Adapter(driver_instance=drv, hdc_helper=_StubHdc())
        fg_b, fg_a, layout = adapter.observe_snapshot()
        self.assertEqual((fg_b, fg_a), ("com.demo.rpc", "MainAbility"))
        self.assertEqual(layout["attributes"]["id"], "hdc_safe")
        self.assertEqual(guard_client.calls, [])
        self.assertEqual(len(drv.shell_calls), 1)

    def test_jev_state_card_dividers_bottom_nav_precision_and_row_anchors(self) -> None:
        from harmony_mobile_jev.cognition.criteria_ranking import build_jev_candidates

        def _el(idx: int, ntype: str, text: str, box: tuple[int, int, int, int], click: bool) -> UIElement:
            return UIElement(
                index=idx,
                node_type=ntype,
                text=text,
                element_id="",
                description="",
                bounds=Bounds(*box),
                clickable=click,
                scrollable=False,
                editable=False,
            )

        # Two card clusters separated by a large gap, plus a scrolled bottom banner (NOT a bottom nav).
        card_screen = NormalizedScreen(
            foreground_bundle="com.demo.transit",
            screen_width=1260,
            screen_height=2844,
            fingerprint="fp_cards",
            elements=[
                _el(0, "Stack", "首站05:15发车", (60, 740, 1200, 840), True),
                _el(1, "Text", "1小时10分", (60, 870, 340, 950), False),
                _el(2, "Stack", "", (1080, 870, 1180, 950), True),
                _el(3, "Text", "步行2.5公里", (60, 970, 340, 1040), False),
                _el(4, "Text", "9站", (380, 970, 480, 1040), False),
                _el(5, "Stack", "打车37分钟", (60, 1320, 1200, 1520), True),
                _el(6, "Stack", "首站05:30发车", (60, 1800, 1200, 1900), True),
                _el(7, "Text", "1小时7分", (60, 1930, 340, 2010), False),
                _el(8, "Stack", "", (1080, 1930, 1180, 2010), True),
                _el(9, "Text", "步行457米", (60, 2030, 340, 2100), False),
                _el(10, "Stack", "不在运营时间内", (60, 2500, 1200, 2610), True),
            ],
        )
        cands = build_jev_candidates(card_screen, goal="查看最快公交方案")
        jev_state = card_screen.to_jev_state(
            max_elements=80,
            max_text_len=24,
            priority_indices={int(k) for k in cands},
        )
        self.assertNotIn("Nav:", jev_state)
        self.assertNotIn("[BottomNav]", jev_state)
        self.assertIn("  ---", jev_state)
        self.assertIn("row:1小时10分", cands["2"])
        self.assertIn("row:1小时7分", cands["8"])
        self.assertNotEqual(cands["2"], cands["8"])
        self.assertNotIn(",nav", card_screen.to_prompt_state(max_elements=30))

        # Uniform list spacing must not emit `---` between every row.
        uniform_screen = NormalizedScreen(
            foreground_bundle="com.demo.settings",
            screen_width=1260,
            screen_height=2720,
            fingerprint="fp_uniform",
            elements=[
                _el(i, "ListItem", f"选项{i}", (60, 300 + i * 180, 1200, 400 + i * 180), True)
                for i in range(6)
            ],
        )
        self.assertNotIn("---", uniform_screen.to_jev_state(max_elements=80))

        # Two unnamed clickable icons in the same row must get distinct 1/2 and 2/2 tags.
        bar_screen = NormalizedScreen(
            foreground_bundle="com.demo.home",
            screen_width=1260,
            screen_height=2844,
            fingerprint="fp_bar",
            elements=[
                _el(0, "Row", "查找地点", (34, 145, 1226, 305), True),
                _el(1, "Image", "", (998, 185, 1079, 266), True),
                _el(2, "Image", "", (1112, 185, 1193, 266), True),
            ],
        )
        bar_cands = build_jev_candidates(bar_screen, goal="点击搜索")
        self.assertIn("1/2", bar_cands["1"])
        self.assertIn("2/2", bar_cands["2"])
        self.assertNotEqual(bar_cands["1"], bar_cands["2"])


if __name__ == "__main__":
    unittest.main()
