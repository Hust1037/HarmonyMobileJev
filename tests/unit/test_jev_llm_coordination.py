"""Driver, Jev keep-alive HTTP client, UI normalizer, ActionExecutor, Guard, and Session unit tests."""

from __future__ import annotations

import http.client
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harmony_mobile_jev.cognition.criteria import build_app_criteria, rank_installed_apps_for_llm
from harmony_mobile_jev.cognition.jev_client import MockJevClient, TypeSafeJevClient, make_choice
from harmony_mobile_jev.cognition.llm_client import MockLLMClient
from harmony_mobile_jev.cognition.router import EscalationRouter
from harmony_mobile_jev.core.intent import (
    extract_input_text_from_goal,
    extract_target_app_names,
    probe_missing_system_bundles,
    resolve_target_app_bundle,
)
from harmony_mobile_jev.core.models import ActionType, AgentAction, Bounds, NormalizedScreen, UIElement
from harmony_mobile_jev.execution.drivers.hdc_driver import (
    HdcError,
    HdcUitestDriver,
    parse_foreground_from_aa_dump,
)
from harmony_mobile_jev.execution.drivers.hmdriver2_driver import HmDriver2Adapter, _ensure_hdc_in_path
from harmony_mobile_jev.execution.drivers.mock_driver import MockHarmonyDriver
from harmony_mobile_jev.execution.executor import ActionExecutor
from harmony_mobile_jev.execution.guard import NavigationGuard
from harmony_mobile_jev.perception.ui_normalizer import normalize_harmony_layout
from harmony_mobile_jev.runtime import HarmonyChatSession, HarmonyMobileJevAgent


class TestDriversExecutorAndSessionUnits(unittest.TestCase):
    def test_task_boundary_session_scoping_isolates_unrelated_apps(self) -> None:
        agent = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(scenario="compliant"),
            jev_client=MockJevClient(),
            brain="jev",
            max_steps=4,
            step_delay_sec=0.0,
        )
        sess = HarmonyChatSession(agent=agent, enable_persistence=False)
        sess.session_memory.update(["版本=HarmonyOS 7.0.0", "电量=98%"])
        sess.recent_turns.append({"turn": 1, "goal": "打开设置查看电量和系统版本", "success": True, "outcome": "done", "steps": 3})

        self.assertFalse(sess.should_inherit_context("打开淘宝搜索耳机"))
        self.assertTrue(sess.should_inherit_context("打开设置查看 WLAN"))
        self.assertTrue(sess.should_inherit_context("把刚才查到的结果写进备忘录"))
        self.assertTrue(sess.should_inherit_context("向下滑看看下面还有什么"))

    def test_executor_clears_residual_text_and_hdc_path_export(self) -> None:
        recorded_clears: list[tuple[str, bool]] = []

        class ClearSpyDriver(MockHarmonyDriver):
            def input_text(self, x: int, y: int, text: str, *, clear: bool = False, submit: bool = False) -> None:
                recorded_clears.append((text, clear))
                super().input_text(x, y, text, clear=clear, submit=submit)

        scr = NormalizedScreen(
            elements=[
                UIElement(
                    index=0, node_type="TextInput", text="旧关键词", element_id="q", description="",
                    bounds=Bounds(40, 120, 900, 200), clickable=True, scrollable=False, editable=True,
                ),
                UIElement(
                    index=1, node_type="TextInput", text="", element_id="q2", description="",
                    bounds=Bounds(40, 240, 900, 320), clickable=True, scrollable=False, editable=True,
                ),
            ],
            fingerprint="fp_input",
        )
        ex = ActionExecutor(ClearSpyDriver())
        ok1, _, _ = ex.execute(AgentAction(action=ActionType.TYPE_TEXT, target_index=0, text="新词"), scr)
        ok2, _, _ = ex.execute(AgentAction(action=ActionType.TYPE_TEXT, target_index=1, text="空框输入"), scr)
        self.assertTrue(ok1 and ok2)
        self.assertEqual(recorded_clears, [("新词", True), ("空框输入", False)])

        orig_path = os.environ.get("PATH", "")
        fake_hdc = os.path.join(os.getcwd(), "fake_sdk", "toolchains", "hdc")
        try:
            with patch(
                "harmony_mobile_jev.execution.drivers.hmdriver2_driver.resolve_hdc_bin",
                return_value=fake_hdc,
            ):
                os.environ["PATH"] = "/usr/bin:/bin"
                _ensure_hdc_in_path()
                expected_dir = os.path.dirname(fake_hdc)
                self.assertTrue(os.environ["PATH"].startswith(expected_dir + os.pathsep))
        finally:
            os.environ["PATH"] = orig_path

    def test_jev_client_keepalive_reuse_and_stale_reconnect(self) -> None:
        created_conns: list[object] = []
        sent_headers: list[dict[str, str]] = []
        call_seq = 0

        class FakeResponse:
            def __init__(self, status: int, body: bytes, headers: dict[str, str]) -> None:
                self.status = status
                self._body = body
                self._headers = {k.lower(): v for k, v in headers.items()}
                self.will_close = self._headers.get("connection", "").lower() == "close"

            def read(self) -> bytes:
                return self._body

            def getheader(self, name: str, default=None):
                return self._headers.get(name.lower(), default)

        class FakeHTTPSConnection:
            def __init__(self, netloc: str, timeout: float = 45.0, context=None) -> None:
                self.netloc = netloc
                self.timeout = timeout
                self.sock = None
                self.closed = False
                created_conns.append(self)

            def request(self, method: str, url: str, body: bytes = b"", headers: dict[str, str] | None = None) -> None:
                nonlocal call_seq
                call_seq += 1
                sent_headers.append(dict(headers or {}))
                if call_seq == 2 and self.sock is not None:
                    raise http.client.RemoteDisconnected("Remote end closed connection without response")
                self.sock = object()

            def getresponse(self) -> FakeResponse:
                payload = json.dumps({
                    "model": "bocha-jev-v1",
                    "answers": {
                        "action": {"type": "choice", "choice": "TAP", "probabilities": {"TAP": 0.9}, "confidence": 0.9}
                    },
                    "usage": {"input_tokens": 50, "output_tokens": 0},
                }).encode("utf-8")
                conn_mode = "close" if call_seq >= 4 else "keep-alive"
                return FakeResponse(
                    200,
                    payload,
                    {"Content-Type": "application/json", "Connection": conn_mode, "X-Inference-Latency-Ms": "123.4"},
                )

            def close(self) -> None:
                self.closed = True
                self.sock = None

        with patch("harmony_mobile_jev.cognition.jev_client.http.client.HTTPSConnection", FakeHTTPSConnection):
            client = TypeSafeJevClient(
                api_key="sk-test",
                base_url="https://jev.bocha.cn/v1/systemone",
                model="bocha-jev-v1",
            )
            client._uses_proxy = lambda: False  # type: ignore[method-assign]
            qs = {"action": make_choice("Goal: test", {"TAP": "Tap"})}
            r1 = client.system_one({"goal": "test", "screen": "App: demo"}, qs)
            r2 = client.system_one({"goal": "test", "screen": "App: demo"}, qs)
            r3 = client.system_one({"goal": "test", "screen": "App: demo"}, qs)
            self.assertIsNone(client._conn)
            self.assertEqual(len(created_conns), 2)
            self.assertEqual([r1.choices["action"].choice, r2.choices["action"].choice, r3.choices["action"].choice], ["TAP", "TAP", "TAP"])
            self.assertAlmostEqual(r3.server_latency_ms or 0.0, 123.4)
            self.assertTrue(all(h.get("Connection") == "keep-alive" for h in sent_headers))
            client.close()

    def test_audit_review_fixes_drivers_normalizer_executor_guard_and_session(self) -> None:
        self.assertEqual(extract_target_app_names("在搜索框中输入 蓝牙耳机"), [])
        self.assertEqual(
            extract_input_text_from_goal("type wireless earbuds and open settings"),
            "wireless earbuds",
        )
        self.assertEqual(parse_foreground_from_aa_dump("unexpected empty output"), ("", ""))

        with tempfile.TemporaryDirectory() as tmpdir:
            stale_png = Path(tmpdir) / "shot.png"
            stale_png.write_bytes(b"OLD_STALE_PNG")

            class FailCapHdc(HdcUitestDriver):
                def __init__(self) -> None:
                    super().__init__()
                    self.shell_cmds: list[str] = []

                def _shell(self, shell_cmd: str, check: bool = True) -> str:
                    self.shell_cmds.append(shell_cmd)
                    return "Error: screenCap failed"

            cap_drv = FailCapHdc()
            self.assertIsNone(cap_drv.screenshot(stale_png))
            self.assertFalse(stale_png.exists())
            self.assertTrue(any("rm -f" in c and "screenCap" in c for c in cap_drv.shell_cmds))

            class BadJsonHdc(HdcUitestDriver):
                def _run(self, args, check: bool = True) -> str:
                    Path(args[-1]).write_text('{"truncated": ', encoding="utf-8")
                    return ""

            with self.assertRaises(HdcError):
                BadJsonHdc()._recv_remote_layout()

        class EmptyHm:
            def dump_hierarchy(self):
                return {}

        with self.assertRaises(RuntimeError):
            HmDriver2Adapter(driver_instance=EmptyHm()).dump_layout()

        class BadJsonHm:
            def dump_hierarchy(self):
                return "{bad"

        with self.assertRaises(RuntimeError):
            HmDriver2Adapter(driver_instance=BadJsonHm()).dump_layout()

        tree_a = {
            "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
            "children": [
                {"attributes": {"type": "Row", "bundleName": "com.ohos.systemui", "bounds": "[0,0][1260,80]"}, "children": []},
                {"attributes": {"type": "android.widget.EditText", "bundleName": "com.demo.shell", "text": "耳机", "bounds": "[40,200][1100,300]"}, "children": []},
                {"attributes": {"type": "Button", "text": "商品A", "clickable": True, "bounds": "[40,400][1100,520]"}, "children": []},
            ],
        }
        tree_b = {
            "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
            "children": [
                {"attributes": {"type": "Row", "bundleName": "com.ohos.systemui", "bounds": "[0,0][1260,80]"}, "children": []},
                {"attributes": {"type": "android.widget.EditText", "bundleName": "com.demo.shell", "text": "耳机", "bounds": "[40,200][1100,300]"}, "children": []},
                {"attributes": {"type": "Button", "text": "商品A", "clickable": True, "bounds": "[40,700][1100,820]"}, "children": []},
            ],
        }
        scr_a = normalize_harmony_layout(tree_a)
        scr_b = normalize_harmony_layout(tree_b)
        self.assertEqual(scr_a.foreground_bundle, "com.demo.shell")
        self.assertTrue(scr_a.elements[0].editable)
        self.assertNotEqual(scr_a.fingerprint, scr_b.fingerprint)

        class BareDriver:
            def tap(self, x: int, y: int) -> None:
                return

        bare_ex = ActionExecutor(BareDriver())  # type: ignore[arg-type]
        scr_exec = NormalizedScreen(
            elements=[
                UIElement(
                    index=0, node_type="Button", text="禁用", element_id="", description="",
                    bounds=Bounds(40, 200, 240, 280), clickable=True, scrollable=False, editable=False, enabled=False,
                )
            ],
            fingerprint="fp_exec",
            screen_width=1260,
            screen_height=2720,
        )
        ok_dis, _, err_dis = bare_ex.execute(AgentAction(action=ActionType.TAP, target_index=0), scr_exec)
        self.assertFalse(ok_dis)
        self.assertIn("Disabled", err_dis or "")
        ok_oob, _, err_oob = bare_ex.execute(AgentAction(action=ActionType.TAP, tap_xy=(2000, 100)), scr_exec)
        self.assertFalse(ok_oob)
        self.assertIn("Out-of-bounds", err_oob or "")
        ok_ent, _, err_ent = bare_ex.execute(AgentAction(action=ActionType.PRESS_ENTER), scr_exec)
        self.assertFalse(ok_ent)
        self.assertIn("press_enter", err_ent or "")
        ok_lp, _, err_lp = bare_ex.execute(AgentAction(action=ActionType.LONG_PRESS, tap_xy=(100, 200)), scr_exec)
        self.assertFalse(ok_lp)
        self.assertIn("long_press", err_lp or "")

        guard = NavigationGuard()
        s_root = NormalizedScreen(elements=[], fingerprint="root", foreground_bundle="com.demo.app")
        s_modal = NormalizedScreen(elements=[], fingerprint="modal", foreground_bundle="com.demo.app")
        guard.observe(s_root)
        guard.record_action(AgentAction(action=ActionType.TAP, target_index=0))
        guard.observe(s_modal)
        self.assertEqual(guard.in_app_depth["com.demo.app"], 1)
        guard.record_action(AgentAction(action=ActionType.TAP, target_index=1))
        guard.observe(s_root)
        self.assertEqual(guard.in_app_depth["com.demo.app"], 0)
        self.assertTrue(guard.is_at_app_root(s_root))

        sess = HarmonyChatSession(
            agent=HarmonyMobileJevAgent(
                driver=MockHarmonyDriver(scenario="compliant"),
                jev_client=MockJevClient(),
                brain="jev",
                max_steps=2,
                step_delay_sec=0.0,
            ),
            enable_persistence=False,
        )
        sess.recent_turns.append({"turn": 1, "goal": "打开设置查看电量", "success": True, "outcome": "98%", "steps": 2})
        sess.rolling_summary = "#1[OK] 打开设置"
        sess.session_memory.update(["电量=98%"])
        self.assertFalse(sess.should_inherit_context("查一下明天天气"))
        sess.run_turn("打开拼多多并搜索自行车")
        self.assertEqual(len(sess.recent_turns), 1)
        self.assertEqual(sess.recent_turns[0]["goal"], "打开拼多多并搜索自行车")
        self.assertEqual(sess.rolling_summary, "")

    def test_shell_assistant_foreground_and_compat_container_resolution(self) -> None:
        aa_multi = (
            "Mission ID #10\n"
            "  bundle name [com.huawei.shell_assistant]\n"
            "  main name [MainAbility]\n"
            "  state #FOREGROUND\n"
            "Mission ID #18\n"
            "  bundle name [com.zhihu.hmos]\n"
            "  main name [EntryAbility]\n"
            "  state #FOREGROUND\n"
        )
        self.assertEqual(parse_foreground_from_aa_dump(aa_multi), ("com.zhihu.hmos", "EntryAbility"))

        class ShellFirstHm:
            def current_app(self):
                return ("com.huawei.shell_assistant", "MainAbility")

            def shell(self, cmd: str):
                return aa_multi

        self.assertEqual(
            HmDriver2Adapter(driver_instance=ShellFirstHm()).get_foreground_app(),
            ("com.zhihu.hmos", "EntryAbility"),
        )

        tree = {
            "attributes": {"type": "RootNode", "bounds": "[0,0][1260,2720]"},
            "children": [
                {"attributes": {"type": "Button", "bundleName": "com.zhihu.hmos", "abilityName": "EntryAbility", "text": "热榜", "clickable": True, "bounds": "[40,200][300,300]"}, "children": []},
                {"attributes": {"type": "Button", "bundleName": "com.zhihu.hmos", "text": "关注", "clickable": True, "bounds": "[320,200][580,300]"}, "children": []},
            ],
        }
        scr_fixed = normalize_harmony_layout(tree, foreground_bundle="com.huawei.shell_assistant")
        self.assertEqual(scr_fixed.foreground_bundle, "com.zhihu.hmos")
        self.assertEqual(scr_fixed.foreground_ability, "EntryAbility")

        router = EscalationRouter()
        compat_scr = NormalizedScreen(
            elements=[
                UIElement(
                    index=0, node_type="android.widget.EditText", text="蓝牙耳机",
                    element_id="com.jd.hm.mall:id/search", description="",
                    bounds=Bounds(40, 140, 1000, 240), clickable=True, scrollable=False, editable=True,
                )
            ],
            fingerprint="fp_compat",
            foreground_bundle="com.huawei.shell_assistant",
        )
        esc_compat = router.evaluate(
            mode="goal", screen=compat_scr, chosen_act=ActionType.TYPE_TEXT,
            conf=0.80, hybrid_conf_threshold=0.35, expected_app_bundles={"com.jd.hm.mall"},
        )
        self.assertFalse(any("app_drift" in r for r in esc_compat.reasons))

        ark_shell_scr = NormalizedScreen(
            elements=[
                UIElement(
                    index=0, node_type="Column", text="小艺搜索",
                    element_id="search", description="",
                    bounds=Bounds(40, 140, 1000, 240), clickable=True, scrollable=False, editable=False,
                )
            ],
            fingerprint="fp_shell",
            foreground_bundle="com.huawei.shell_assistant",
        )
        esc_drift = router.evaluate(
            mode="goal", screen=ark_shell_scr, chosen_act=ActionType.TAP,
            conf=0.80, hybrid_conf_threshold=0.35, expected_app_bundles={"com.zhihu.hmos"},
        )
        self.assertTrue(any("app_drift" in r for r in esc_drift.reasons))

    def test_low_conf_escape_back_after_llm_escalates_instead_of_leaving_page(self) -> None:
        scr = NormalizedScreen(
            elements=[UIElement(0, "Column", "回答卡片", "", "", Bounds(40, 420, 1220, 620), True, False, False)],
            fingerprint="fp_page",
            foreground_bundle="com.demo.qa",
        )
        router = EscalationRouter()
        esc = router.evaluate(
            mode="goal", screen=scr, chosen_act=ActionType.BACK, conf=0.35,
            hybrid_conf_threshold=0.35, action_history=[("TAP", "llm")],
        )
        self.assertTrue(any("unsafe_escape" in r for r in esc.reasons))

    def test_app_criteria_ignores_generic_app_word_and_multi_app_ranking(self) -> None:
        apps = extract_target_app_names('在桌面或应用列表中找到并打开"备忘录"应用')
        self.assertIn("备忘录", apps)
        self.assertNotIn("应用", apps)

        installed = [
            "com.htinns.application",
            "com.taobao.taobao4hmos",
            "com.zhihu.hmos",
            "com.huawei.hmos.settings",
            "com.huawei.hmos.notepad",
        ]
        crit = build_app_criteria(installed, '在桌面或应用列表中找到并打开"备忘录"应用', max_items=4)
        self.assertEqual(next(iter(crit)), "com.huawei.hmos.notepad")

        ranked = rank_installed_apps_for_llm(installed, "在知乎搜索复制后，打开备忘录写入保存", limit=3) or []
        self.assertIn("com.huawei.hmos.notepad", ranked)
        self.assertIn("com.zhihu.hmos", ranked)

        partial = ["com.zhihu.hmos", "com.ohos.UserFile.ExternalFileManager", "com.example.helloworld"]
        self.assertEqual(
            build_app_criteria(partial, "在备忘录中新建笔记，粘贴剪贴板内容并保存", max_items=4, require_match=True),
            {},
        )

    def test_guard_allows_back_on_first_screen_when_it_shows_a_back_affordance(self) -> None:
        def _screen(elements: list[UIElement], fp: str) -> NormalizedScreen:
            return NormalizedScreen(
                elements=elements, fingerprint=fp, foreground_bundle="com.huawei.hmos.settings",
                screen_width=1260, screen_height=2720,
            )

        def _el(index: int, element_id: str, *, clickable: bool = True, top: int = 200) -> UIElement:
            return UIElement(
                index=index, node_type="Image", text="", element_id=element_id, description="",
                bounds=Bounds(40, top, 160, top + 120), clickable=clickable, scrollable=False, editable=False,
            )

        back = AgentAction(action=ActionType.BACK)
        guard = NavigationGuard()
        account_center = _screen([_el(0, "img_hwid_accountcenter_back")], "fp_account_center")
        guard.observe(account_center)
        self.assertFalse(guard.is_at_app_root(account_center))
        self.assertFalse(guard.would_exit_expected_app(back, account_center, expected_app_bundles={"com.huawei.hmos.settings"}))

        guard_root = NavigationGuard()
        settings_home = _screen([_el(0, "settings_search_entry")], "fp_home")
        guard_root.observe(settings_home)
        self.assertTrue(guard_root.is_at_app_root(settings_home))
        self.assertTrue(guard_root.would_exit_expected_app(back, settings_home, expected_app_bundles={"com.huawei.hmos.settings"}))

        guard_low = NavigationGuard()
        guard_low.observe(_screen([_el(0, "btn_back", top=2000)], "fp_low"))
        self.assertTrue(guard_low.is_at_app_root(_screen([_el(0, "btn_back", top=2000)], "fp_low")))

        guard_static = NavigationGuard()
        guard_static.observe(_screen([_el(0, "img_back", clickable=False)], "fp_static"))
        self.assertTrue(guard_static.is_at_app_root(_screen([_el(0, "img_back", clickable=False)], "fp_static")))

        for decoy in ("img_background", "feedback_btn", "callback_submit", "backdrop_layer"):
            g = NavigationGuard()
            scr = _screen([_el(0, decoy)], f"fp_{decoy}")
            g.observe(scr)
            self.assertTrue(g.is_at_app_root(scr), decoy)

        for real in ("img_back", "btn-back", "back", "ic_arrow_left"):
            g = NavigationGuard()
            scr = _screen([_el(0, real)], f"fp_{real}")
            g.observe(scr)
            self.assertFalse(g.is_at_app_root(scr), real)

    def test_probe_settings_ignores_settingsdata_and_init_survives_failed_launch(self) -> None:
        class ProbeDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.probed: list[str] = []

            def _get_bundle_meta(self, bundle_name: str) -> str:
                self.probed.append(bundle_name)
                if bundle_name in {"com.huawei.hmos.settings", "com.ohos.mms"}:
                    return f'"bundleName": "{bundle_name}", "mainAbility": "MainAbility"'
                return "error: failed to get information"

            def list_installed_apps(self) -> list[str]:
                return ["com.ohos.settingsdata"]

            def start_app(self, bundle_name: str, ability_name: str = "EntryAbility") -> None:
                if bundle_name == "com.ohos.settingsdata":
                    raise RuntimeError("Error Code:10104001 The specified ability does not exist")
                super().start_app(bundle_name, ability_name)

        drv = ProbeDriver()
        apps = probe_missing_system_bundles(drv, ["设置", "信息"], ["com.ohos.settingsdata"])
        self.assertIn("com.huawei.hmos.settings", apps)
        self.assertIn("com.ohos.mms", apps)
        self.assertEqual(
            resolve_target_app_bundle(drv, "设置", ["com.ohos.settingsdata", "com.huawei.hmos.settings"]),
            "com.huawei.hmos.settings",
        )
        self.assertIsNone(resolve_target_app_bundle(drv, "设置", ["com.ohos.settingsdata"], allow_device_scan=False))

        agent = HarmonyMobileJevAgent(
            driver=drv,
            jev_client=MockJevClient(),
            llm_client=MockLLMClient(),
            brain="hybrid",
            auto_launch_app=True,
            max_steps=2,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开设置查看隐私", start_bundle="com.ohos.settingsdata")
        self.assertIsNotNone(res)


if __name__ == "__main__":
    unittest.main()
