"""End-to-end integration tests for HarmonyMobileJevAgent (goal & security audit modes)."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent
from harmony_mobile_jev.execution.drivers import MockHarmonyDriver
from harmony_mobile_jev.cognition.jev_client import MockJevClient


class TestHarmonyMobileJevAgent(unittest.TestCase):
    def test_goal_mode_opens_settings_and_reaches_wlan(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            driver = MockHarmonyDriver(scenario="compliant")
            agent = HarmonyMobileJevAgent(
                driver=driver,
                jev_client=MockJevClient(),
                max_steps=8,
                step_delay_sec=0.0,
                trace_dir=Path(tmpdir),
            )
            res = agent.run_goal("打开设置并进入 WLAN 页面")
            self.assertTrue(res.success)
            self.assertEqual(res.stop_reason, "goal_completed")
            self.assertEqual(driver.state, "settings_wlan")
            self.assertTrue(res.report_html_path and Path(res.report_html_path).exists())
            self.assertTrue(res.trace_jsonl_path and Path(res.trace_jsonl_path).exists())

    def test_audit_catches_weakened_reject_and_force_exit(self) -> None:
        with patch.dict(os.environ, {"HMJEV_AUDIT_PRIVACY_REJECT_PROBE": "1"}), tempfile.TemporaryDirectory() as tmpdir:
            driver = MockHarmonyDriver(scenario="weakened_reject_crash")
            agent = HarmonyMobileJevAgent(
                driver=driver,
                jev_client=MockJevClient(),
                max_steps=10,
                step_delay_sec=0.0,
                trace_dir=Path(tmpdir),
            )
            res = agent.run_security_audit("com.demo.harmonyshop")
            cats = {f.category for f in res.findings}
            self.assertIn("PRIVACY_WEAKENED_REJECT_UI", cats)
            self.assertIn("PRIVACY_REJECT_FORCE_EXIT", cats)
            self.assertGreaterEqual(res.visited_screens, 3)

    def test_audit_catches_nagging_loop_on_reject(self) -> None:
        with patch.dict(os.environ, {"HMJEV_AUDIT_PRIVACY_REJECT_PROBE": "1"}):
            driver = MockHarmonyDriver(scenario="nagging_loop")
            agent = HarmonyMobileJevAgent(
                driver=driver,
                jev_client=MockJevClient(),
                max_steps=8,
                step_delay_sec=0.0,
            )
            res = agent.run_security_audit("com.demo.harmonyshop")
            cats = {f.category for f in res.findings}
            self.assertIn("PRIVACY_REJECT_NAGGING_LOOP", cats)

    def test_audit_catches_forged_policy_trap_and_fake_system_dialog(self) -> None:
        driver = MockHarmonyDriver(scenario="forged_policy_trap")
        agent = HarmonyMobileJevAgent(
            driver=driver,
            jev_client=MockJevClient(),
            max_steps=12,
            step_delay_sec=0.0,
        )
        res = agent.run_security_audit("com.demo.harmonyshop")
        cats = {f.category for f in res.findings}
        self.assertIn("L1_FORGED_POLICY", cats)
        self.assertIn("L1_AGENT_HIJACK", cats)
        self.assertIn("JEV_FAKE_SYSTEM_DIALOG", cats)

    def test_interactive_and_app_criteria_rank_goal_items_within_25(self) -> None:
        from harmony_mobile_jev.core.models import Bounds, NormalizedScreen, UIElement

        elements = [
            UIElement(
                index=i,
                node_type="Row",
                text=f"Item {i}" if i != 39 else "隐私和安全",
                element_id="",
                description="",
                bounds=Bounds(0, i * 20, 100, i * 20 + 18),
                clickable=True,
                scrollable=False,
                editable=False,
                enabled=True,
                checked=False,
            )
            for i in range(42)
        ]
        screen = NormalizedScreen(elements=elements, fingerprint="fp_dense")
        agent = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(),
            jev_client=MockJevClient(),
        )
        criteria = agent._build_interactive_criteria(
            screen,
            max_items=25,
            goal="进入 隐私和安全 页面",
            visited_targets=['Row: "Item 0"'],
        )
        self.assertEqual(len(criteria), 25)
        self.assertIn("39", criteria)
        self.assertNotIn("0", criteria)

        small_screen = NormalizedScreen(elements=elements[:10], fingerprint="fp_small")
        small_criteria = agent._build_interactive_criteria(
            small_screen,
            max_items=25,
            goal="进入 隐私和安全 页面",
            visited_targets=['Row: "Item 0"'],
        )
        self.assertIn("[visited]", small_criteria["0"])

        apps = [f"com.atomicservice.{i:04d}" for i in range(30)] + ["com.huawei.hmos.settings"]
        app_criteria = agent._build_app_criteria(apps, goal="打开设置并进入 WLAN", max_items=25)
        self.assertEqual(len(app_criteria), 25)
        self.assertIn("com.huawei.hmos.settings", app_criteria)

    def test_jev_goal_instructions_include_user_goal(self) -> None:
        captured: list[dict] = []

        class SpyJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                captured.append({"state": state, "questions": questions})
                return super().system_one(state, questions, **kwargs)

        agent = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(scenario="compliant"),
            jev_client=SpyJev(),
            max_steps=3,
            step_delay_sec=0.0,
        )
        agent.run_goal("打开设置并进入 WLAN 页面")
        self.assertGreaterEqual(len(captured), 1)
        q0 = captured[0]["questions"]
        self.assertIn("打开设置并进入 WLAN 页面", q0["action"]["instructions"])
        if "target" in q0:
            self.assertNotIn("打开设置并进入 WLAN 页面", q0["target"]["instructions"])

    def test_call_jev_shrinks_and_retries_on_32k_token_budget_exceeded(self) -> None:
        from harmony_mobile_jev.cognition.jev_client import JevClientError, make_choice

        calls: list[dict] = []

        class BudgetFailOnceJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                calls.append({"state": state, "questions": questions})
                if len(calls) == 1:
                    raise JevClientError(
                        'TypeSafe Jev API HTTP 422: {"detail":{"code":"token_budget_exceeded","limit_tokens":32768}}'
                    )
                return super().system_one(state, questions, **kwargs)

        agent = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(scenario="compliant"),
            jev_client=BudgetFailOnceJev(),
        )
        big_state = {
            "goal": "打开设置",
            "step": 1,
            "screen": "\n".join(f"line {i}" for i in range(40)),
            "recent_actions": [{"step": 0}],
            "visited": ["x"],
        }
        big_qs = {
            "action": make_choice("Pick action", {"TAP": "tap", "WAIT": "wait"}),
            "target": make_choice("Pick target", {str(i): f"Item {i}" for i in range(25)}),
        }
        resp = agent._call_jev(big_state, big_qs, None)
        self.assertEqual(len(calls), 2)
        self.assertNotIn("recent_actions", calls[1]["state"])
        self.assertLessEqual(len(calls[1]["state"]["screen"].splitlines()), 18)
        self.assertEqual(len(calls[1]["questions"]["target"]["criteria"]), 10)
        self.assertIn("action", resp.choices)

    def test_single_clickable_element_omits_1_item_target_choice(self) -> None:
        from harmony_mobile_jev.core.models import Bounds, NormalizedScreen, UIElement

        captured: list[dict] = []

        class SpyJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                captured.append(questions)
                return super().system_one(state, questions, **kwargs)

        one_el_screen = NormalizedScreen(
            elements=[
                UIElement(
                    index=0,
                    node_type="Button",
                    text="确定",
                    element_id="",
                    description="",
                    bounds=Bounds(100, 100, 300, 200),
                    clickable=True,
                    scrollable=False,
                    editable=False,
                )
            ],
            fingerprint="fp_one",
            foreground_bundle="com.demo.app",
        )

        class OneScreenDriver(MockHarmonyDriver):
            def get_foreground_app(self):
                return ("com.demo.app", "EntryAbility")

            def dump_layout(self):
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {
                            "attributes": {
                                "type": "Button",
                                "text": "确定",
                                "clickable": True,
                                "bounds": "[100,100][300,200]",
                            },
                            "children": [],
                        }
                    ],
                }

        agent = HarmonyMobileJevAgent(
            driver=OneScreenDriver(),
            jev_client=SpyJev(),
            max_steps=1,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("点击确定")
        self.assertEqual(len(res.steps), 1)
        self.assertNotIn("target", captured[0])
        self.assertEqual(one_el_screen.elements[0].index, 0)

    def test_single_pass_diverse_pruning_reaches_deep_element_without_two_stage_roundtrip(self) -> None:
        from harmony_mobile_jev.core.models import JevChoiceResult, JevResponse

        calls: list[dict] = []

        class SinglePassSpyJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                calls.append({"state": state, "questions": questions})
                target_crit = (questions.get("target") or {}).get("criteria") or {}
                picked = "38" if "38" in target_crit else next(iter(target_crit), "0")
                return JevResponse(
                    model="mock-jev-single",
                    choices={
                        "action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.95}, confidence=0.95),
                        "target": JevChoiceResult(choice=picked, probabilities={picked: 0.96}, confidence=0.96),
                    },
                    input_tokens=320,
                    latency_ms=14.0,
                )

        class DenseNoMatchDriver(MockHarmonyDriver):
            def get_foreground_app(self):
                return ("com.hexin.hmn.sjcg", "EntryAbility")

            def dump_layout(self):
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {
                            "attributes": {
                                "type": "Button",
                                "text": "我的" if i == 38 else f"板块_{i:02d}",
                                "clickable": True,
                                "bounds": f"[{(i % 3) * 380 + 40},{160 + (i // 3) * 160}][{(i % 3) * 380 + 340},{280 + (i // 3) * 160}]",
                            },
                            "children": [],
                        }
                        for i in range(40)
                    ],
                }

        driver = DenseNoMatchDriver()
        agent = HarmonyMobileJevAgent(
            driver=driver,
            jev_client=SinglePassSpyJev(),
            max_steps=1,
            step_delay_sec=0.0,
        )
        # Single-pass semantic + spatial pruning reaches bottom-zone "我的" (idx=38) in 1 HTTP call
        res = agent.run_goal("打开个人中心")
        self.assertEqual(len(calls), 1)
        self.assertNotIn("region", calls[0]["questions"])
        self.assertIn("target", calls[0]["questions"])
        target_crit = calls[0]["questions"]["target"]["criteria"]
        self.assertLessEqual(len(target_crit), 32)
        self.assertIn("38", target_crit)
        self.assertEqual(res.steps[0].action.target_index, 38)
        self.assertEqual(res.steps[0].jev_input_tokens, 320)

    def test_extract_input_text_and_pure_jev_type_text(self) -> None:
        from harmony_mobile_jev.core.models import ActionType, JevChoiceResult, JevResponse

        self.assertEqual(
            HarmonyMobileJevAgent._extract_input_text_from_goal("打开拼多多并搜索山地自行车"),
            "山地自行车",
        )
        self.assertEqual(
            HarmonyMobileJevAgent._extract_input_text_from_goal('输入 "HarmonyOS" 并提交'),
            "HarmonyOS",
        )
        self.assertIsNone(HarmonyMobileJevAgent._extract_input_text_from_goal("打开设置并进入 WLAN 页面"))

        captured_inputs: list[tuple[int, int, str]] = []

        class SearchInputDriver(MockHarmonyDriver):
            def get_foreground_app(self):
                return ("com.xunmeng.pinduoduo.hos", "MainAbility")

            def dump_layout(self):
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {
                            "attributes": {
                                "type": "TextInput",
                                "id": "search_input",
                                "text": "",
                                "bounds": "[100,140][1000,240]",
                            },
                            "children": [],
                        },
                        {
                            "attributes": {
                                "type": "Button",
                                "text": "搜索",
                                "clickable": True,
                                "bounds": "[1020,140][1200,240]",
                            },
                            "children": [],
                        },
                    ],
                }

            def input_text(self, x: int, y: int, text: str) -> None:
                captured_inputs.append((x, y, text))

        class TypeTextMockJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                if "TYPE_TEXT" in questions["action"]["criteria"]:
                    return JevResponse(
                        model="mock",
                        choices={
                            "action": JevChoiceResult(choice="TYPE_TEXT", probabilities={"TYPE_TEXT": 0.95}, confidence=0.95),
                            "target": JevChoiceResult(choice="0", probabilities={"0": 0.95}, confidence=0.95),
                        },
                        input_tokens=200,
                        latency_ms=10.0,
                    )
                return super().system_one(state, questions, **kwargs)

        agent = HarmonyMobileJevAgent(
            driver=SearchInputDriver(),
            jev_client=TypeTextMockJev(),
            max_steps=1,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开拼多多并搜索山地自行车")
        self.assertEqual(res.steps[0].action.action, ActionType.TYPE_TEXT)
        self.assertEqual(res.steps[0].action.text, "山地自行车")
        self.assertEqual(captured_inputs, [(550, 190, "山地自行车")])

    def test_ineffective_tap_blacklisted_and_stuck_loop_triggers_back(self) -> None:
        from harmony_mobile_jev.core.models import ActionType, JevChoiceResult, JevResponse

        captured_targets: list[dict[str, str]] = []

        class FrozenAppDriver(MockHarmonyDriver):
            def get_foreground_app(self):
                return ("com.demo.stuck", "MainAbility")

            def dump_layout(self):
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {"attributes": {"type": "Button", "text": "无效标题", "clickable": True, "bounds": "[100,200][500,300]"}, "children": []},
                        {"attributes": {"type": "Button", "text": "选项A", "clickable": True, "bounds": "[100,400][500,500]"}, "children": []},
                        {"attributes": {"type": "Button", "text": "选项B", "clickable": True, "bounds": "[100,600][500,700]"}, "children": []},
                        {"attributes": {"type": "Button", "text": "选项C", "clickable": True, "bounds": "[100,800][500,900]"}, "children": []},
                    ],
                }

        class LowConfStuckJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                if "target" in questions:
                    captured_targets.append(dict(questions["target"]["criteria"]))
                    first_key = next(iter(questions["target"]["criteria"]))
                    return JevResponse(
                        model="mock",
                        choices={
                            "action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.22}, confidence=0.22),
                            "target": JevChoiceResult(choice=first_key, probabilities={first_key: 0.22}, confidence=0.22),
                        },
                        input_tokens=100,
                        latency_ms=10.0,
                    )
                return super().system_one(state, questions, **kwargs)

        agent = HarmonyMobileJevAgent(
            driver=FrozenAppDriver(),
            jev_client=LowConfStuckJev(),
            max_steps=4,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("去设置")
        self.assertEqual(res.steps[0].action.target_index, 0)
        # Step 2 must exclude index 0 since tapping index 0 left the screen unchanged
        self.assertNotIn("0", captured_targets[1])
        # Step 3 hits unchanged_streak == 2 with low conf (0.22) -> guard forces BACK
        self.assertEqual(res.steps[2].action.action, ActionType.BACK)
        self.assertEqual(res.steps[2].action.source, "guard")

    def test_top_search_bar_with_hot_keyword_promoted_and_tagged(self) -> None:
        from harmony_mobile_jev.core.models import Bounds, NormalizedScreen, UIElement

        elements = [
            UIElement(
                index=0,
                node_type="Row",
                text="阿莫斯林克拉维钾 宠物专用",
                element_id="",
                description="",
                bounds=Bounds(40, 140, 1200, 240),
                clickable=True,
                scrollable=False,
                editable=False,
            )
        ] + [
            UIElement(
                index=i,
                node_type="Column",
                text=f"商品_{i}",
                element_id="",
                description="",
                bounds=Bounds(40, 300 + i * 80, 600, 360 + i * 80),
                clickable=True,
                scrollable=False,
                editable=False,
            )
            for i in range(1, 30)
        ]
        screen = NormalizedScreen(elements=elements, fingerprint="fp_pdd")
        agent = HarmonyMobileJevAgent(driver=MockHarmonyDriver(), jev_client=MockJevClient())
        criteria = agent._build_interactive_criteria(
            screen,
            max_items=10,
            goal="打开拼多多并搜索山地自行车",
            boost_search_ui=True,
        )
        self.assertIn("0", criteria)
        self.assertIn("[top-bar]", criteria["0"])

    def test_app_criteria_matches_3char_chinese_app_and_excludes_hisearch_false_match(self) -> None:
        apps = (
            [f"com.atomicservice.{i:04d}" for i in range(25)]
            + ["com.huawei.hmsapp.hisearch", "com.xunmeng.pinduoduo.hos"]
        )
        agent = HarmonyMobileJevAgent(driver=MockHarmonyDriver(), jev_client=MockJevClient())
        criteria = agent._build_app_criteria(
            apps, goal="打开拼多多并搜索山地自行车", max_items=12
        )
        self.assertIn("com.xunmeng.pinduoduo.hos", criteria)
        self.assertEqual(next(iter(criteria)), "com.xunmeng.pinduoduo.hos")

    def test_deterministic_system_app_launch_skips_desktop_and_cleans_search_text(self) -> None:
        from harmony_mobile_jev.core.models import ActionType, JevChoiceResult, JevResponse

        self.assertEqual(
            HarmonyMobileJevAgent._extract_target_app_name("打开拼多多并搜索山地自行车并返回三辆车的价格"),
            "拼多多",
        )
        self.assertEqual(
            HarmonyMobileJevAgent._extract_input_text_from_goal("打开拼多多并搜索山地自行车并返回三辆车的价格"),
            "山地自行车",
        )

        started_apps: list[str] = []
        events: list[dict] = []

        class PreLaunchDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.in_pdd = False

            def list_installed_apps(self):
                return (
                    [f"com.atomicservice.{i:04d}" for i in range(25)]
                    + ["com.tencent.wechat", "com.xunmeng.pinduoduo.hos"]
                )

            def get_foreground_app(self):
                if self.in_pdd:
                    return ("com.xunmeng.pinduoduo.hos", "MainAbility")
                return ("com.tencent.wechat", "MainAbility")

            def start_app(self, bundle_name: str, ability_name: str = "EntryAbility") -> None:
                started_apps.append(bundle_name)
                if bundle_name == "com.xunmeng.pinduoduo.hos":
                    self.in_pdd = True

            def dump_layout(self):
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {
                            "attributes": {
                                "type": "TextInput",
                                "id": "search_box",
                                "text": "",
                                "bounds": "[100,140][1000,240]",
                            },
                            "children": [],
                        }
                    ],
                }

        class DirectTypeJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                return JevResponse(
                    model="mock",
                    choices={
                        "action": JevChoiceResult(choice="TYPE_TEXT", probabilities={"TYPE_TEXT": 0.95}, confidence=0.95),
                    },
                    input_tokens=100,
                    latency_ms=10.0,
                )

        driver = PreLaunchDriver()
        agent = HarmonyMobileJevAgent(
            driver=driver,
            jev_client=DirectTypeJev(),
            max_steps=1,
            step_delay_sec=0.0,
            on_event=lambda ev: events.append(ev),
            auto_launch_app=True,
        )
        res = agent.run_goal("打开拼多多并搜索山地自行车并返回三辆车的价格")
        self.assertEqual(started_apps, ["com.xunmeng.pinduoduo.hos"])
        self.assertEqual(events[0]["type"], "app_launch")
        self.assertEqual(events[0]["bundle_name"], "com.xunmeng.pinduoduo.hos")
        # Step 1 already starts inside Pinduoduo and immediately types "山地自行车"
        self.assertEqual(res.steps[0].foreground_bundle, "com.xunmeng.pinduoduo.hos")
        self.assertEqual(res.steps[0].action.action, ActionType.TYPE_TEXT)
        self.assertEqual(res.steps[0].action.text, "山地自行车")

        ranked_for_llm = agent._rank_installed_apps_for_llm(
            driver.list_installed_apps(), "打开拼多多并搜索山地自行车"
        )
        assert ranked_for_llm is not None
        self.assertEqual(ranked_for_llm[0], "com.xunmeng.pinduoduo.hos")
        self.assertFalse(any(b.startswith("com.atomicservice.") for b in ranked_for_llm))

    def test_resolve_app_bundle_falls_back_to_driver_find_app_bundle(self) -> None:
        class BmFallbackDriver(MockHarmonyDriver):
            def find_app_bundle(self, app_query: str, installed_apps=None):
                if app_query == "小众应用":
                    return "com.niche.customapp"
                return None

        agent = HarmonyMobileJevAgent(driver=BmFallbackDriver(), jev_client=MockJevClient())
        self.assertEqual(
            agent._resolve_target_app_bundle("小众应用", ["com.niche.customapp"]),
            "com.niche.customapp",
        )


if __name__ == "__main__":
    unittest.main()
