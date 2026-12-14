"""Unit tests for traditional LLM mode and Jev+LLM Hybrid escalation."""

import unittest

from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent
from harmony_mobile_jev.execution.drivers import MockHarmonyDriver
from harmony_mobile_jev.cognition.jev_client import MockJevClient
from harmony_mobile_jev.cognition.llm_client import MockLLMClient
from harmony_mobile_jev.core.models import JevChoiceResult, JevResponse


class LowConfJevClient(MockJevClient):
    """Simulates Jev returning low confidence so Hybrid must escalate to System Two."""

    def system_one(self, state, questions, *, enable_images=False, enable_long_context=False):
        resp = super().system_one(
            state, questions, enable_images=enable_images, enable_long_context=enable_long_context
        )
        if "action" in resp.choices:
            resp.choices["action"] = JevChoiceResult(
                choice=resp.choices["action"].choice,
                probabilities=resp.choices["action"].probabilities,
                confidence=0.41,
            )
        return resp


class TestLlmAndHybridBrains(unittest.TestCase):
    def test_pure_llm_brain_completes_goal(self) -> None:
        driver = MockHarmonyDriver(scenario="compliant")
        llm = MockLLMClient()
        agent = HarmonyMobileJevAgent(
            driver=driver,
            llm_client=llm,
            brain="llm",
            max_steps=8,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开设置并进入 WLAN 页面")
        self.assertTrue(res.success)
        self.assertEqual(res.brain, "llm")
        self.assertEqual(res.total_input_tokens, 0)
        self.assertGreater(res.total_llm_tokens, 0)
        self.assertTrue(all(s.action.source == "llm" for s in res.steps))

    def test_hybrid_brain_escalates_on_low_confidence(self) -> None:
        driver = MockHarmonyDriver(scenario="compliant")
        jev = LowConfJevClient()
        llm = MockLLMClient()
        agent = HarmonyMobileJevAgent(
            driver=driver,
            jev_client=jev,
            llm_client=llm,
            brain="hybrid",
            hybrid_conf_threshold=0.72,
            max_steps=8,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开设置并进入 WLAN 页面")
        self.assertTrue(res.success)
        self.assertEqual(res.brain, "hybrid")
        self.assertGreater(jev.call_count, 0)
        self.assertGreater(llm.call_count, 0)
        self.assertTrue(any("low_conf" in s.action.note for s in res.steps))

    def test_hybrid_audit_escalates_on_webview_blind_spot(self) -> None:
        driver = MockHarmonyDriver(scenario="compliant")
        jev = MockJevClient()
        llm = MockLLMClient()
        agent = HarmonyMobileJevAgent(
            driver=driver,
            jev_client=jev,
            llm_client=llm,
            brain="hybrid",
            max_steps=12,
            step_delay_sec=0.0,
        )
        res = agent.run_security_audit("com.demo.harmonyshop")
        self.assertGreater(res.visited_screens, 2)
        # MockHarmonyDriver visits app_webview which triggers visual_fallback escalation to LLM
        self.assertGreater(llm.call_count, 0)
        self.assertTrue(any("visual_fallback" in s.action.note for s in res.steps))

    def test_hybrid_escalates_on_need_text_input_and_app_drift(self) -> None:
        from harmony_mobile_jev.cognition.llm_client import LLMDecision
        from harmony_mobile_jev.core.models import ActionType

        class DriftDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.step_i = 0

            def get_foreground_app(self):
                # Step 1: Pinduoduo with empty TextInput; Step 2: drifted to WeChat
                if self.step_i == 0:
                    return ("com.xunmeng.pinduoduo.hos", "MainAbility")
                return ("com.tencent.wechat", "MainAbility")

            def dump_layout(self):
                self.step_i += 1
                if self.step_i == 1:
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
                            },
                            {
                                "attributes": {
                                    "type": "Button",
                                    "text": "推荐",
                                    "clickable": True,
                                    "bounds": "[100,320][400,420]",
                                },
                                "children": [],
                            },
                        ],
                    }
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {
                            "attributes": {
                                "type": "Button",
                                "text": "聊天",
                                "clickable": True,
                                "bounds": "[100,320][400,420]",
                            },
                            "children": [],
                        }
                    ],
                }

        class HighConfWrongJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                # Returns 0.85 confidence on TAP('推荐') even though empty TextInput needs TYPE_TEXT,
                # and 0.85 on step 2 even though foreground drifted to com.tencent.wechat.
                return JevResponse(
                    model="mock",
                    choices={
                        "action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.85}, confidence=0.85),
                        "target": JevChoiceResult(choice="1", probabilities={"1": 0.85}, confidence=0.85),
                    },
                    input_tokens=150,
                    latency_ms=10.0,
                )

        class SpyLLM(MockLLMClient):
            def __init__(self) -> None:
                super().__init__()
                self.hints: list[str] = []

            def decide(self, *, mode, goal, screen_state, recent_actions, installed_apps=None,
                       screenshot_path=None, hybrid_hint="", grid_mode=False) -> LLMDecision:
                self.hints.append(hybrid_hint)
                self.call_count += 1
                if "search_box" in screen_state:
                    return LLMDecision(action="TAP", target_index=0, reasoning="Tap search_box to input")
                return LLMDecision(action="BACK", reasoning="Return from drifted app")

        llm = SpyLLM()
        agent = HarmonyMobileJevAgent(
            driver=DriftDriver(),
            jev_client=HighConfWrongJev(),
            llm_client=llm,
            brain="hybrid",
            hybrid_conf_threshold=0.72,
            max_steps=2,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开拼多多并搜索山地自行车", start_bundle="com.xunmeng.pinduoduo.hos")
        self.assertEqual(len(res.steps), 2)
        self.assertEqual(llm.call_count, 2)
        self.assertIn("need_text_input", llm.hints[0])
        self.assertIn("search_box", res.steps[0].action.note or "search_box")
        # Step 1 LLM picked TAP on editable idx=0 -> auto-upgraded to TYPE_TEXT("山地自行车")
        self.assertEqual(res.steps[0].action.action, ActionType.TYPE_TEXT)
        self.assertEqual(res.steps[0].action.text, "山地自行车")
        # Step 2 drifted to com.tencent.wechat -> triggered app_drift escalation
        self.assertIn("app_drift(com.tencent.wechat!=com.xunmeng.pinduoduo.hos)", llm.hints[1])
        self.assertEqual(res.steps[1].action.action, ActionType.BACK)

    def test_encode_screenshot_b64_downscales_to_compact_jpeg(self) -> None:
        import base64
        import tempfile
        from pathlib import Path
        from PIL import Image
        from harmony_mobile_jev.cognition.llm_client import GenerativeLLMClient

        with tempfile.TemporaryDirectory() as tmpdir:
            raw_png = Path(tmpdir) / "big.png"
            Image.new("RGB", (1260, 2844), (120, 180, 220)).save(raw_png)
            b64_str, media_type = GenerativeLLMClient._encode_screenshot_b64(raw_png)
            self.assertEqual(media_type, "image/jpeg")
            decoded = base64.b64decode(b64_str)
            self.assertLess(len(decoded), 40_000)

    def test_hybrid_escalates_when_jev_scrolls_despite_top_search_bar(self) -> None:
        from harmony_mobile_jev.cognition.llm_client import LLMDecision

        class TopSearchDriver(MockHarmonyDriver):
            def get_foreground_app(self):
                return ("com.xunmeng.pinduoduo.hos", "MainAbility")

            def dump_layout(self):
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2844]"},
                    "children": [
                        {
                            "attributes": {
                                "type": "Row",
                                "text": "加巴喷丁猫用 宠物",
                                "clickable": True,
                                "bounds": "[40,140][1200,240]",
                            },
                            "children": [],
                        },
                        {
                            "attributes": {
                                "type": "Button",
                                "text": "推荐",
                                "clickable": True,
                                "bounds": "[40,320][200,400]",
                            },
                            "children": [],
                        },
                    ],
                }

        class ScrollJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                return JevResponse(
                    model="mock",
                    choices={
                        "action": JevChoiceResult(choice="SCROLL_DOWN", probabilities={"SCROLL_DOWN": 0.45}, confidence=0.45),
                    },
                    input_tokens=100,
                    latency_ms=10.0,
                )

        class SpyLLM(MockLLMClient):
            def __init__(self) -> None:
                super().__init__()
                self.hints: list[str] = []

            def decide(self, *, mode, goal, screen_state, recent_actions, installed_apps=None,
                       screenshot_path=None, hybrid_hint="", grid_mode=False) -> LLMDecision:
                self.call_count += 1
                self.hints.append(hybrid_hint)
                return LLMDecision(action="TAP", target_index=0, reasoning="Click top search bar")

        llm = SpyLLM()
        agent = HarmonyMobileJevAgent(
            driver=TopSearchDriver(),
            jev_client=ScrollJev(),
            llm_client=llm,
            brain="hybrid",
            hybrid_conf_threshold=0.35,
            max_steps=1,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开拼多多并搜索山地自行车", start_bundle="com.xunmeng.pinduoduo.hos")
        self.assertEqual(llm.call_count, 1)
        self.assertIn("need_search_bar", llm.hints[0])
        self.assertEqual(res.steps[0].action.target_index, 0)


if __name__ == "__main__":
    unittest.main()
