"""Integration tests for LLM mode, Manager-Jev Hybrid escalation, and Audit blind-spot escalation."""

import base64
import tempfile
import unittest
from pathlib import Path

from harmony_mobile_jev.cognition.jev_client import MockJevClient
from harmony_mobile_jev.cognition.llm_client import GenerativeLLMClient, LLMDecision, MockLLMClient
from harmony_mobile_jev.cognition.router import EscalationRouter
from harmony_mobile_jev.core.models import (
    ActionType,
    Bounds,
    JevChoiceResult,
    JevResponse,
    NormalizedScreen,
    UIElement,
)
from harmony_mobile_jev.execution.drivers import MockHarmonyDriver
from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent


class BlockedJevClient(MockJevClient):
    """Simulates Jev returning explicit BLOCKED so Hybrid must escalate to System Two."""

    def system_one(self, state, questions, *, enable_images=False, enable_long_context=False):
        resp = super().system_one(
            state, questions, enable_images=enable_images, enable_long_context=enable_long_context
        )
        if "action" in resp.choices and "BLOCKED" in questions.get("action", {}).get("criteria", {}):
            resp.choices["action"] = JevChoiceResult(
                choice="BLOCKED",
                probabilities={"BLOCKED": 0.90},
                confidence=0.90,
            )
        return resp


class ChecklistFallbackManager(MockLLMClient):
    """Manager-protocol mock emitting a checklist first, then taking over directly on escalation."""

    def __init__(self) -> None:
        super().__init__()
        self.escalation_notes: list[str] = []

    def decide(self, **kwargs) -> LLMDecision:
        self.call_count += 1
        esc_note = str(kwargs.get("escalation_note") or "")
        if esc_note:
            self.escalation_notes.append(esc_note)
        screen_state = str(kwargs.get("screen_state") or "")
        if "wlan 设置" in screen_state.lower():
            return LLMDecision(action="", request_accomplished=True, reasoning="Reached WLAN page")
        if "reason=init" in esc_note or not esc_note:
            return LLMDecision(
                action="",
                reasoning="Create checklist for settings navigation",
                checklist=[
                    {"id": 1, "intent": "点击 设置", "tick_rule": {"type": "text_visible", "text": "WLAN"}},
                    {"id": 2, "intent": "点击 WLAN", "tick_rule": {"type": "text_visible", "text": "WLAN 设置"}},
                ],
            )
        # Escalated from Jev BLOCKED: issue direct Manager action
        import re

        for kw in ("wlan", "设置"):
            for line in screen_state.splitlines():
                m = re.match(r"^\s*\[(\d+)\]", line)
                if m and kw in line.lower():
                    return LLMDecision(action="TAP", target_index=int(m.group(1)), reasoning="Manager direct recovery")
        return LLMDecision(action="BACK", reasoning="Fallback back")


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

    def test_hybrid_checklist_escalates_when_jev_blocked(self) -> None:
        driver = MockHarmonyDriver(scenario="compliant")
        jev = BlockedJevClient()
        llm = ChecklistFallbackManager()
        events: list[dict] = []
        agent = HarmonyMobileJevAgent(
            driver=driver,
            jev_client=jev,
            llm_client=llm,
            brain="hybrid",
            checklist_mode=True,
            max_steps=10,
            step_delay_sec=0.0,
            on_event=events.append,
        )
        res = agent.run_goal("打开设置并进入 WLAN 页面")
        self.assertTrue(res.success)
        self.assertEqual(res.brain, "hybrid")
        self.assertGreater(jev.call_count, 0)
        self.assertGreater(llm.call_count, 1)
        escalated = [e for e in events if e.get("type") == "checklist_item_escalated"]
        self.assertTrue(any(e.get("reason") == "blocked" for e in escalated))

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
        self.assertGreater(llm.call_count, 0)
        self.assertTrue(any("visual_fallback" in s.action.note for s in res.steps))

    def test_router_escalates_on_need_text_input_app_drift_and_need_search_bar(self) -> None:
        router = EscalationRouter()
        scr_input = NormalizedScreen(
            elements=[
                UIElement(0, "TextInput", "", "search_box", "", Bounds(100, 140, 1000, 240), True, False, True),
                UIElement(1, "Button", "推荐", "", "", Bounds(100, 320, 400, 420), True, False, False),
            ],
            fingerprint="fp_input",
            foreground_bundle="com.xunmeng.pinduoduo.hos",
        )
        esc_input = router.evaluate(
            mode="goal",
            screen=scr_input,
            chosen_act=ActionType.TAP,
            conf=0.85,
            need_input=True,
            expected_app_bundles={"com.xunmeng.pinduoduo.hos"},
        )
        self.assertTrue(esc_input.should_escalate)
        self.assertIn("need_text_input", esc_input.reasons)

        scr_drift = NormalizedScreen(
            elements=[UIElement(0, "Button", "聊天", "", "", Bounds(100, 320, 400, 420), True, False, False)],
            fingerprint="fp_drift",
            foreground_bundle="com.tencent.wechat",
        )
        esc_drift = router.evaluate(
            mode="goal",
            screen=scr_drift,
            chosen_act=ActionType.TAP,
            conf=0.85,
            expected_app_bundles={"com.xunmeng.pinduoduo.hos"},
        )
        self.assertTrue(esc_drift.should_escalate)
        self.assertIn("app_drift(com.tencent.wechat!=com.xunmeng.pinduoduo.hos)", esc_drift.reasons)

        scr_search_bar = NormalizedScreen(
            elements=[
                UIElement(0, "Row", "加巴喷丁猫用 宠物", "", "", Bounds(40, 140, 1200, 240), True, False, False),
                UIElement(1, "Button", "推荐", "", "", Bounds(40, 320, 200, 400), True, False, False),
            ],
            fingerprint="fp_search",
            foreground_bundle="com.xunmeng.pinduoduo.hos",
        )
        esc_search = router.evaluate(
            mode="goal",
            screen=scr_search_bar,
            chosen_act=ActionType.SCROLL_DOWN,
            conf=0.45,
            need_search_bar=True,
            has_top_search_candidate=True,
            expected_app_bundles={"com.xunmeng.pinduoduo.hos"},
        )
        self.assertTrue(esc_search.should_escalate)
        self.assertIn("need_search_bar", esc_search.reasons)

    def test_encode_screenshot_b64_downscales_to_compact_jpeg(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmpdir:
            raw_png = Path(tmpdir) / "big.png"
            Image.new("RGB", (1260, 2844), (120, 180, 220)).save(raw_png)
            b64_str, media_type = GenerativeLLMClient._encode_screenshot_b64(raw_png)
            self.assertEqual(media_type, "image/jpeg")
            decoded = base64.b64decode(b64_str)
            self.assertLess(len(decoded), 40_000)


if __name__ == "__main__":
    unittest.main()
