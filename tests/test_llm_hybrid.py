"""Unit tests for traditional LLM mode and Jev+LLM Hybrid escalation."""

import unittest

from harmony_mobile_jev.agent import HarmonyMobileJevAgent
from harmony_mobile_jev.drivers import MockHarmonyDriver
from harmony_mobile_jev.jev_client import MockJevClient
from harmony_mobile_jev.llm_client import MockLLMClient
from harmony_mobile_jev.models import JevChoiceResult, JevResponse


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


if __name__ == "__main__":
    unittest.main()
