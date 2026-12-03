"""End-to-end integration tests for HarmonyMobileJevAgent (goal & security audit modes)."""

import tempfile
import unittest
from pathlib import Path

from harmony_mobile_jev.agent import HarmonyMobileJevAgent
from harmony_mobile_jev.drivers import MockHarmonyDriver
from harmony_mobile_jev.jev_client import MockJevClient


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
        with tempfile.TemporaryDirectory() as tmpdir:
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
        from harmony_mobile_jev.models import Bounds, NormalizedScreen, UIElement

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
            self.assertIn("打开设置并进入 WLAN 页面", q0["target"]["instructions"])


if __name__ == "__main__":
    unittest.main()
