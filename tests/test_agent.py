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


if __name__ == "__main__":
    unittest.main()
