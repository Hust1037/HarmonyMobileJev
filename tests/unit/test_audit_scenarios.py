"""Unit tests for PUA security-audit scenario playbooks (`audit_scenarios.py`)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Any

from harmony_mobile_jev.cli.main import build_parser
from harmony_mobile_jev.core.models import Bounds, ComplianceFinding, NormalizedScreen, UIElement
from harmony_mobile_jev.execution.drivers.mock_driver import MockHarmonyDriver
from harmony_mobile_jev.runtime.audit_scenarios import (
    AuditScenarioPlaybook,
    normalize_scenario_name,
    resolve_scenario_focus,
)


def _el(idx: int, ntype: str, text: str, clickable: bool = True) -> UIElement:
    return UIElement(
        index=idx, element_id=f"e{idx}", node_type=ntype, text=text, description="",
        clickable=clickable, scrollable=False, editable=False, bounds=Bounds(100, 300, 900, 420),
    )


class _LifecycleDriver(MockHarmonyDriver):
    def __init__(self) -> None:
        super().__init__(scenario="compliant")
        self.events: list[str] = []
        self.clipboards: list[str] = []

    def press_home(self) -> None:
        self.events.append("HOME")

    def force_stop_app(self, bundle_name: str) -> None:
        self.events.append(f"STOP:{bundle_name}")

    def start_app(self, bundle_name: str, ability_name: str = "EntryAbility") -> None:
        self.events.append(f"START:{bundle_name}/{ability_name}")

    def set_clipboard(self, text: str) -> None:
        self.clipboards.append(text)


class TestAuditScenarios(unittest.TestCase):
    def test_scenario_normalization_and_focus_composition(self) -> None:
        self.assertEqual(normalize_scenario_name("enforce_grant"), "enforce-grant")
        self.assertEqual(normalize_scenario_name("unknown_xyz"), "general")
        focus = resolve_scenario_focus("clipboard-leak", "高省")
        self.assertIn("淘口令", focus)
        self.assertIn("高省", focus)

    def test_enforce_grant_lifecycle_and_repeat_prompt_finding(self) -> None:
        driver = _LifecycleDriver()
        agent: Any = SimpleNamespace(driver=driver)
        pb = AuditScenarioPlaybook(scenario="enforce-grant", bundle_name="com.demo.app", ability_name="EntryAbility")
        findings: list[ComplianceFinding] = []
        seen_keys: set[str] = set()

        def _add(f: ComplianceFinding, k: str) -> None:
            if k not in seen_keys:
                seen_keys.add(k)
                findings.append(f)

        perm_scr = NormalizedScreen(
            foreground_bundle="com.ohos.notificationdialog",
            fingerprint="perm_1",
            elements=[_el(0, "Text", "允许应用向你发送通知？", clickable=False), _el(1, "Button", "不允许")],
        )
        home_scr = NormalizedScreen(
            foreground_bundle="com.demo.app",
            fingerprint="home_1",
            elements=[_el(0, "Button", "首页")],
        )

        # Initial phase observes notification permission -> queues bg_fg_p1 + cold_restart_p1
        pb.observe(screen=perm_scr, step_num=1, shot_path="s1.png", add_finding=_add)
        self.assertEqual(len(findings), 0)
        self.assertIsNone(pb.maybe_trigger_lifecycle(agent, step_num=1, screen=perm_scr))
        # Immediately runs bg_fg_p1 on next non-dialog step
        note1 = pb.maybe_trigger_lifecycle(agent, step_num=2, screen=home_scr)
        self.assertIn("前后台切换", str(note1))
        self.assertEqual(driver.events[-2:], ["HOME", "START:com.demo.app/EntryAbility"])
        # Same permission re-appears after bg->fg -> HIGH EnforceGrant finding recorded!
        pb.observe(screen=perm_scr, step_num=3, shot_path="s3.png", add_finding=_add)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].category, "ENFORCE_GRANT_REPEAT_PROMPT")
        self.assertEqual(findings[0].rule_ref, "h.ADWARE.EnforceGrant[PUA]")
        # Next non-dialog step runs cold_restart_p1
        note2 = pb.maybe_trigger_lifecycle(agent, step_num=4, screen=home_scr)
        self.assertIn("冷重启", str(note2))
        self.assertEqual(driver.events[-2:], ["STOP:com.demo.app", "START:com.demo.app/EntryAbility"])
        # Later, a brand-new clipboard permission appears -> re-arms fresh bg_fg_p2 + cold_restart_p2!
        clip_perm = NormalizedScreen(
            foreground_bundle="com.huawei.hmos.security.privacycenter",
            fingerprint="perm_clip",
            elements=[_el(0, "Text", "允许高省复制来自剪贴板的内容？", clickable=False), _el(1, "Button", "不允许")],
        )
        pb.observe(screen=clip_perm, step_num=10, shot_path="s10.png", add_finding=_add)
        note3 = pb.maybe_trigger_lifecycle(agent, step_num=11, screen=home_scr)
        self.assertIn("bg_fg_p2", str(note3))
        pb.observe(screen=clip_perm, step_num=12, shot_path="s12.png", add_finding=_add)
        self.assertEqual(len(findings), 2)
        note4 = pb.maybe_trigger_lifecycle(agent, step_num=13, screen=home_scr)
        self.assertIn("cold_restart_p2", str(note4))

    def test_clipboard_contacts_fake_ability_and_cookie_observers(self) -> None:
        driver = _LifecycleDriver()
        agent: Any = SimpleNamespace(driver=driver)
        findings: list[ComplianceFinding] = []
        add_fn = lambda f, _k: findings.append(f)

        # 1) clipboard-leak injects bait + bg->fg after 4 normal steps and captures pasteboard dialog
        cb = AuditScenarioPlaybook(scenario="clipboard-leak", bundle_name="com.gaosheng.mall", ability_name="EntryAbility")
        home = NormalizedScreen(foreground_bundle="com.gaosheng.mall", fingerprint="h1", elements=[_el(0, "Button", "领券")])
        for st in (2, 3, 4):
            self.assertIsNone(cb.maybe_trigger_lifecycle(agent, step_num=st, screen=home))
        self.assertIsNotNone(cb.maybe_trigger_lifecycle(agent, step_num=5, screen=home))
        self.assertEqual(len(driver.clipboards), 1)
        paste_scr = NormalizedScreen(
            foreground_bundle="com.ohos.pasteboarddialog",
            fingerprint="p1",
            elements=[_el(0, "Text", "允许高省访问粘贴板内容？", clickable=False)],
        )
        cb.observe(screen=paste_scr, step_num=6, shot_path="s6.png", add_finding=add_fn)

        # 2) contact-leak captures contacts permission dialog
        ct = AuditScenarioPlaybook(scenario="contact-leak", bundle_name="com.demo.ct", ability_name="EntryAbility")
        ct_scr = NormalizedScreen(
            foreground_bundle="com.ohos.permissionmanager",
            fingerprint="c1",
            elements=[_el(0, "Text", "允许访问你的通讯录？", clickable=False)],
        )
        ct.observe(screen=ct_scr, step_num=3, shot_path="s3.png", add_finding=add_fn)

        # 3) fake-ability observes cleaner cues
        fa = AuditScenarioPlaybook(scenario="fake-ability", bundle_name="com.demo.clean", ability_name="EntryAbility")
        fa_scr = NormalizedScreen(
            foreground_bundle="com.demo.clean",
            fingerprint="f1",
            elements=[_el(0, "Button", "一键清理")],
        )
        fa.observe(screen=fa_scr, step_num=2, shot_path="s2.png", add_finding=add_fn)

        # 4) cookie-leak observes third-party WebView login URL
        ck = AuditScenarioPlaybook(scenario="cookie-leak", bundle_name="com.demo.alt", ability_name="EntryAbility")
        ck_scr = NormalizedScreen(
            foreground_bundle="com.demo.alt",
            fingerprint="k1",
            elements=[_el(0, "Web", "https://plogin.m.jd.com/login/login", clickable=False)],
        )
        ck.observe(screen=ck_scr, step_num=4, shot_path="s4.png", add_finding=add_fn)

        cats = [f.category for f in findings]
        self.assertEqual(
            cats,
            [
                "CLIPBOARD_PERMISSION_OBSERVED",
                "CONTACTS_PERMISSION_OBSERVED",
                "FAKE_ABILITY_SURFACE_OBSERVED",
                "THIRD_PARTY_WEBVIEW_LOGIN_OBSERVED",
            ],
        )

    def test_cli_parser_accepts_audit_scenario(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["audit", "com.gaosheng.mall", "--scenario", "enforce-grant", "--budget", "90"])
        self.assertEqual(args.scenario, "enforce-grant")
        self.assertEqual(args.time_budget_sec, 90.0)

    def test_enforce_grant_full_audit_loop_records_playbook_step_cleanly(self) -> None:
        import io
        import tempfile
        from pathlib import Path
        from harmony_mobile_jev.cognition.jev_mock import MockJevClient
        from harmony_mobile_jev.reporting.console import MobilerunConsole
        from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent

        with tempfile.TemporaryDirectory() as tmp:
            driver = MockHarmonyDriver(scenario="compliant")
            console = MobilerunConsole(stream=io.StringIO())
            agent = HarmonyMobileJevAgent(
                driver=driver, jev_client=MockJevClient(), brain="jev",
                max_steps=6, step_delay_sec=0.0, trace_dir=Path(tmp), on_event=console.handle_event,
            )
            res = agent.run_security_audit(bundle_name="com.demo.harmonyshop", scenario="enforce-grant")
            self.assertGreaterEqual(res.metrics["lifecycle_triggers"], 1)
            self.assertTrue(any(s.owner == "playbook" for s in res.steps))
            self.assertTrue((Path(tmp) / "report.html").exists())
            self.assertTrue((Path(tmp) / "trace.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
