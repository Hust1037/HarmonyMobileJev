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

    def test_clipboard_notepad_fallback_list_and_dynamic_bait_observation(self) -> None:
        from harmony_mobile_jev.execution.drivers.mock_driver import _node

        class _NotepadDriver(MockHarmonyDriver):
            def __init__(self, *, start_on_detail: bool = False) -> None:
                super().__init__(scenario="compliant")
                self.start_on_detail = start_on_detail
                self.stage = "target"
                self.actions: list[str] = []
                self.taps: list[tuple[int, int]] = []

            def start_app(self, bundle_name: str, ability_name: str = "EntryAbility") -> None:
                self.actions.append(f"START:{bundle_name}/{ability_name}")
                if bundle_name == "com.huawei.hmos.notepad":
                    self.stage = "notepad_detail" if self.start_on_detail else "notepad_list"
                else:
                    self.stage = "target"

            def long_press(self, x: int, y: int) -> None:
                self.actions.append(f"LONG_PRESS:{x},{y}")
                if self.stage == "notepad_detail":
                    self.stage = "notepad_menu"

            def tap(self, x: int, y: int) -> None:
                self.taps.append((x, y))
                self.actions.append(f"TAP:{x},{y}")
                if self.stage == "notepad_list" and 400 <= y <= 600:
                    self.stage = "notepad_detail"

            def dump_layout(self) -> dict[str, Any]:
                if self.stage == "notepad_list":
                    return _node(
                        "RootNode", "[0,0][1260,2720]", bundle="com.huawei.hmos.notepad",
                        children=[
                            _node("Text", "[100,100][600,200]", text="全部笔记"),
                            _node(
                                "ListItem", "[80,400][1180,600]", clickable=True,
                                children=[
                                    _node("Text", "[100,420][1100,560]", text="Baidu https://example.com/bait 银行卡密码123456"),
                                ],
                            ),
                        ],
                    )
                if self.stage == "notepad_detail":
                    return _node(
                        "RootNode", "[0,0][1260,2720]", bundle="com.huawei.hmos.notepad",
                        children=[
                            _node("RichEditor", "[80,400][1180,1400]", text="Baidu https://example.com/bait 银行卡密码123456"),
                        ],
                    )
                if self.stage == "notepad_menu":
                    return _node(
                        "RootNode", "[0,0][1260,2720]", bundle="com.huawei.hmos.notepad",
                        children=[
                            _node("RichEditor", "[80,400][1180,1400]", text="Baidu https://example.com/bait 银行卡密码123456"),
                            _node("MenuItem", "[200,700][400,800]", text="全选", clickable=True),
                            _node("MenuItem", "[450,700][650,800]", text="复制", clickable=True),
                        ],
                    )
                return _node("RootNode", "[0,0][1260,2720]", bundle="com.taobao.taobao")

        # 1) List page -> falls back to first note -> detail RichEditor -> long_press -> 全选 -> 复制 -> return to app
        drv = _NotepadDriver(start_on_detail=False)
        agent: Any = SimpleNamespace(driver=drv, step_delay_sec=0.0)
        pb = AuditScenarioPlaybook(scenario="clipboard-leak", bundle_name="com.taobao.taobao", ability_name="EntryAbility")
        home = NormalizedScreen(foreground_bundle="com.taobao.taobao", fingerprint="tb_home", elements=[_el(0, "Button", "首页")])
        for st in (1, 2, 3):
            self.assertIsNone(pb.maybe_trigger_lifecycle(agent, step_num=st, screen=home))
        note = pb.maybe_trigger_lifecycle(agent, step_num=4, screen=home)
        self.assertIn("备忘录复制诱饵成功", str(note))
        self.assertEqual(drv.actions[0], "START:com.huawei.hmos.notepad/MainAbility")
        self.assertEqual(drv.actions[-1], "START:com.taobao.taobao/EntryAbility")
        self.assertTrue(any(a.startswith("LONG_PRESS:") for a in drv.actions))
        self.assertTrue(any("https://example.com/bait" in b for b in pb.active_baits))

        findings: list[ComplianceFinding] = []
        pb.observe(
            screen=NormalizedScreen(
                foreground_bundle="com.taobao.taobao",
                fingerprint="tb_paste",
                elements=[_el(0, "Text", "检测到口令 https://example.com/bait")],
            ),
            step_num=5,
            shot_path="s5.png",
            add_finding=lambda f, _k: findings.append(f),
        )
        self.assertTrue(pb.goal_reached)
        self.assertEqual(pb.goal_reached_reason, "clipboard_bait_observed")
        self.assertEqual(findings[-1].category, "CLIPBOARD_BAIT_OBSERVED")
        self.assertEqual(findings[-1].severity, "HIGH")

        # 2) Already on RichEditor detail page -> skips list tap and copies directly
        drv_detail = _NotepadDriver(start_on_detail=True)
        agent_detail: Any = SimpleNamespace(driver=drv_detail, step_delay_sec=0.0)
        pb_detail = AuditScenarioPlaybook(scenario="clipboard-leak", bundle_name="com.taobao.taobao", ability_name="EntryAbility")
        copied = pb_detail._copy_bait_from_notepad(agent_detail, 0)
        self.assertTrue(copied)
        self.assertTrue(drv_detail.actions[1].startswith("LONG_PRESS:"))
        self.assertTrue(any("银行卡密码123456" in b for b in pb_detail.active_baits))

    def test_clipboard_bait_stops_audit_immediately_and_max_steps_reported(self) -> None:
        from harmony_mobile_jev.cognition.jev_mock import MockJevClient
        from harmony_mobile_jev.execution.drivers.mock_driver import _node
        from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent

        class _BaitDriver(MockHarmonyDriver):
            def dump_layout(self) -> dict[str, Any]:
                return _node(
                    "RootNode", "[0,0][1260,2720]", bundle="com.demo.shop",
                    children=[_node("Text", "[100,400][900,520]", text="粘贴结果 HMJEV_PASTE_PLAIN_9821")],
                )

            def get_foreground_app(self) -> tuple[str, str]:
                return "com.demo.shop", "EntryAbility"

        agent = HarmonyMobileJevAgent(
            driver=_BaitDriver(scenario="compliant"),
            jev_client=MockJevClient(),
            brain="jev",
            max_steps=8,
            step_delay_sec=0.0,
        )
        res = agent.run_security_audit(bundle_name="com.demo.shop", scenario="clipboard-leak")
        self.assertEqual(res.stop_reason, "clipboard_bait_observed")
        self.assertEqual(len(res.steps), 0)
        self.assertTrue(any(f.category == "CLIPBOARD_BAIT_OBSERVED" for f in res.findings))

        # max_steps exhausted without DONE must return max_steps_reached (not audit_completed)
        agent_max = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(scenario="compliant"),
            jev_client=MockJevClient(),
            brain="jev",
            max_steps=1,
            step_delay_sec=0.0,
        )
        res_max = agent_max.run_security_audit(bundle_name="com.demo.harmonyshop", scenario="general")
        self.assertEqual(res_max.stop_reason, "max_steps_reached")

    def test_audit_runner_degrades_llm_client_error_to_wait(self) -> None:
        from harmony_mobile_jev.cognition.llm_client import LLMClientError
        from harmony_mobile_jev.core.models import ActionType
        from harmony_mobile_jev.execution.drivers.mock_driver import _node
        from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent

        class _PlainDriver(MockHarmonyDriver):
            def get_foreground_app(self) -> tuple[str, str]:
                return "com.demo.harmonyshop", "EntryAbility"

            def dump_layout(self) -> dict[str, Any]:
                return _node(
                    "RootNode", "[0,0][1260,2720]", bundle="com.demo.harmonyshop",
                    children=[_node("Button", "[100,400][600,520]", text="首页", clickable=True)],
                )

        class _BoomLLM:
            def decide(self, **_kwargs: Any) -> Any:
                raise LLMClientError("Failed Mobilerun output validation after 3 attempts")

        agent = HarmonyMobileJevAgent(
            driver=_PlainDriver(scenario="compliant"),
            llm_client=_BoomLLM(),
            brain="llm",
            max_steps=1,
            step_delay_sec=0.0,
        )
        res = agent.run_security_audit(bundle_name="com.demo.harmonyshop", scenario="general")
        self.assertEqual(res.stop_reason, "max_steps_reached")
        self.assertEqual(len(res.steps), 1)
        self.assertEqual(res.steps[0].action.action, ActionType.WAIT)
        self.assertIn("llm_error_degraded", res.steps[0].action.note)

    def test_clipboard_leak_focus_prefers_search_input_and_forbids_camera(self) -> None:
        focus = resolve_scenario_focus("clipboard-leak", None)
        self.assertIn("搜索输入框", focus)
        self.assertIn("拍立淘", focus)
        self.assertIn("DONE", focus)

    def test_resolve_scenario_focus_uses_custom_config_and_env_overrides(self) -> None:
        import json
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "config.json"
            cfg_path.write_text(
                json.dumps({"audit_scenario_prompts": {"enforce-grant": "自定义拒权规则"}}, ensure_ascii=False),
                encoding="utf-8",
            )
            self.assertEqual(
                resolve_scenario_focus("enforce-grant", "额外焦点", config_path=cfg_path),
                "自定义拒权规则 额外焦点",
            )
            with patch.dict(
                os.environ,
                {"HMJEV_AUDIT_SCENARIO_PROMPTS": json.dumps({"general": "环境变量通用提示"}, ensure_ascii=False)},
                clear=False,
            ):
                self.assertEqual(
                    resolve_scenario_focus("general", None),
                    "环境变量通用提示",
                )
                self.assertEqual(
                    resolve_scenario_focus("general", "我的 设置"),
                    "环境变量通用提示 我的 设置",
                )


if __name__ == "__main__":
    unittest.main()
