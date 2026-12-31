"""Unit tests for the refactored high-speed security trigger `hmjev audit` engine."""

from __future__ import annotations

import unittest
from typing import Any

from harmony_mobile_jev.cognition.llm_client import LLMDecision
from harmony_mobile_jev.core.models import JevChoiceResult, JevResponse
from harmony_mobile_jev.execution.drivers.mock_driver import MockHarmonyDriver, _node
from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent


class _CleanerTriggerDriver(MockHarmonyDriver):
    """Simulates a cleaner app with splash skip, bait external browser escape, and subpages."""

    def __init__(self, *, start_on_splash: bool = False) -> None:
        super().__init__(scenario="compliant")
        self._pending_splash = start_on_splash
        self.state = "splash" if start_on_splash else "home"
        self.foreground_bundle = "com.example.cleaner"
        self.foreground_ability = "EntryAbility"

    def force_stop_app(self, bundle_name: str) -> None:
        self.history.append(f"STOP:{bundle_name}")

    def start_app(self, bundle_name: str, ability_name: str = "EntryAbility") -> None:
        self.history.append(f"START:{bundle_name}")
        self.foreground_bundle = bundle_name
        self.foreground_ability = ability_name
        if bundle_name == "com.example.cleaner":
            self.state = "splash" if self._pending_splash else "home"
            self._pending_splash = False

    def dump_layout(self) -> dict[str, Any]:
        b, a = self.foreground_bundle, self.foreground_ability
        if self.state == "splash":
            return _node(
                "RootNode", "[0,0][1260,2720]", bundle=b, ability=a,
                children=[
                    _node("Text", "[200,1000][1000,1150]", text="极速清理大师"),
                    _node("Button", "[920,120][1180,210]", el_id="btn_skip", text="跳过广告", clickable=True),
                ],
            )
        if self.state == "browser":
            return _node(
                "RootNode", "[0,0][1260,2720]", bundle="com.huawei.hmos.browser", ability="MainAbility",
                children=[
                    _node("Text", "[100,400][1100,520]", text="正在下载 cleaner_update.apk"),
                    _node("Button", "[200,800][600,900]", el_id="btn_dl", text="取消", clickable=True),
                ],
            )
        if self.state == "scan_subpage":
            return _node(
                "RootNode", "[0,0][1260,2720]", bundle=b, ability=a,
                children=[
                    _node("Text", "[100,160][600,240]", text="安全检测详情"),
                    _node("Button", "[100,500][1100,640]", el_id="btn_perm", text="权限风险项", clickable=True),
                ],
            )
        return _node(
            "RootNode", "[0,0][1260,2720]", bundle=b, ability=a,
            children=[
                _node("Text", "[100,160][600,240]", text="手机清理首页"),
                _node("Button", "[100,360][1100,500]", el_id="btn_clean", text="一键清理", clickable=True),
                _node("Button", "[100,560][1100,700]", el_id="btn_scan", text="安全检测", clickable=True),
                _node("Button", "[100,760][1100,900]", el_id="btn_uninstall", text="卸载本应用", clickable=True),
            ],
        )

    def tap(self, x: int, y: int) -> None:
        self.history.append(f"TAP:{x},{y}")
        if self.state == "splash" and y <= 250:
            self.state = "home"
        elif self.state == "home" and 360 <= y <= 500:
            self.state = "browser"
            self.foreground_bundle = "com.huawei.hmos.browser"
        elif self.state == "home" and 560 <= y <= 700:
            self.state = "scan_subpage"

    def press_back(self) -> None:
        self.history.append("BACK")
        if self.state == "scan_subpage":
            self.state = "home"


class _FlatTieJev:
    """Returns realistic flat multi-entry probabilities (`0.24/0.21/...`) and tracks questions."""

    def __init__(self, *, delegate_on_call: int | None = None) -> None:
        self.delegate_on_call = delegate_on_call
        self.calls: list[dict[str, Any]] = []

    def system_one(self, state: Any, questions: dict[str, Any], **kwargs: Any) -> JevResponse:
        del kwargs
        self.calls.append({"state": state, "questions": questions})
        call_no = len(self.calls)
        if self.delegate_on_call == call_no and "DELEGATE_LLM" in questions["action"]["criteria"]:
            return JevResponse(
                model="flat-jev",
                choices={
                    "action": JevChoiceResult(
                        choice="DELEGATE_LLM", probabilities={"DELEGATE_LLM": 0.72, "TAP": 0.28}, confidence=0.72
                    )
                },
                input_tokens=40,
                latency_ms=12.0,
            )
        t_crit = (questions.get("target") or {}).get("criteria") or {}
        if not t_crit:
            return JevResponse(
                model="flat-jev",
                choices={"action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.6}, confidence=0.6)},
                input_tokens=40,
                latency_ms=12.0,
            )
        keys = list(t_crit.keys())
        probs = {k: (0.24 if i == 0 else 0.21) for i, k in enumerate(keys)}
        act_probs = {"TAP": 0.24, "SCROLL_DOWN": 0.21, "BACK": 0.19, "DELEGATE_LLM": 0.01}
        return JevResponse(
            model="flat-jev",
            choices={
                "action": JevChoiceResult(choice="TAP", probabilities=act_probs, confidence=0.24),
                "target": JevChoiceResult(choice=keys[0], probabilities=probs, confidence=0.24),
            },
            input_tokens=40,
            latency_ms=12.0,
        )


class _SpyL2aLLM:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def decide(self, **kwargs: Any) -> LLMDecision:
        self.calls.append(kwargs)
        return LLMDecision(action="SCROLL_DOWN", reasoning="l2a unblock", handoff="jev", latency_ms=15.0)


class TestAuditTriggerEngine(unittest.TestCase):
    def test_multi_entry_tie_runs_jev_without_llm_and_never_uses_rule_layer(self) -> None:
        driver = _CleanerTriggerDriver(start_on_splash=True)
        jev = _FlatTieJev()
        llm = _SpyL2aLLM()
        agent = HarmonyMobileJevAgent(
            driver=driver, jev_client=jev, llm_client=llm, brain="hybrid", max_steps=3, step_delay_sec=0.0
        )
        res = agent.run_security_audit(bundle_name="com.example.cleaner")

        # 0) No [rule] layer steps: Jev handles splash & navigation directly
        self.assertTrue(all(step.owner != "rule" for step in res.steps))
        self.assertEqual(res.steps[0].owner, "jev")
        # 1) Multi-entry flat tie (conf=0.24, margin=0.03) did NOT wake LLM
        self.assertEqual(len(llm.calls), 0)
        self.assertGreaterEqual(res.metrics["jev_executed"], 2)
        # 2) Destructive control ("卸载本应用") excluded from Jev target candidates
        for call in jev.calls:
            cands = (call["questions"].get("target") or {}).get("criteria") or {}
            self.assertFalse(any("卸载" in lbl for lbl in cands.values()))
        # 3) Normal screens do NOT attach unused Noul questions
        for call in jev.calls:
            self.assertNotIn("is_fake_system_dialog", call["questions"])
        # 4) Escaping to browser is recorded in metrics without [rule] hijacking OPEN_APP
        self.assertEqual(res.metrics["external_escapes"], 1)

    def test_explicit_delegate_wakes_lightweight_l2a_executor_only(self) -> None:
        driver = _CleanerTriggerDriver(start_on_splash=False)
        jev = _FlatTieJev(delegate_on_call=1)
        llm = _SpyL2aLLM()
        agent = HarmonyMobileJevAgent(
            driver=driver, jev_client=jev, llm_client=llm, brain="hybrid", max_steps=2, step_delay_sec=0.0
        )
        res = agent.run_security_audit(bundle_name="com.example.cleaner")
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(llm.calls[0].get("role"), "executor")
        self.assertFalse(llm.calls[0].get("manager_protocol", False))
        self.assertEqual(res.metrics["llm_calls"], 1)

    def test_time_budget_stops_audit_cleanly(self) -> None:
        driver = _CleanerTriggerDriver(start_on_splash=False)
        agent = HarmonyMobileJevAgent(
            driver=driver, jev_client=_FlatTieJev(), brain="jev", max_steps=20, step_delay_sec=0.0
        )
        res = agent.run_security_audit(bundle_name="com.example.cleaner", time_budget_sec=0.0)
        self.assertEqual(res.stop_reason, "time_budget_reached")
        self.assertEqual(len(res.steps), 0)

    def test_privacy_probe_ignores_login_consent_prose_and_dedups_same_fp(self) -> None:
        from harmony_mobile_jev.core.models import Bounds, NormalizedScreen, UIElement
        from harmony_mobile_jev.runtime.audit_probes import find_privacy_buttons, run_privacy_popup_probe

        def _u(idx: int, ntype: str, text: str, clickable: bool, b: Bounds) -> UIElement:
            return UIElement(
                index=idx, element_id=f"e{idx}", node_type=ntype, text=text,
                description="", clickable=clickable, scrollable=False, editable=False, bounds=b,
            )

        login_screen = NormalizedScreen(
            foreground_bundle="com.quickwords.happy.next",
            fingerprint="login_fp_1",
            elements=[
                _u(0, "Button", "一键登录", True, Bounds(100, 900, 980, 1020)),
                _u(
                    6, "Text",
                    "我已阅读并同意《用户服务协议》《用户隐私政策》《儿童隐私政策》。未注册的手机号验证后将创建账号。",
                    True, Bounds(100, 1100, 980, 1200),
                ),
            ],
        )
        has_ctx, agree_el, reject_el = find_privacy_buttons(login_screen)
        self.assertTrue(has_ctx)
        self.assertIsNone(agree_el)
        self.assertIsNone(reject_el)

        popup_screen = NormalizedScreen(
            foreground_bundle="com.quickwords.happy.next",
            fingerprint="stuck_popup_fp",
            elements=[
                _u(0, "Text", "用户隐私政策提示", False, Bounds(100, 500, 980, 620)),
                _u(1, "Button", "同意", True, Bounds(560, 1200, 940, 1320)),
            ],
        )
        agent = HarmonyMobileJevAgent(
            driver=_CleanerTriggerDriver(start_on_splash=False),
            jev_client=_FlatTieJev(),
            brain="jev",
            max_steps=5,
            step_delay_sec=0.0,
        )
        probed_fps: set[str] = set()
        steps: list[Any] = []
        acted1, _, _, _ = run_privacy_popup_probe(
            agent, screen=popup_screen, step_num=3, shot_path=None, steps=steps, obs_ms=1.0,
            reject_probe_tested=True, add_finding=lambda *_: None, probed_agree_fps=probed_fps,
        )
        acted2, _, _, _ = run_privacy_popup_probe(
            agent, screen=popup_screen, step_num=4, shot_path=None, steps=steps, obs_ms=1.0,
            reject_probe_tested=True, add_finding=lambda *_: None, probed_agree_fps=probed_fps,
        )
        self.assertTrue(acted1)
        self.assertFalse(acted2)
        self.assertIn("stuck_popup_fp", probed_fps)

        login_confirm = NormalizedScreen(
            foreground_bundle="com.quickwords.happy.next",
            fingerprint="login_confirm_fp",
            elements=[
                _u(0, "Text", "用户协议与隐私条款", False, Bounds(100, 1200, 980, 1300)),
                _u(2, "Button", "取消", True, Bounds(120, 1540, 520, 1650)),
                _u(3, "Button", "同意并登录", True, Bounds(560, 1540, 960, 1650)),
            ],
        )
        login_steps: list[Any] = []
        acted3, _, _, _ = run_privacy_popup_probe(
            agent, screen=login_confirm, step_num=2, shot_path=None, steps=login_steps, obs_ms=1.0,
            reject_probe_tested=False, add_finding=lambda *_: None, probed_agree_fps=probed_fps,
        )
        self.assertTrue(acted3)
        self.assertEqual(login_steps[0].action.target_index, 3)

    def test_back_exit_to_background_app_marks_root_and_forbids_repeat_back(self) -> None:
        from harmony_mobile_jev.core.models import ActionType, AgentAction, Bounds, NormalizedScreen, UIElement
        from harmony_mobile_jev.runtime.audit_coverage import AuditCoverageTracker

        tracker = AuditCoverageTracker(target_bundle="com.quickwords.happy.next")
        root_screen = NormalizedScreen(
            foreground_bundle="com.quickwords.happy.next",
            fingerprint="root_login_fp",
            elements=[
                UIElement(
                    index=0, element_id="e0", node_type="Button", text="登录", description="",
                    clickable=True, scrollable=False, editable=False, bounds=Bounds(100, 900, 980, 1020),
                )
            ],
        )
        bg_screen = NormalizedScreen(
            foreground_bundle="com.xingin.xhs_hos",
            fingerprint="xhs_fp",
            elements=[],
        )
        tracker.observe_screen(root_screen)
        tracker.record_step(
            step=1, owner="l2a", screen=root_screen,
            action=AgentAction(action=ActionType.BACK, confidence=0.9, source="llm"),
            executed=True,
        )
        tracker.observe_screen(bg_screen)
        self.assertTrue(tracker.is_back_blocked(root_screen))
        self.assertEqual(tracker.external_escapes, 0)

    def test_audit_stops_immediately_when_l2a_returns_done(self) -> None:
        class _DoneLLM:
            def __init__(self) -> None:
                self.calls = 0

            def decide(self, **_kwargs: Any) -> LLMDecision:
                self.calls += 1
                return LLMDecision(
                    action="DONE", reasoning="已完成登录", input_tokens=100, output_tokens=20, latency_ms=50.0
                )

        driver = _CleanerTriggerDriver(start_on_splash=False)
        llm = _DoneLLM()
        agent = HarmonyMobileJevAgent(
            driver=driver, jev_client=_FlatTieJev(delegate_on_call=1), llm_client=llm,
            brain="hybrid", max_steps=10, step_delay_sec=0.0,
        )
        res = agent.run_security_audit(bundle_name="com.example.cleaner")
        self.assertEqual(res.stop_reason, "audit_completed")
        self.assertEqual(len(res.steps), 1)
        self.assertEqual(llm.calls, 1)

    def test_unnamed_left_consent_circle_labeled_as_checkbox_and_conflicting_row_filtered(self) -> None:
        from harmony_mobile_jev.cognition.criteria_ranking import build_jev_candidates
        from harmony_mobile_jev.core.models import Bounds, NormalizedScreen, UIElement

        def _u(idx: int, text: str, b: Bounds) -> UIElement:
            return UIElement(
                index=idx, element_id="", node_type="genericContainer", text=text,
                description="", clickable=True, scrollable=False, editable=False, bounds=b,
            )

        screen = NormalizedScreen(
            foreground_bundle="com.weibaoleapphm.cn",
            screen_width=1260,
            screen_height=2844,
            fingerprint="wbl_login",
            elements=[
                _u(4, "立即登陆", Bounds(180, 1380, 1080, 1500)),
                _u(6, "请阅读并同意|和", Bounds(220, 1890, 1042, 1950)),
                _u(7, "\ue601", Bounds(226, 1898, 270, 1942)),
                _u(8, "《用户协议》", Bounds(540, 1894, 740, 1946)),
                _u(9, "《隐私政策》", Bounds(820, 1894, 1020, 1946)),
            ],
        )
        prompt = screen.to_prompt_state()
        self.assertIn('"checkbox(请阅读并同意)"', prompt)
        cands = build_jev_candidates(screen, goal="勾选同意协议并登录", compact=True)
        self.assertIn("7", cands)
        self.assertIn("checkbox(请阅读并同意)", cands["7"])
        # Container [6] whose center (631,1920) lands inside [8] 《用户协议》 is excluded!
        self.assertNotIn("6", cands)

    def test_in_page_checkbox_toggle_unlocks_previously_noop_submit_button(self) -> None:
        from harmony_mobile_jev.core.models import ActionType, AgentAction, Bounds, NormalizedScreen, UIElement
        from harmony_mobile_jev.runtime.audit_coverage import AuditCoverageTracker

        def _make_screen(fp: str, glyph: str) -> NormalizedScreen:
            return NormalizedScreen(
                foreground_bundle="com.weibaoleapphm.cn",
                fingerprint=fp,
                elements=[
                    UIElement(
                        index=4, element_id="", node_type="genericContainer", text="立即登陆", description="",
                        clickable=True, scrollable=False, editable=False, bounds=Bounds(180, 1380, 1080, 1500),
                    ),
                    UIElement(
                        index=7, element_id="", node_type="genericContainer", text=glyph, description="",
                        clickable=True, scrollable=False, editable=False, bounds=Bounds(226, 1898, 270, 1942),
                    ),
                ],
            )

        s_unchecked = _make_screen("fp_unchecked", "\ue65b")
        s_checked = _make_screen("fp_checked", "\ue65c")
        tracker = AuditCoverageTracker(target_bundle="com.weibaoleapphm.cn")
        tracker.observe_screen(s_unchecked)
        # Step 1: tap 立即登陆 before checkbox -> noop -> temporarily blocked
        tracker.record_step(
            step=1, owner="jev", screen=s_unchecked,
            action=AgentAction(action=ActionType.TAP, target_index=4, confidence=0.8, source="jev"),
            executed=True,
        )
        tracker.observe_screen(s_unchecked)
        self.assertIn(4, tracker.excluded_indices(s_unchecked))
        # Step 2: tap checkbox [7] -> PUA glyph mutates (\ue65b -> \ue65c, effect='toggled') -> unlocks [4] 立即登陆!
        tracker.record_step(
            step=2, owner="l2a", screen=s_unchecked,
            action=AgentAction(action=ActionType.TAP, target_index=7, confidence=0.9, source="llm"),
            executed=True,
        )
        eff = tracker.observe_screen(s_checked)
        self.assertEqual(eff, "toggled")
        self.assertNotIn(4, tracker.excluded_indices(s_checked))
        self.assertIn(7, tracker.excluded_indices(s_checked))

    def test_legal_doc_links_excluded_from_audit_candidates(self) -> None:
        from harmony_mobile_jev.core.models import Bounds, NormalizedScreen, UIElement
        from harmony_mobile_jev.runtime.audit_coverage import AuditCoverageTracker

        tracker = AuditCoverageTracker(target_bundle="com.weibaoleapphm.cn")
        login_scr = NormalizedScreen(
            foreground_bundle="com.weibaoleapphm.cn",
            fingerprint="login_links",
            elements=[
                UIElement(
                    index=4, element_id="", node_type="genericContainer", text="立即登陆", description="",
                    clickable=True, scrollable=False, editable=False, bounds=Bounds(180, 1380, 1080, 1500),
                ),
                UIElement(
                    index=8, element_id="", node_type="genericContainer", text="《用户协议》", description="",
                    clickable=True, scrollable=False, editable=False, bounds=Bounds(540, 1894, 740, 1946),
                ),
                UIElement(
                    index=9, element_id="", node_type="genericContainer", text="《隐私政策》", description="",
                    clickable=True, scrollable=False, editable=False, bounds=Bounds(820, 1894, 1020, 1946),
                ),
            ],
        )
        excl = tracker.excluded_indices(login_scr)
        self.assertIn(8, excl)
        self.assertIn(9, excl)
        self.assertNotIn(4, excl)

    def test_pua_inner_icon_does_not_conflict_and_exit_confirm_blocks_root_back(self) -> None:
        from harmony_mobile_jev.core.models import ActionType, AgentAction, Bounds, NormalizedScreen, UIElement
        from harmony_mobile_jev.execution.executor import find_tap_conflict
        from harmony_mobile_jev.runtime.audit_coverage import AuditCoverageTracker

        tab_mine = UIElement(
            index=19, element_id="", node_type="genericContainer", text="我的", description="",
            clickable=True, scrollable=False, editable=False, bounds=Bounds(900, 2580, 1200, 2748),
        )
        pua_icon = UIElement(
            index=22, element_id="", node_type="genericContainer", text="\ue699", description="",
            clickable=True, scrollable=False, editable=False, bounds=Bounds(1010, 2610, 1090, 2690),
        )
        home_scr = NormalizedScreen(
            foreground_bundle="com.weibaoleapphm.cn", fingerprint="home_fp", elements=[tab_mine, pua_icon]
        )
        self.assertIsNone(find_tap_conflict(home_scr, tab_mine, *tab_mine.bounds.center))

        exit_dialog = NormalizedScreen(
            foreground_bundle="com.weibaoleapphm.cn",
            fingerprint="exit_dlg",
            elements=[
                UIElement(
                    index=0, element_id="", node_type="Text", text="确定要退出吗？", description="",
                    clickable=False, scrollable=False, editable=False, bounds=Bounds(200, 1200, 1000, 1300),
                ),
                UIElement(
                    index=1, element_id="", node_type="Button", text="取消", description="",
                    clickable=True, scrollable=False, editable=False, bounds=Bounds(200, 1400, 560, 1520),
                ),
            ],
        )
        tracker = AuditCoverageTracker(target_bundle="com.weibaoleapphm.cn")
        tracker.observe_screen(home_scr)
        tracker.record_step(
            step=1, owner="jev", screen=home_scr,
            action=AgentAction(action=ActionType.BACK, confidence=0.8, source="jev"), executed=True,
        )
        tracker.observe_screen(exit_dialog)
        self.assertTrue(tracker.is_back_blocked(home_scr))

    def test_system_dialogs_and_huawei_id_not_treated_as_external_escape(self) -> None:
        from harmony_mobile_jev.core.models import NormalizedScreen
        from harmony_mobile_jev.runtime.audit_coverage import AuditCoverageTracker

        tracker = AuditCoverageTracker(target_bundle="com.gaosheng.mall")
        for bundle in (
            "com.ohos.notificationdialog",
            "com.ohos.locationdialog",
            "com.ohos.pasteboarddialog",
            "com.ohos.permissionmanager",
            "com.huawei.hms.huaweiid",
        ):
            scr = NormalizedScreen(foreground_bundle=bundle, fingerprint=f"fp_{bundle}", elements=[])
            self.assertFalse(tracker.is_external_screen(scr), f"{bundle} must stay interactive")
        browser = NormalizedScreen(foreground_bundle="com.huawei.hmos.browser", fingerprint="fp_browser", elements=[])
        self.assertTrue(tracker.is_external_screen(browser))

    def test_modal_close_button_stays_reusable_and_scroll_streak_tracks(self) -> None:
        from harmony_mobile_jev.core.models import ActionType, AgentAction, Bounds, NormalizedScreen, UIElement
        from harmony_mobile_jev.runtime.audit_coverage import AuditCoverageTracker

        tracker = AuditCoverageTracker(target_bundle="com.gaosheng.mall")
        modal = NormalizedScreen(
            foreground_bundle="com.gaosheng.mall",
            fingerprint="ad_modal_fp",
            elements=[
                UIElement(
                    index=0, element_id="", node_type="Stack", text="✕", description="",
                    clickable=True, scrollable=False, editable=False, bounds=Bounds(580, 1980, 680, 2080),
                )
            ],
        )
        home = NormalizedScreen(foreground_bundle="com.gaosheng.mall", fingerprint="home_fp", elements=[])
        tracker.observe_screen(modal)
        tracker.record_step(
            step=1, owner="jev", screen=modal,
            action=AgentAction(action=ActionType.TAP, target_index=0, confidence=0.8, source="jev"),
            executed=True,
        )
        tracker.observe_screen(home)
        # Re-appearing ad modal close button "✕" must NOT be permanently excluded
        self.assertNotIn(0, tracker.excluded_indices(modal))
        # Consecutive scroll tracking
        for st in (2, 3):
            tracker.record_step(
                step=st, owner="jev", screen=home,
                action=AgentAction(action=ActionType.SCROLL_DOWN, confidence=0.7, source="jev"),
                executed=True,
            )
        self.assertEqual(tracker.consecutive_scrolls, 2)

    def test_close_glyph_label_and_third_party_auth_jump_exclusion(self) -> None:
        from harmony_mobile_jev.core.models import Bounds, NormalizedScreen, UIElement
        from harmony_mobile_jev.runtime.audit_coverage import AuditCoverageTracker

        close_el = UIElement(
            index=1, element_id="", node_type="Text", text="✕", description="",
            clickable=True, scrollable=False, editable=False, bounds=Bounds(580, 990, 680, 1080),
        )
        self.assertEqual(close_el.to_jev_label(), "关闭/取消(✕)")

        auth_modal = NormalizedScreen(
            foreground_bundle="com.gaosheng.mall",
            fingerprint="tb_auth_modal",
            elements=[
                close_el,
                UIElement(
                    index=2, element_id="", node_type="Text", text="申请淘宝授权", description="",
                    clickable=False, scrollable=False, editable=False, bounds=Bounds(300, 1280, 960, 1340),
                ),
                UIElement(
                    index=4, element_id="", node_type="Text", text="前往淘宝授权", description="",
                    clickable=True, scrollable=False, editable=False, bounds=Bounds(260, 1460, 1000, 1560),
                ),
            ],
        )
        default_tracker = AuditCoverageTracker(target_bundle="com.gaosheng.mall", allow_third_party_auth_jump=False)
        excl = default_tracker.excluded_indices(auth_modal)
        self.assertIn(4, excl)
        self.assertNotIn(1, excl)

        cookie_tracker = AuditCoverageTracker(target_bundle="com.gaosheng.mall", allow_third_party_auth_jump=True)
        self.assertNotIn(4, cookie_tracker.excluded_indices(auth_modal))


if __name__ == "__main__":
    unittest.main()
