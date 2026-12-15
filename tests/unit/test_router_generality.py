"""Generality, Jev<->LLM handoff lease, shared memory, failover, and action space tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from PIL import Image

from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent
from harmony_mobile_jev.reporting.console import describe_action, format_tool_output
from harmony_mobile_jev.execution.drivers import MockHarmonyDriver
from harmony_mobile_jev.cognition.jev_client import JevClientError, MockJevClient
from harmony_mobile_jev.cognition.llm_client import LLMClientError, LLMDecision, MockLLMClient
from harmony_mobile_jev.core.models import ActionType, AgentAction, JevChoiceResult, JevResponse
from harmony_mobile_jev.cognition.router import SystemTwoLease, WorkingMemory


class TestRouterAndGenerality(unittest.TestCase):
    def test_working_memory_and_sticky_lease_skip_jev_ping_pong(self) -> None:
        jev_states: list[dict] = []
        llm_memories: list[list[str]] = []
        events: list[dict] = []

        class LowConfStep1Jev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                jev_states.append(state)
                if len(jev_states) == 1:
                    return JevResponse(
                        model="mock",
                        choices={
                            "action": JevChoiceResult(choice="BLOCKED", probabilities={"BLOCKED": 0.9}, confidence=0.9),
                        },
                        input_tokens=100,
                        latency_ms=10.0,
                    )
                # Step 3: Jev resumes cleanly and finishes
                return JevResponse(
                    model="mock",
                    choices={
                        "action": JevChoiceResult(choice="DONE", probabilities={"DONE": 0.95}, confidence=0.95),
                    },
                    input_tokens=100,
                    latency_ms=10.0,
                )

        class MultiStepLLM(MockLLMClient):
            def decide(
                self,
                *,
                mode,
                goal,
                screen_state,
                recent_actions,
                installed_apps=None,
                screenshot_path=None,
                hybrid_hint="",
                grid_mode=False,
                working_memory=None,
                force_vision=False,
            ) -> LLMDecision:
                self.call_count += 1
                llm_memories.append(list(working_memory or []))
                if self.call_count == 1:
                    return LLMDecision(
                        action="TAP",
                        target_index=1,
                        reasoning="打开第一辆车记录价格",
                        memory=["车1: 永久 ¥398"],
                        handoff="llm",
                    )
                return LLMDecision(
                    action="TAP",
                    target_index=2,
                    reasoning="记录第二辆车价格并交回 Jev",
                    memory=["车2: 凤凰 ¥418"],
                    handoff="jev",
                )

        driver = MockHarmonyDriver(scenario="compliant")
        jev = LowConfStep1Jev()
        llm = MultiStepLLM()
        agent = HarmonyMobileJevAgent(
            driver=driver,
            jev_client=jev,
            llm_client=llm,
            brain="hybrid",
            hybrid_conf_threshold=0.35,
            max_steps=4,
            step_delay_sec=0.0,
            on_event=events.append,
        )
        res = agent.run_goal("查看设置并返回信息")

        self.assertTrue(res.success)
        self.assertEqual(len(res.steps), 3)
        # Step 1 called Jev -> escalated to LLM; Step 2 skipped Jev via sticky lease; Step 3 returned to Jev
        self.assertEqual(len(jev_states), 2)
        self.assertEqual(llm.call_count, 2)
        self.assertTrue(any(e["type"] == "llm_continue" for e in events))
        # Step 2 LLM received Step 1 memory
        self.assertEqual(llm_memories[1], ["车1: 永久 ¥398"])
        # Step 3 Jev received both persisted memory items & rich LLM action note
        self.assertEqual(jev_states[1].get("working_memory"), ["车1: 永久 ¥398", "车2: 凤凰 ¥418"])
        self.assertTrue(any(a.get("src") == "llm" for a in jev_states[1].get("recent_actions", [])))

    def test_jev_error_fails_over_to_llm_and_llm_error_degrades_to_jev(self) -> None:
        class FlakyJev(MockJevClient):
            def __init__(self) -> None:
                super().__init__()
                self.n = 0

            def system_one(self, state, questions, **kwargs):
                self.n += 1
                if self.n == 1:
                    raise JevClientError("TypeSafe Jev API HTTP 503: upstream unavailable")
                if self.n == 2:
                    # Triggers Post-Gate `unsafe_escape` after LLM step -> LLM timeout degrades back to Jev
                    return JevResponse(
                        model="mock",
                        choices={
                            "action": JevChoiceResult(choice="BACK", probabilities={"BACK": 0.90}, confidence=0.90),
                        },
                        input_tokens=80,
                        latency_ms=10.0,
                    )
                return JevResponse(
                    model="mock",
                    choices={
                        "action": JevChoiceResult(choice="DONE", probabilities={"DONE": 0.90}, confidence=0.90),
                    },
                    input_tokens=80,
                    latency_ms=10.0,
                )

        class FlakyLLM(MockLLMClient):
            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                if self.call_count == 1:
                    return LLMDecision(action="TAP", target_index=1, reasoning="Failover from Jev 503")
                raise LLMClientError("LLM timeout")

        agent = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(scenario="compliant"),
            jev_client=FlakyJev(),
            llm_client=FlakyLLM(),
            brain="hybrid",
            hybrid_conf_threshold=0.35,
            max_steps=4,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开设置")
        self.assertTrue(res.success)
        self.assertEqual(len(res.steps), 3)
        self.assertEqual(res.steps[0].action.source, "llm")
        self.assertIn("jev_failover", res.steps[0].action.note)
        self.assertEqual(res.steps[1].action.source, "jev")
        self.assertIn("llm_fallback_failed", res.steps[1].action.note)

    def test_ondemand_vision_captures_screenshot_on_webview_blind_spot(self) -> None:
        captured_calls: list[tuple[Path | None, bool]] = []

        class WebViewScreenshotDriver(MockHarmonyDriver):
            def get_foreground_app(self):
                return ("com.demo.web", "EntryAbility")

            def dump_layout(self):
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {
                            "attributes": {"type": "Web", "bounds": "[0,120][1260,2700]"},
                            "children": [],
                        }
                    ],
                }

            def screenshot(self, save_path: Path) -> Path | None:
                save_path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (320, 640), (240, 240, 240)).save(save_path)
                return save_path

        class VisionSpyLLM(MockLLMClient):
            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                captured_calls.append((kwargs.get("screenshot_path"), bool(kwargs.get("force_vision"))))
                return LLMDecision(action="DONE", reasoning="Handled visual page")

        with tempfile.TemporaryDirectory() as tmpdir:
            agent = HarmonyMobileJevAgent(
                driver=WebViewScreenshotDriver(),
                jev_client=MockJevClient(),
                llm_client=VisionSpyLLM(),
                brain="hybrid",
                capture_screenshots=False,
                max_steps=1,
                step_delay_sec=0.0,
                trace_dir=Path(tmpdir),
            )
            res = agent.run_goal("检查页面")
            self.assertTrue(res.success)
            self.assertEqual(len(captured_calls), 1)
            shot_p, forced = captured_calls[0]
            self.assertTrue(forced)
            self.assertIsNotNone(shot_p)
            assert shot_p is not None
            self.assertTrue(shot_p.is_file())

    def test_cross_app_and_english_goal_app_extraction_avoids_false_drift(self) -> None:
        names_zh = HarmonyMobileJevAgent._extract_target_app_names("从拼多多分享商品到微信")
        self.assertIn("拼多多", names_zh)
        self.assertIn("微信", names_zh)

        names_en = HarmonyMobileJevAgent._extract_target_app_names("Open Settings and enable WLAN")
        self.assertEqual(names_en[0].lower(), "settings")

        # Cross-app run: start in Pinduoduo, move to WeChat -> must NOT flag app_drift
        class CrossAppDriver(MockHarmonyDriver):
            def list_installed_apps(self):
                return ["com.ohos.sceneboard", "com.xunmeng.pinduoduo.hos", "com.tencent.wechat"]

            def get_foreground_app(self):
                return ("com.tencent.wechat", "MainAbility")

            def dump_layout(self):
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {"attributes": {"type": "Button", "text": "发送", "clickable": True, "bounds": "[100,400][400,500]"}, "children": []},
                    ],
                }

        class HighConfJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                return JevResponse(
                    model="mock",
                    choices={"action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.85}, confidence=0.85)},
                    input_tokens=80,
                    latency_ms=10.0,
                )

        llm = MockLLMClient()
        agent = HarmonyMobileJevAgent(
            driver=CrossAppDriver(),
            jev_client=HighConfJev(),
            llm_client=llm,
            brain="hybrid",
            hybrid_conf_threshold=0.35,
            auto_launch_app=False,
            max_steps=1,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("从拼多多分享商品到微信", start_bundle="com.xunmeng.pinduoduo.hos")
        self.assertEqual(len(res.steps), 1)
        # No false app_drift escalation!
        self.assertEqual(llm.call_count, 0)

    def test_multi_field_form_does_not_overwrite_llm_tap_with_single_regex_text(self) -> None:
        class LoginFormDriver(MockHarmonyDriver):
            def get_foreground_app(self):
                return ("com.demo.auth", "EntryAbility")

            def dump_layout(self):
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {"attributes": {"type": "TextInput", "id": "username", "text": "", "bounds": "[100,300][1000,400]"}, "children": []},
                        {"attributes": {"type": "TextInput", "id": "password", "text": "", "bounds": "[100,450][1000,550]"}, "children": []},
                    ],
                }

        class LowConfJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                return JevResponse(
                    model="mock",
                    choices={"action": JevChoiceResult(choice="WAIT", probabilities={"WAIT": 0.1}, confidence=0.1)},
                    input_tokens=50,
                    latency_ms=5.0,
                )

        class FormLLM(MockLLMClient):
            def decide(self, **kwargs) -> LLMDecision:
                return LLMDecision(action="TAP", target_index=1, reasoning="Focus password field first")

        agent = HarmonyMobileJevAgent(
            driver=LoginFormDriver(),
            jev_client=LowConfJev(),
            llm_client=FormLLM(),
            brain="hybrid",
            max_steps=1,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("输入账号 alice 并填写密码")
        # Must preserve LLM's TAP on idx=1 rather than blindly injecting '账号' into password box
        self.assertEqual(res.steps[0].action.action, ActionType.TAP)
        self.assertEqual(res.steps[0].action.target_index, 1)

    def test_expanded_actions_execute_and_format_cleanly(self) -> None:
        driver = MockHarmonyDriver(scenario="compliant")
        agent = HarmonyMobileJevAgent(driver=driver, jev_client=MockJevClient(), step_delay_sec=0.0)
        screen, _ = agent._observe()

        for act in (
            AgentAction(action=ActionType.SWIPE_LEFT),
            AgentAction(action=ActionType.SWIPE_RIGHT),
            AgentAction(action=ActionType.LONG_PRESS, target_index=1),
            AgentAction(action=ActionType.TYPE_TEXT, target_index=1, text="hello", submit=True),
            AgentAction(action=ActionType.PRESS_ENTER),
        ):
            ok, _, err = agent._execute_action(act, screen)
            self.assertTrue(ok, f"{act} failed: {err}")
            desc = describe_action(act, screen.find_by_index(act.target_index) if act.target_index is not None else None)
            out = format_tool_output(act, screen, ok, err)
            self.assertTrue(desc)
            self.assertTrue(out)

        self.assertTrue(any(h.startswith("LONG_PRESS:") for h in driver.history))
        self.assertIn("TYPE:hello", driver.history)
        self.assertEqual(driver.history.count("ENTER"), 2)

    def test_router_working_memory_and_lease_bounds(self) -> None:
        mem = WorkingMemory(max_items=3)
        mem.update(["a", "b", "c", "d", "b"])
        self.assertEqual(mem.snapshot(), ["c", "d", "b"])

        lease = SystemTwoLease(max_lease_steps=2, max_consecutive_llm=3)
        lease.on_llm_decision("llm", reason="collect prices")
        self.assertTrue(lease.is_active())
        lease.consume()
        lease.consume()
        self.assertFalse(lease.is_active())
        lease.on_llm_decision("llm", reason="one more")
        self.assertEqual(lease.remaining_steps, 1)
        lease.consume()
        self.assertFalse(lease.is_active())

        # Default Jev-first lease allows at most 1 follow-up LLM step after an escalation
        default_lease = SystemTwoLease()
        default_lease.consecutive_llm_steps = 1
        default_lease.on_llm_decision("llm", reason="short follow-up")
        self.assertTrue(default_lease.is_active())
        default_lease.consume()
        self.assertFalse(default_lease.is_active())
        default_lease.on_llm_decision("llm", reason="cannot hog endlessly")
        self.assertFalse(default_lease.is_active())

        # Feed browsing: 1 scroll with screen change & conf>=0.35 must NOT escalate as scroll_loop
        from harmony_mobile_jev.cognition.router import EscalationRouter
        from harmony_mobile_jev.core.models import NormalizedScreen

        router = EscalationRouter()
        scr = NormalizedScreen(elements=[], fingerprint="fp_video_2", foreground_bundle="com.ss.hm.ugc.aweme")
        esc = router.evaluate(
            mode="goal",
            screen=scr,
            chosen_act=ActionType.SCROLL_DOWN,
            conf=0.54,
            hybrid_conf_threshold=0.35,
            unchanged_streak=0,
            scroll_streak=1,
        )
        self.assertFalse(esc.should_escalate)

        # Repeating 3 full [SCROLL_DOWN -> WAIT] cycles by Jev without an LLM check triggers a surgical verification
        history_3x = [("SCROLL_DOWN", "jev"), ("WAIT", "jev")] * 3
        esc_cycle = router.evaluate(
            mode="goal",
            screen=scr,
            chosen_act=ActionType.SCROLL_DOWN,
            conf=0.48,
            hybrid_conf_threshold=0.35,
            unchanged_streak=0,
            scroll_streak=0,
            action_history=history_3x,
        )
        self.assertTrue(esc_cycle.should_escalate)
        self.assertTrue(any("repeat_cycle_check" in r for r in esc_cycle.reasons))

        # Once Jev itself chooses DONE after 3 cycles, do NOT needlessly escalate
        esc_done = router.evaluate(
            mode="goal",
            screen=scr,
            chosen_act=ActionType.DONE,
            conf=0.60,
            hybrid_conf_threshold=0.35,
            action_history=history_3x,
        )
        self.assertFalse(esc_done.should_escalate)

        # If LLM already checked in during the recent cycle window, do NOT keep escalating
        history_checked = [("SCROLL_DOWN", "jev"), ("WAIT", "llm")] + [("SCROLL_DOWN", "jev"), ("WAIT", "jev")] * 2
        esc_checked = router.evaluate(
            mode="goal",
            screen=scr,
            chosen_act=ActionType.SCROLL_DOWN,
            conf=0.52,
            hybrid_conf_threshold=0.35,
            action_history=history_checked,
        )
        self.assertFalse(esc_checked.should_escalate)

        # Target-aware single-action repeat: 3 consecutive Jev TAPs on same target_key trigger escalation
        history_same_target = [("TAP", "jev", "瑞幸瑞幸咖啡")] * 3
        esc_same_target = router.evaluate(
            mode="goal",
            screen=scr,
            chosen_act=ActionType.TAP,
            conf=0.70,
            hybrid_conf_threshold=0.35,
            action_history=history_same_target,
        )
        self.assertTrue(esc_same_target.should_escalate)
        self.assertTrue(any("repeat_cycle_check(3x[TAP:瑞幸瑞幸咖啡])" in r for r in esc_same_target.reasons))

        # Different targets in trailing 3 TAPs without an A<->B cycle do NOT trigger false cycle
        history_diff_targets = [("TAP", "jev", "btn1"), ("TAP", "jev", "btn2"), ("TAP", "jev", "btn3")]
        esc_diff_targets = router.evaluate(
            mode="goal",
            screen=scr,
            chosen_act=ActionType.TAP,
            conf=0.70,
            hybrid_conf_threshold=0.35,
            action_history=history_diff_targets,
        )
        self.assertFalse(esc_diff_targets.should_escalate)

    def test_multi_phase_manager_delegates_atomic_subgoal_to_jev_and_checkpoints(self) -> None:
        from harmony_mobile_jev.core.intent import is_multi_phase_goal

        self.assertTrue(is_multi_phase_goal("打开设置，依次查看WLAN和电池，然后打开备忘录"))
        self.assertTrue(is_multi_phase_goal("Open Settings first, then check Battery"))
        self.assertFalse(is_multi_phase_goal("打开设置并进入 WLAN 页面"))
        self.assertFalse(is_multi_phase_goal("从拼多多分享商品到微信"))

        jev_goals_seen: list[str] = []
        llm_hints_seen: list[str] = []
        events: list[dict] = []

        class SpyJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                jev_goals_seen.append(str(state.get("goal", "")))
                return super().system_one(state, questions, **kwargs)

        class ManagerLLM(MockLLMClient):
            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                llm_hints_seen.append(str(kwargs.get("hybrid_hint", "")))
                if self.call_count == 1:
                    # Step 1 (init): tap Settings icon and assign atomic subgoal "点击 WLAN" for Jev
                    return LLMDecision(
                        action="TAP",
                        target_index=1,
                        reasoning="打开设置并交由 Jev 进入 WLAN",
                        memory=["phase1=opened_settings"],
                        subgoal="点击「WLAN」查看当前连接",
                        handoff="jev",
                    )
                # Step 3 (checkpoint after Jev tapped WLAN and landed on WLAN page): extract & finish!
                return LLMDecision(
                    action="DONE",
                    reasoning="已完成 WLAN 检查",
                    memory=["WLAN=HarmonyOS-Office-5G"],
                    handoff="jev",
                )

        agent = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(scenario="compliant"),
            jev_client=SpyJev(),
            llm_client=ManagerLLM(),
            brain="hybrid",
            max_steps=5,
            step_delay_sec=0.0,
            on_event=events.append,
        )
        res = agent.run_goal("打开设置，先查看WLAN名称，然后返回汇总")
        self.assertTrue(res.success)
        self.assertEqual(len(res.steps), 3)
        # Step 1 = LLM manager init, Step 2 = Jev executing atomic subgoal, Step 3 = LLM checkpoint DONE!
        self.assertEqual([s.action.source for s in res.steps], ["llm", "jev", "llm"])
        self.assertEqual(jev_goals_seen, ["点击「WLAN」查看当前连接"])
        self.assertIn("manager_plan(init", llm_hints_seen[0])
        self.assertIn("manager_plan(checkpoint", llm_hints_seen[1])
        self.assertTrue(any(e["type"] == "subgoal" for e in events))

    def test_quoted_button_name_not_treated_as_input_and_redundant_back_subgoal_blocked(self) -> None:
        from harmony_mobile_jev.core.intent import extract_input_text_from_goal
        from harmony_mobile_jev.core.models import Bounds, NormalizedScreen, UIElement
        from harmony_mobile_jev.runtime.goal_runner import _is_redundant_back_subgoal

        # Clicking a quoted button name must NOT trigger false text-input extraction
        self.assertIsNone(extract_input_text_from_goal("在设置首页点击「电池」，查看并记录剩余电量"))
        self.assertEqual(extract_input_text_from_goal("搜索「山地自行车」并对比"), "山地自行车")

        scr = NormalizedScreen(
            elements=[
                UIElement(
                    index=0,
                    node_type="Button",
                    text="",
                    element_id="",
                    description="",
                    bounds=Bounds(40, 160, 200, 280),
                    clickable=True,
                    scrollable=False,
                    editable=False,
                )
            ],
            fingerprint="fp_sub",
            screen_width=1260,
            screen_height=2844,
        )
        # LLM executes BACK or top-left back button while setting subgoal="返回设置首页" -> must be rejected!
        self.assertTrue(_is_redundant_back_subgoal(AgentAction(action=ActionType.BACK), scr, "返回设置首页"))
        self.assertTrue(
            _is_redundant_back_subgoal(AgentAction(action=ActionType.TAP, target_index=0), scr, "点击左上角返回按钮，回到设置首页")
        )
        # Forward next-step subgoal after BACK is valid and preserved
        self.assertFalse(
            _is_redundant_back_subgoal(AgentAction(action=ActionType.BACK), scr, "向下滚动并点击「电池」")
        )

    def test_threshold_free_pre_gate_and_post_gate_invariants(self) -> None:
        from harmony_mobile_jev.cognition.router import EscalationRouter
        from harmony_mobile_jev.core.models import NormalizedScreen

        router = EscalationRouter()
        scr = NormalizedScreen(elements=[], fingerprint="fp_dense", foreground_bundle="com.demo.feed")

        # Pre-Gate: dense screen (>=25 interactive elements) without anchor or text match skips Jev directly
        pre_dense = router.evaluate_pre_gate(
            screen=scr,
            interactive_count=32,
            has_anchor_hit=False,
            has_strong_text_match=False,
        )
        self.assertTrue(pre_dense.should_escalate)
        self.assertIn("high_entropy_no_anchor(interactive=32)", pre_dense.reasons)

        # Same dense screen with strong lexical text match stays with Jev
        pre_matched = router.evaluate_pre_gate(
            screen=scr,
            interactive_count=32,
            has_anchor_hit=False,
            has_strong_text_match=True,
        )
        self.assertFalse(pre_matched.should_escalate)

        # Pre-Gate: nav_subgoal unchanged after Jev TAP triggers immediately
        pre_sub = router.evaluate_pre_gate(
            screen=scr,
            unchanged_streak=1,
            has_nav_subgoal=True,
            prev_was_jev_tap=True,
        )
        self.assertIn("nav_subgoal_unchanged", pre_sub.reasons)

        # Post-Gate: unverified DONE, invalid OPEN_APP, unsafe BACK/HOME escalate regardless of conf
        self.assertIn(
            "unverified_done",
            router.evaluate(mode="goal", screen=scr, chosen_act=ActionType.DONE, conf=0.99, unverified_done=True).reasons,
        )
        self.assertIn(
            "invalid_open_app",
            router.evaluate(mode="goal", screen=scr, chosen_act=ActionType.OPEN_APP, conf=0.99, open_app_invalid=True).reasons,
        )
        self.assertIn(
            "unsafe_escape",
            router.evaluate(mode="goal", screen=scr, chosen_act=ActionType.BACK, conf=0.99, allow_escape=False).reasons,
        )

    def test_ssl_eof_retry_tls12_and_direct_manager_failover_to_jev(self) -> None:
        import json as _json
        import ssl
        import urllib.error
        import urllib.request
        from unittest.mock import patch

        from harmony_mobile_jev.cognition.llm_client import GenerativeLLMClient

        client = GenerativeLLMClient(provider="anthropic", api_key="sk-test", model="MiniMax-M4", base_url="https://api.minimaxi.com/anthropic")
        seen_tls12_flags: list[bool] = []

        class _FakeResp:
            headers: dict[str, str] = {}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self) -> bytes:
                return _json.dumps({"ok": True}).encode("utf-8")

        class _FakeOpener:
            def __init__(self, force_tls12: bool) -> None:
                self.force_tls12 = force_tls12

            def open(self, req, timeout=None):
                seen_tls12_flags.append(self.force_tls12)
                if len(seen_tls12_flags) == 1:
                    raise urllib.error.URLError(ssl.SSLEOFError("[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred"))
                return _FakeResp()

        def _fake_build_ssl(force_tls12: bool = False):
            ctx = ssl.create_default_context()
            ctx._test_force_tls12 = force_tls12  # type: ignore[attr-defined]
            return ctx

        def _fake_build_opener(handler):
            return _FakeOpener(bool(getattr(handler._context, "_test_force_tls12", False)))  # type: ignore[attr-defined]

        with (
            patch.object(client, "_build_ssl_context", side_effect=_fake_build_ssl),
            patch.object(urllib.request, "build_opener", side_effect=_fake_build_opener),
            patch("harmony_mobile_jev.cognition.llm_client.time.sleep"),
        ):
            client._ssl_ctx = _fake_build_ssl(False)
            data, _ = client._post_json("https://api.minimaxi.com/anthropic/v1/messages", {"a": 1}, {})
        self.assertEqual(data, {"ok": True})
        self.assertEqual(seen_tls12_flags, [False, True])

        # Direct Manager Step 1 transient LLM failure gracefully falls back to Jev instead of crashing
        events: list[dict] = []

        class FailingDirectLLM(MockLLMClient):
            use_dynamic_manager = True

            def decide(self, **kwargs) -> LLMDecision:
                raise LLMClientError("transient SSL EOF")

        agent = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(scenario="compliant"),
            jev_client=MockJevClient(),
            llm_client=FailingDirectLLM(),
            brain="hybrid",
            max_steps=4,
            step_delay_sec=0.0,
            on_event=events.append,
        )
        res = agent.run_goal("打开设置，查看WLAN并记录")
        self.assertTrue(any(e["type"] == "llm_direct_failover" for e in events))
        self.assertGreaterEqual(len(res.steps), 1)
        self.assertEqual(res.steps[0].action.source, "jev")

    def test_macro_loop_dense_matrix_and_strict_done_when_gating(self) -> None:
        from harmony_mobile_jev.cognition.router import EscalationRouter, ProgressWatchdog
        from harmony_mobile_jev.core.models import Bounds, NormalizedScreen, UIElement

        # 1. Macro-loop detector catches >=3 non-consecutive revisits to same (page_sig, step_id, goal)
        seq = [
            ("list_sig", 2, "筛选日期"),
            ("modal_sig", 2, "筛选日期"),
            ("scrolled_sig", 2, "筛选日期"),
            ("list_sig", 2, "筛选日期"),
            ("modal_sig", 2, "筛选日期"),
            ("list_sig", 2, "筛选日期"),
        ]
        hit = ProgressWatchdog.detect_macro_loop(seq, min_repeats=3, window=12)
        self.assertEqual(hit, (3, "list_sig"))

        # Multi-step scrolling on same page_sig does NOT falsely count as macro loop
        scroll_seq = [
            ("list_sig", 2, "浏览列表"),
            ("other_sig", 2, "浏览列表"),
            ("list_sig", 2, "浏览列表"),
            ("list_sig", 2, "浏览列表"),
        ]
        self.assertIsNone(ProgressWatchdog.detect_macro_loop(scroll_seq, min_repeats=3, window=12))

        # 2. Dense homogeneous selection matrix (>=10 short numeric/code cells & >=25 interactive) skips Jev
        matrix_els = [
            UIElement(i, "Text", str(i + 1), "", "", Bounds(40 + (i % 7) * 160, 300 + (i // 7) * 120, 180 + (i % 7) * 160, 400 + (i // 7) * 120), True, False, False)
            for i in range(30)
        ]
        matrix_scr = NormalizedScreen(elements=matrix_els, fingerprint="fp_cal", foreground_bundle="com.demo.cal")
        grid_cells = ProgressWatchdog.count_homogeneous_grid_cells(matrix_scr)
        self.assertGreaterEqual(grid_cells, 10)
        pre = EscalationRouter().evaluate_pre_gate(
            screen=matrix_scr,
            interactive_count=30,
            has_strong_text_match=True,
            dense_matrix_cells=grid_cells,
            macro_loop_hit=hit,
        )
        self.assertTrue(any("dense_selection_matrix" in r for r in pre.reasons))
        self.assertTrue(any("macro_loop(3x[list_sig])" in r for r in pre.reasons))

        # Commercial product/hotel list with prices & ratings must NOT trigger dense_selection_matrix
        list_els = [
            UIElement(i, "Text", ["¥389", "4.8分", "500m"][i % 3], "", "", Bounds(40, 300 + i * 60, 400, 350 + i * 60), True, False, False)
            for i in range(30)
        ]
        list_scr = NormalizedScreen(elements=list_els, fingerprint="fp_list", foreground_bundle="com.demo.shop")
        self.assertLess(ProgressWatchdog.count_homogeneous_grid_cells(list_scr), 10)
        from harmony_mobile_jev.runtime.jev_executor import _has_strong_text_match
        self.assertTrue(
            _has_strong_text_match({str(k): f"商品{k}" for k in range(16)}, "向下滑动浏览列表", "", submit_pending=False)
        )

        # 3. Strict done_when gating: dynamic Manager with unmet done_when does NOT expose DONE after 2 steps
        seen_criteria_actions: list[list[str]] = []

        class SlowGridDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.n = 0

            def get_foreground_app(self):
                return ("com.demo.app", "MainAbility")

            def tap(self, x: int, y: int) -> bool:
                self.n += 1
                return True

            def swipe(self, x1: int, y1: int, x2: int, y2: int, duration: int = 300) -> bool:
                self.n += 1
                return True

            def dump_layout(self):
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]", "bundleName": "com.demo.app"},
                    "children": [
                        {"attributes": {"type": "Button", "text": f"选项_{self.n}", "clickable": True, "bounds": "[80,500][400,620]"}, "children": []},
                    ],
                }

        class SubgoalLLM(MockLLMClient):
            use_dynamic_manager = True

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                if self.call_count == 1:
                    return LLMDecision(action="TAP", target_index=0, handoff="jev", subgoal="下滑找到目标选项", done_when="已确认成功", executor_steps=2, reasoning="step1")
                return LLMDecision(action="DONE", step_status="done", reasoning="done")

        class SpyActionJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                seen_criteria_actions.append(list(questions["action"]["criteria"].keys()))
                return JevResponse(model="m", choices={"action": JevChoiceResult("SCROLL_DOWN", {"SCROLL_DOWN": 0.9}, 0.9)}, input_tokens=50)

        agent = HarmonyMobileJevAgent(
            driver=SlowGridDriver(),
            jev_client=SpyActionJev(),
            llm_client=SubgoalLLM(),
            brain="hybrid",
            auto_launch_app=False,
            max_steps=6,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开应用，先选中目标选项再读取结果")
        self.assertTrue(res.success)
        self.assertGreaterEqual(len(seen_criteria_actions), 2)
        for acts in seen_criteria_actions:
            self.assertNotIn("DONE", acts)

    def test_window_level_macro_loop_breaks_across_rephrased_subgoals_and_path_c(self) -> None:
        from harmony_mobile_jev.cognition.router import ProgressWatchdog

        # Rephrased subgoals on step_id=None still trigger macro_loop when revisiting page_sig >= 3x
        rephrased_seq = [
            ("酒店搜索页", None, "设置日期"),
            ("日历弹窗", None, "选下周五"),
            ("酒店搜索页", None, "重开日历改日期"),
            ("日历弹窗", None, "改离店"),
            ("酒店搜索页", None, "确认1晚日期"),
        ]
        self.assertEqual(
            ProgressWatchdog.detect_macro_loop(rephrased_seq, min_repeats=3, window=12),
            (3, "酒店搜索页"),
        )

        # End-to-end Path C (direct LLM lease) receives macro_loop hint & emits event
        events: list[dict] = []
        seen_hints: list[str] = []

        class ToggleModalDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.in_modal = False

            def get_foreground_app(self):
                return ("com.demo.hotel", "MainAbility")

            def tap(self, x: int, y: int) -> bool:
                self.in_modal = not self.in_modal
                return True

            def dump_layout(self):
                title = "弹层选项" if self.in_modal else "酒店首页"
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]", "bundleName": "com.demo.hotel"},
                    "children": [
                        {"attributes": {"type": "Button", "text": title, "clickable": True, "bounds": "[60,300][600,420]"}, "children": []},
                    ],
                }

        class PingPongLLM(MockLLMClient):
            use_dynamic_manager = True

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                hint = str(kwargs.get("hybrid_hint") or "")
                seen_hints.append(hint)
                if "macro_loop(" in hint:
                    return LLMDecision(action="DONE", step_status="done", reasoning="macro loop detected; finish or switch")
                # Alternate Path C -> Jev -> Path C across modal toggle
                return LLMDecision(
                    action="TAP",
                    target_index=0,
                    handoff="jev" if self.call_count % 2 == 1 else "llm",
                    subgoal=f"子目标_v{self.call_count}",
                    executor_steps=1,
                    reasoning="toggle",
                )

        class PingPongJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                return JevResponse(
                    model="m",
                    choices={
                        "action": JevChoiceResult("TAP", {"TAP": 0.9}, 0.9),
                        "target": JevChoiceResult("0", {"0": 0.9}, 0.9),
                    },
                    input_tokens=40,
                )

        agent = HarmonyMobileJevAgent(
            driver=ToggleModalDriver(),
            jev_client=PingPongJev(),
            llm_client=PingPongLLM(),
            brain="hybrid",
            auto_launch_app=False,
            max_steps=10,
            step_delay_sec=0.0,
            on_event=events.append,
        )
        res = agent.run_goal("打开应用，先选条件再完成任务")
        self.assertTrue(res.success)
        self.assertTrue(any(e["type"] == "macro_loop" for e in events))
        self.assertTrue(any("macro_loop(3x[" in h for h in seen_hints))

    def test_jev_first_32_candidates_relaxed_pregate_and_clean_anchor(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from harmony_mobile_jev.cognition.anchor_memory import (
            AnchorMemory,
            compute_page_signature,
            is_usable_page_signature,
        )
        from harmony_mobile_jev.cognition.criteria import (
            build_interactive_criteria,
            select_focused_max_items,
        )
        from harmony_mobile_jev.cognition.output_schema import validate_and_sanitize_decision
        from harmony_mobile_jev.core.models import Bounds, NormalizedScreen, UIElement

        # 1. Jev-First schema omits handoff -> defaults to "jev"
        mgr_dec = validate_and_sanitize_decision(
            {"action": "TAP", "target_index": 0, "reasoning": "plan step 1"},
            mode="goal",
            role="manager",
            has_plan=True,
            valid_indices={0},
        )
        self.assertEqual(mgr_dec["handoff"], "jev")

        # 2. select_focused_max_items & build_interactive_criteria allow up to 32 candidates on dense lists
        list_els = [
            UIElement(i, "Row", f"条目_{i}", f"row_{i}", "", Bounds(40, 220 + (i % 20) * 80, 1000, 280 + (i % 20) * 80), True, False, False)
            for i in range(50)
        ]
        scr50 = NormalizedScreen(elements=list_els, fingerprint="fp_50", foreground_bundle="com.demo.list")
        self.assertEqual(select_focused_max_items(scr50, "查找目标条目"), 32)
        crit32 = build_interactive_criteria(scr50, max_items=32, goal="查找目标条目", compact=True)
        self.assertEqual(len(crit32), 32)

        # 3. AnchorMemory cleans polluted "#" / "View(#)@0x" / comma / paren entries on load
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "anchors.json"
            mem_path.write_text(
                json.dumps(
                    {
                        "com.demo.workflow": [
                            {"bundle": "com.demo.workflow", "page_sig": "#", "element_id": "266", "text_hint": "城市A, 区域B", "success_count": 5, "fail_count": 0},
                            {"bundle": "com.demo.workflow", "page_sig": "View(#)@#x..", "element_id": "View(12)@0x60f4", "text_hint": "店铺(分店C)", "success_count": 5, "fail_count": 0},
                            {"bundle": "com.demo.workflow", "page_sig": "nav_entry|confirm_btn", "intent_terms": ["工作", "流"], "element_id": "nav_entry", "text_hint": "静态入口", "x_pct": 0.13, "y_pct": 0.06, "success_count": 5, "fail_count": 0},
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            am = AnchorMemory(store_path=mem_path, enable_persistence=True)
            self.assertEqual([e.text_hint for e in am._entries.get("com.demo.workflow", [])], ["静态入口"])

            syn_scr = NormalizedScreen(
                elements=[UIElement(0, "Row", "", "View(100)@0x60f4aa11", "", Bounds(0, 0, 500, 100), True, False, False)],
                fingerprint="fp_syn",
                foreground_bundle="com.demo.workflow",
            )
            self.assertFalse(is_usable_page_signature(compute_page_signature(syn_scr)))

        # 4. End-to-end Jev-First: LLM plans ONCE at Step 1; Jev runs directly on a 50-element
        #    regular navigable page (NOT blocked by Pre-Gate) with 32 candidates and finishes across steps!
        seen_target_counts: list[int] = []

        class DenseNavDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.stage = 0

            def get_foreground_app(self):
                return ("com.demo.list", "MainAbility")

            def tap(self, x: int, y: int) -> bool:
                self.stage += 1
                return True

            def dump_layout(self):
                if self.stage == 0:
                    children = [
                        {"attributes": {"type": "Button", "id": "entry_btn", "text": "频道入口", "clickable": True, "bounds": "[40,120][300,200]"}, "children": []},
                    ]
                    for i in range(49):
                        children.append({
                            "attributes": {"type": "Row", "text": f"栏目_{i}", "clickable": True, "bounds": f"[40,{220+i*48}][1000,{260+i*48}]"},
                            "children": [],
                        })
                    return {"attributes": {"type": "root", "bounds": "[0,0][1260,2720]", "bundleName": "com.demo.list"}, "children": children}
                if self.stage == 1:
                    children = [
                        {"attributes": {"type": "Button", "id": "sub_btn", "text": "城市筛选", "clickable": True, "bounds": "[40,120][300,200]"}, "children": []},
                    ]
                    for i in range(49):
                        children.append({
                            "attributes": {"type": "Row", "text": f"候选项_{i}", "clickable": True, "bounds": f"[40,{220+i*48}][1000,{260+i*48}]"},
                            "children": [],
                        })
                    return {"attributes": {"type": "root", "bounds": "[0,0][1260,2720]", "bundleName": "com.demo.list"}, "children": children}
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]", "bundleName": "com.demo.list"},
                    "children": [
                        {"attributes": {"type": "Text", "text": "最终结果页 已完成", "clickable": False, "bounds": "[40,300][600,400]"}, "children": []},
                    ],
                }

        class PlanOnceLLM(MockLLMClient):
            use_dynamic_manager = True

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                if self.call_count == 1:
                    return LLMDecision(
                        action="TAP",
                        target_index=0,
                        handoff="jev",
                        subgoal="点击城市筛选",
                        executor_steps=5,
                        replan=[
                            {"kind": "navigate", "intent": "点击城市筛选"},
                            {"kind": "extract", "intent": "读取最终结果页"},
                        ],
                        reasoning="plan once and hand off to Jev",
                    )
                return LLMDecision(action="DONE", step_status="done", reasoning="最终结果页 已完成")

        class MultiStepJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                self.call_count += 1
                t_crit = questions.get("target", {}).get("criteria", {})
                if t_crit:
                    seen_target_counts.append(len(t_crit))
                if "最终结果页" in str(state.get("screen", "")):
                    return JevResponse(
                        model="m",
                        choices={"action": JevChoiceResult("DONE", {"DONE": 0.9}, 0.9)},
                        input_tokens=50,
                    )
                return JevResponse(
                    model="m",
                    choices={
                        "action": JevChoiceResult("TAP", {"TAP": 0.9}, 0.9),
                        "target": JevChoiceResult("0", {"0": 0.9}, 0.9),
                    },
                    input_tokens=50,
                )

        llm = PlanOnceLLM()
        jev = MultiStepJev()
        agent = HarmonyMobileJevAgent(
            driver=DenseNavDriver(),
            jev_client=jev,
            llm_client=llm,
            brain="hybrid",
            auto_launch_app=False,
            max_steps=8,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开应用，先进入频道筛选城市并查看最终结果")
        self.assertTrue(res.success)
        # Step 1 LLM plan -> Step 2 Jev runs on 50-element page with 32 candidates! -> Step 3 LLM reads & DONE
        self.assertGreaterEqual(jev.call_count, 1)
        self.assertIn(32, seen_target_counts)
        self.assertEqual(llm.call_count, 2)

    def test_short_window_pingpong_dedup_across_index_shift_and_synthetic_ids(self) -> None:
        from harmony_mobile_jev.cognition.router import ProgressWatchdog
        from harmony_mobile_jev.core.models import Bounds, NormalizedScreen, StepTrace, UIElement

        # Replicate S06 -> S07 -> S08 ping-pong:
        # S06 tapped '目标条目' (idx=10, coords=(322,832), View(100)@0xabc)
        # S07 tapped '无效选项' (idx=25, screen unchanged)
        # On S08, '目标条目' shifted to idx=9 with new synthetic View(200)@0xdef -> MUST be excluded!
        s06 = StepTrace(
            step=6,
            timestamp="t6",
            screen_fingerprint="fp_a",
            foreground_bundle="com.demo.app",
            element_count=63,
            action=AgentAction(action=ActionType.TAP, target_index=10, source="jev"),
            executed=True,
            observe_ms=0.0,
            decide_ms=0.0,
            execute_ms=0.0,
        )
        s07 = StepTrace(
            step=7,
            timestamp="t7",
            screen_fingerprint="fp_b",
            foreground_bundle="com.demo.app",
            element_count=62,
            action=AgentAction(action=ActionType.TAP, target_index=25, source="jev"),
            executed=True,
            observe_ms=0.0,
            decide_ms=0.0,
            execute_ms=0.0,
        )
        recent_recs = [
            (6, "jev", "com.demo.app", 63, (322, 832), "目标条目", 10),
            (7, "jev", "com.demo.app", 62, (772, 1699), "无效选项", 25),
        ]
        s08_scr = NormalizedScreen(
            elements=[
                UIElement(9, "Custom", "目标条目", "View(200)@0xdef", "", Bounds(200, 800, 444, 864), True, False, False),
                UIElement(12, "Custom", "其他有效项", "View(201)@0xdef", "", Bounds(200, 920, 444, 984), True, False, False),
                UIElement(25, "Custom", "无效选项", "View(202)@0xdef", "", Bounds(650, 1660, 894, 1738), True, False, False),
            ],
            fingerprint="fp_b",
            foreground_bundle="com.demo.app",
        )
        res = ProgressWatchdog.compute_excluded_targets(
            s08_scr,
            steps=[s06, s07],
            base_excluded={25},
            recent_jev_taps=[(1, "com.demo.app", 10, "View(100)@0xabc", False), (1, "com.demo.app", 25, "View(101)@0xabc", False)],
            last_tapped_key="无效选项",
            last_tapped_coords=(772, 1699),
            need_input_raw=False,
            in_loop_step=False,
            recent_tap_records=recent_recs,
        )
        self.assertIn(9, res.excluded_idxs)
        self.assertIn(25, res.excluded_idxs)
        self.assertNotIn(12, res.excluded_idxs)

        # After an intervening LLM step or TYPE_TEXT, short-window dedup resets cleanly
        s08_llm = StepTrace(
            step=8,
            timestamp="t8",
            screen_fingerprint="fp_b",
            foreground_bundle="com.demo.app",
            element_count=62,
            action=AgentAction(action=ActionType.TYPE_TEXT, target_index=0, text="新词", source="jev"),
            executed=True,
            observe_ms=0.0,
            decide_ms=0.0,
            execute_ms=0.0,
        )
        res_after_type = ProgressWatchdog.compute_excluded_targets(
            s08_scr,
            steps=[s06, s07, s08_llm],
            base_excluded=set(),
            recent_jev_taps=[],
            last_tapped_key="",
            last_tapped_coords=None,
            need_input_raw=False,
            in_loop_step=False,
            recent_tap_records=recent_recs,
        )
        self.assertNotIn(9, res_after_type.excluded_idxs)

    def test_state_change_navigate_not_skipped_by_picker_editable_box(self) -> None:
        from harmony_mobile_jev.cognition.planner import PlanState
        from harmony_mobile_jev.cognition.router import WorkingMemory
        from harmony_mobile_jev.core.models import Bounds, NormalizedScreen, UIElement
        from harmony_mobile_jev.execution.guard import NavigationGuard
        from harmony_mobile_jev.runtime.goal_runner import LoopState, _resolve_active_plan_step

        agent = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(scenario="compliant"),
            jev_client=MockJevClient(),
            llm_client=MockLLMClient(),
        )
        # Picker screen happens to contain a search TextInput alongside option buttons
        picker_scr = NormalizedScreen(
            elements=[
                UIElement(0, "TextInput", "", "picker_search", "输入城市或条件", Bounds(40, 120, 1000, 210), True, False, True),
                UIElement(1, "Button", "目标选项B", "opt_b", "", Bounds(40, 300, 400, 390), True, False, False),
            ],
            fingerprint="fp_picker",
            foreground_bundle="com.demo.app",
        )
        # Case 1: State-changing NAVIGATE ("将条件从A改为B") followed by INPUT MUST NOT be auto-completed!
        st_change = LoopState(
            goal="切换条件并搜索",
            installed_apps=["com.demo.app"],
            expected_app_bundles={"com.demo.app"},
            plan=PlanState.from_raw_plan(
                "切换条件并搜索",
                [
                    {"kind": "navigate", "intent": "将条件从A改为B", "done_when": "已选中B"},
                    {"kind": "input", "intent": "输入关键词", "input_text": "关键词"},
                ],
                planned_by_llm=True,
            ),
            desired_input_text="关键词",
            multi_phase_legacy=False,
            memory=WorkingMemory(),
            lease=SystemTwoLease(),
            nav_guard=NavigationGuard(),
        )
        cur = _resolve_active_plan_step(agent, st_change, 3, picker_scr)
        self.assertIsNotNone(cur)
        self.assertEqual(cur.id, 1)
        self.assertEqual(cur.intent, "将条件从A改为B")

        # Case 2: Explicit input-prep NAVIGATE ("点击搜索栏进入搜索输入页") still auto-advances when TextInput is visible
        st_prep = LoopState(
            goal="搜索关键词",
            installed_apps=["com.demo.app"],
            expected_app_bundles={"com.demo.app"},
            plan=PlanState.from_raw_plan(
                "搜索关键词",
                [
                    {"kind": "navigate", "intent": "打开搜索栏进入输入页"},
                    {"kind": "input", "intent": "输入关键词", "input_text": "关键词"},
                ],
                planned_by_llm=True,
            ),
            desired_input_text="关键词",
            multi_phase_legacy=False,
            memory=WorkingMemory(),
            lease=SystemTwoLease(),
            nav_guard=NavigationGuard(),
        )
        cur_prep = _resolve_active_plan_step(agent, st_prep, 3, picker_scr)
        self.assertIsNotNone(cur_prep)
        self.assertEqual(cur_prep.id, 2)

    def test_cross_app_stage0_plan_and_unvisited_app_done_guard(self) -> None:
        from harmony_mobile_jev.cognition.llm_client import GenerativeLLMClient

        class CrossAppDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.fg = "com.xunmeng.pinduoduo.hos"

            def list_installed_apps(self):
                return ["com.xunmeng.pinduoduo.hos", "com.huawei.hmos.notepad"]

            def get_foreground_app(self):
                return (self.fg, "MainAbility")

            def start_app(self, bundle_name: str, ability_name: str | None = None) -> bool:
                self.fg = bundle_name
                return True

            def dump_layout(self):
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]", "bundleName": self.fg},
                    "children": [
                        {"attributes": {"type": "Button", "text": "搜索" if self.fg == "com.xunmeng.pinduoduo.hos" else "笔记1", "clickable": True, "bounds": "[40,120][400,220]"}, "children": []},
                    ],
                }

        # 1. Cross-app GenerativeLLMClient MUST run Stage-0 plan() upfront before Step 1
        class SpyGenCrossAppLLM(GenerativeLLMClient):
            def __init__(self) -> None:
                super().__init__(provider="openai", api_key="k", model="m")
                self.plan_calls = 0
                self.decide_calls = 0

            def plan(self, *, goal: str, installed_apps=None):
                self.plan_calls += 1
                return (
                    [
                        {"kind": "launch", "intent": "打开拼多多", "target_app": "com.xunmeng.pinduoduo.hos"},
                        {"kind": "launch", "intent": "打开备忘录", "target_app": "com.huawei.hmos.notepad"},
                        {"kind": "extract", "intent": "复制一条备忘录数据", "target_app": "com.huawei.hmos.notepad"},
                        {"kind": "launch", "intent": "回到拼多多", "target_app": "com.xunmeng.pinduoduo.hos"},
                        {"kind": "navigate", "intent": "搜索武汉黄鹤楼", "target_app": "com.xunmeng.pinduoduo.hos"},
                    ],
                    100,
                    50,
                    10.0,
                )

            def decide(self, **kwargs) -> LLMDecision:
                self.decide_calls += 1
                return LLMDecision(action="DONE", step_status="done", step_result="done", reasoning="done")

        class DoneJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                return JevResponse(model="m", choices={"action": JevChoiceResult("DONE", {"DONE": 0.9}, 0.9)}, input_tokens=20)

        drv1 = CrossAppDriver()
        llm1 = SpyGenCrossAppLLM()
        agent1 = HarmonyMobileJevAgent(
            driver=drv1,
            jev_client=DoneJev(),
            llm_client=llm1,
            brain="hybrid",
            auto_launch_app=True,
            max_steps=8,
            step_delay_sec=0.0,
        )
        res1 = agent1.run_goal("打开拼多多，打开备忘录复制一条数据回到拼多多，最后搜索武汉黄鹤楼")
        self.assertTrue(res1.success)
        self.assertEqual(llm1.plan_calls, 1)
        # Step 1 deterministically launches com.huawei.hmos.notepad instead of skipping to search!
        self.assertEqual(res1.steps[0].action.action, ActionType.OPEN_APP)
        self.assertEqual(res1.steps[0].action.bundle_name, "com.huawei.hmos.notepad")

        # 2. Even when dynamic fallback has no PlanState, DONE is blocked if required goal app was never visited
        class HallucinatingDynamicLLM(MockLLMClient):
            use_dynamic_manager = True

            def __init__(self) -> None:
                super().__init__()
                self.seen_bundles: list[str] = []

            def decide(self, *, screen_state, **kwargs) -> LLMDecision:
                self.call_count += 1
                self.seen_bundles.append("notepad" if "笔记1" in screen_state else "pdd")
                return LLMDecision(action="DONE", reasoning="pretend everything done")

        drv2 = CrossAppDriver()
        llm2 = HallucinatingDynamicLLM()
        agent2 = HarmonyMobileJevAgent(
            driver=drv2,
            jev_client=DoneJev(),
            llm_client=llm2,
            brain="hybrid",
            auto_launch_app=True,
            max_steps=5,
            step_delay_sec=0.0,
        )
        res2 = agent2.run_goal("打开拼多多，打开备忘录复制一条数据回到拼多多")
        self.assertTrue(res2.success)
        self.assertEqual(llm2.seen_bundles, ["pdd", "notepad"])
        self.assertEqual(res2.steps[0].action.action, ActionType.OPEN_APP)
        self.assertEqual(res2.steps[0].action.bundle_name, "com.huawei.hmos.notepad")

    def test_navigate_picker_text_binding_search_and_ungrounded_tap_guard(self) -> None:
        # Part 1: NAVIGATE subgoal with text_bindings activates search focus & TYPE_TEXT,
        # then once target appears in body results, Jev taps result instead of re-searching.
        class PickerFlowDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.fg = "com.demo.travel"
                self.stage = "home"
                self.tapped_labels: list[str] = []

            def list_installed_apps(self) -> list[str]:
                return ["com.ohos.sceneboard", "com.demo.travel"]

            def get_foreground_app(self):
                return (self.fg, "MainAbility")

            def tap(self, x: int, y: int) -> None:
                if self.stage == "home" and y == 370:
                    self.tapped_labels.append("昆明")
                    self.stage = "picker_list"
                elif self.stage == "picker_list" and y == 160:
                    self.tapped_labels.append("搜索城市")
                    self.stage = "picker_edit"
                elif self.stage == "picker_list":
                    self.tapped_labels.append("上海")
                elif self.stage == "picker_results" and y == 450:
                    self.tapped_labels.append("东京(结果)")
                    self.stage = "done_city"

            def input_text(self, x: int, y: int, text: str) -> None:
                if self.stage == "picker_edit":
                    self.stage = "picker_results"

            def dump_layout(self):
                if self.stage == "home":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2844]"},
                        "children": [
                            {"attributes": {"type": "Button", "text": "昆明", "clickable": True, "bounds": "[900,320][1150,420]"}, "children": []},
                            {"attributes": {"type": "Button", "text": "查酒店", "clickable": True, "bounds": "[100,600][1100,720]"}, "children": []},
                        ],
                    }
                if self.stage == "picker_list":
                    children = [
                        {"attributes": {"type": "Button", "text": "搜索城市/机场", "clickable": True, "bounds": "[100,120][1160,200]"}, "children": []},
                        {"attributes": {"type": "Button", "text": "上海", "clickable": True, "bounds": "[80,500][300,580]"}, "children": []},
                    ]
                    for idx in range(20):
                        children.append(
                            {"attributes": {"type": "Button", "text": f"热门城市{idx}", "clickable": True, "bounds": f"[80,{620 + idx * 70}][300,{680 + idx * 70}]"}, "children": []}
                        )
                    return {"attributes": {"type": "root", "bounds": "[0,0][1260,2844]"}, "children": children}
                if self.stage == "picker_edit":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2844]"},
                        "children": [
                            {"attributes": {"type": "TextInput", "text": "", "editable": True, "clickable": True, "bounds": "[100,120][1000,200]"}, "children": []},
                        ],
                    }
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2844]"},
                    "children": [
                        {"attributes": {"type": "Button", "text": "搜索城市/机场", "clickable": True, "bounds": "[100,120][1160,200]"}, "children": []},
                        {"attributes": {"type": "Button", "text": "东京 羽田", "clickable": True, "bounds": "[80,410][600,490]"}, "children": []},
                    ],
                }

        class PickerJevProxy(MockJevClient):
            def __init__(self, driver: PickerFlowDriver) -> None:
                super().__init__()
                self.driver = driver

            def system_one(self, state, questions, **kwargs):
                action_opts = questions.get("action", {}).get("criteria", {})
                target_opts = questions.get("target", {}).get("criteria", {})
                if self.driver.stage == "done_city" and "DONE" in action_opts:
                    return JevResponse(model="m", choices={"action": JevChoiceResult("DONE", {"DONE": 0.9}, 0.9)}, input_tokens=50)
                if "DONE" in action_opts and any("东京" in v for v in target_opts.values()):
                    for k, v in target_opts.items():
                        if "东京" in v:
                            return JevResponse(
                                model="m",
                                choices={
                                    "action": JevChoiceResult("TAP", {"TAP": 0.8}, 0.8),
                                    "target": JevChoiceResult(k, {k: 0.8}, 0.8),
                                },
                                input_tokens=50,
                            )
                if "TYPE_TEXT" in action_opts:
                    return JevResponse(
                        model="m",
                        choices={"action": JevChoiceResult("TYPE_TEXT", {"TYPE_TEXT": 0.9}, 0.9)},
                        input_tokens=50,
                    )
                return JevResponse(model="m", choices={"action": JevChoiceResult("BLOCKED", {"BLOCKED": 0.9}, 0.9)}, input_tokens=50)

        class PickerLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [
                        {"kind": "navigate", "intent": "修改目的地为东京", "target_app": "com.demo.travel"},
                        {"kind": "navigate", "intent": "查看结果", "target_app": "com.demo.travel"},
                    ],
                    30,
                    15,
                    5.0,
                )

            def decide(self, *, screen_state="", **kwargs) -> LLMDecision:
                self.call_count += 1
                if self.call_count == 1:
                    return LLMDecision(
                        action="TAP",
                        target_index=0,
                        handoff="jev",
                        subgoal="在城市选择页搜索并选择东京作为目的地",
                        done_when="东京",
                        text_bindings={"目的地": "东京"},
                        reasoning="open picker",
                    )
                if "东京 羽田" in screen_state:
                    return LLMDecision(action="TAP", target_index=1, handoff="jev", reasoning="select tokyo")
                return LLMDecision(action="DONE", reasoning="arrived at Tokyo")

        drv1 = PickerFlowDriver()
        llm1 = PickerLLM()
        agent1 = HarmonyMobileJevAgent(
            driver=drv1,
            jev_client=PickerJevProxy(drv1),
            llm_client=llm1,
            brain="hybrid",
            auto_launch_app=False,
            max_steps=8,
            step_delay_sec=0.0,
        )
        res1 = agent1.run_goal("把目的地改为东京", start_bundle="com.demo.travel")
        self.assertTrue(res1.success)
        self.assertEqual(drv1.tapped_labels, ["昆明", "搜索城市", "东京(结果)"])
        self.assertNotIn("上海", drv1.tapped_labels)

        # Part 2: Without search bar, if Jev tries to blind-tap '上海' when goal wants '东京',
        # Post-Gate intercepts BEFORE clicking device and escalates with ungrounded_delegated_tap.
        class NoSearchPickerDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.stage = "home"
                self.tapped_shanghai = False

            def list_installed_apps(self) -> list[str]:
                return ["com.ohos.sceneboard", "com.demo.travel"]

            def get_foreground_app(self):
                return ("com.demo.travel", "MainAbility")

            def tap(self, x: int, y: int) -> None:
                if self.stage == "home":
                    self.stage = "picker_no_search"
                elif self.stage == "picker_no_search" and y == 540:
                    self.tapped_shanghai = True

            def dump_layout(self):
                if self.stage == "home":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2844]"},
                        "children": [{"attributes": {"type": "Button", "text": "昆明", "clickable": True, "bounds": "[900,320][1150,420]"}, "children": []}],
                    }
                children = [{"attributes": {"type": "Button", "text": "上海", "clickable": True, "bounds": "[80,500][300,580]"}, "children": []}]
                for idx in range(20):
                    children.append({"attributes": {"type": "Button", "text": f"城市_{idx}", "clickable": True, "bounds": f"[80,{620 + idx * 70}][300,{680 + idx * 70}]"}, "children": []})
                return {"attributes": {"type": "root", "bounds": "[0,0][1260,2844]"}, "children": children}

        class BlindTapShanghaiJev(MockJevClient):
            def __init__(self, driver: NoSearchPickerDriver) -> None:
                super().__init__()
                self.driver = driver

            def system_one(self, state, questions, **kwargs):
                if self.driver.stage == "home":
                    return JevResponse(model="m", choices={"action": JevChoiceResult("BLOCKED", {"BLOCKED": 0.9}, 0.9)}, input_tokens=40)
                return JevResponse(
                    model="m",
                    choices={
                        "action": JevChoiceResult("TAP", {"TAP": 0.4}, 0.4),
                        "target": JevChoiceResult("0", {"0": 0.4}, 0.4),
                    },
                    input_tokens=40,
                )

        class SpyEscapeLLM(MockLLMClient):
            def __init__(self) -> None:
                super().__init__()
                self.hints: list[str] = []

            def plan(self, *, goal, installed_apps=None):
                return (
                    [{"kind": "navigate", "intent": "选择目的地为东京", "target_app": "com.demo.travel"}],
                    30,
                    15,
                    5.0,
                )

            def decide(self, *, hybrid_hint="", **kwargs) -> LLMDecision:
                self.call_count += 1
                self.hints.append(hybrid_hint)
                if self.call_count == 1:
                    return LLMDecision(
                        action="TAP",
                        target_index=0,
                        handoff="jev",
                        subgoal="在城市选择页选择东京作为目的地",
                        done_when="东京",
                        text_bindings={"目的地": "东京"},
                        reasoning="open picker",
                    )
                return LLMDecision(action="DONE", reasoning="escalated before blind tap")

        drv2 = NoSearchPickerDriver()
        llm2 = SpyEscapeLLM()
        agent2 = HarmonyMobileJevAgent(
            driver=drv2,
            jev_client=BlindTapShanghaiJev(drv2),
            llm_client=llm2,
            brain="hybrid",
            auto_launch_app=False,
            max_steps=4,
            step_delay_sec=0.0,
        )
        res2 = agent2.run_goal("选择目的地东京", start_bundle="com.demo.travel")
        self.assertTrue(res2.success)
        self.assertFalse(drv2.tapped_shanghai)
        self.assertTrue(any("ungrounded_delegated_tap" in h for h in llm2.hints))


if __name__ == "__main__":
    unittest.main()
