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
                            "action": JevChoiceResult(choice="SCROLL_DOWN", probabilities={"SCROLL_DOWN": 0.2}, confidence=0.2),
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
                return JevResponse(
                    model="mock",
                    choices={
                        "action": JevChoiceResult(choice="DONE", probabilities={"DONE": 0.25}, confidence=0.25),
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
            max_steps=3,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开设置")
        self.assertTrue(res.success)
        self.assertEqual(len(res.steps), 2)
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


if __name__ == "__main__":
    unittest.main()
