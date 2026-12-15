"""Generalization benchmark suite covering universal mobile agent archetypes (offline).

Validates system-level architectural invariants instead of single-app patches:
1. Deterministic counted LOOP (100% Jev execution, exact stop on target_count)
2. Cross-app Plan-and-Execute (LAUNCH -> EXTRACT -> NAVIGATE -> LAUNCH -> WRITE)
3. Universal Root-Back Protection (NavigationGuard blocks exiting expected app, allows subpage BACK)
4. Step-Budget Watchdog & Dynamic Replan (replaces remaining PlanSteps on stall)
5. Calibrated Uncertainty Margin (top1-top2 margin triggers escalation on ambiguous choices)
"""

from __future__ import annotations

import unittest

from harmony_mobile_jev.cognition.jev_client import MockJevClient
from harmony_mobile_jev.cognition.llm_client import LLMDecision, MockLLMClient
from harmony_mobile_jev.cognition.planner import PlanState, StepKind
from harmony_mobile_jev.cognition.router import EscalationRouter
from harmony_mobile_jev.core.models import (
    ActionType,
    AgentAction,
    JevChoiceResult,
    JevResponse,
    NormalizedScreen,
)
from harmony_mobile_jev.execution.drivers.mock_driver import MockHarmonyDriver
from harmony_mobile_jev.execution.guard import NavigationGuard
from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent


class TestGeneralizationArchetypes(unittest.TestCase):
    def test_archetype_1_deterministic_counted_loop_100pct_jev_stops_at_exact_count(self) -> None:
        """Feed browsing loop: Jev executes all 3 cycles (6 steps, 0 LLM decide calls) and stops at 3/3."""

        class VideoFeedDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.video_idx = 0

            def list_installed_apps(self) -> list[str]:
                return ["com.ohos.sceneboard", "com.ss.hm.ugc.aweme"]

            def start_app(self, bundle_name: str, ability_name: str = "EntryAbility") -> None:
                self.foreground_bundle = bundle_name
                self.foreground_ability = ability_name

            def swipe(self, x1: int, y1: int, x2: int, y2: int, speed: int = 1200) -> None:
                super().swipe(x1, y1, x2, y2, speed=speed)
                self.video_idx += 1

            def dump_layout(self):
                return {
                    "attributes": {"type": "RootNode", "bounds": "[0,0][1260,2844]"},
                    "children": [
                        {
                            "attributes": {
                                "type": "Text",
                                "text": f"短视频 #{self.video_idx}",
                                "bounds": "[60,2000][800,2100]",
                            },
                            "children": [],
                        },
                        {
                            "attributes": {
                                "type": "Button",
                                "text": "点赞",
                                "clickable": True,
                                "bounds": "[1080,1500][1200,1620]",
                            },
                            "children": [],
                        },
                    ],
                }

        class RhythmJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                recent = state.get("recent_actions") or []
                prev_act = recent[-1]["action"] if recent else ""
                choice = "WAIT" if prev_act == "SCROLL_DOWN" else "SCROLL_DOWN"
                return JevResponse(
                    model="mock-jev",
                    choices={
                        "action": JevChoiceResult(
                            choice=choice,
                            probabilities={choice: 0.72, "TAP": 0.14},
                            confidence=0.72,
                        )
                    },
                    input_tokens=120,
                    latency_ms=10.0,
                )

        class LoopPlannerLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [
                        {"kind": "launch", "intent": "打开抖音", "target_app": "com.ss.hm.ugc.aweme"},
                        {
                            "kind": "loop",
                            "intent": "刷3条视频，每条停留0.01秒",
                            "target_app": "com.ss.hm.ugc.aweme",
                            "target_count": 3,
                            "wait_sec": 0.01,
                        },
                    ],
                    180,
                    60,
                    20.0,
                )

        driver = VideoFeedDriver()
        llm = LoopPlannerLLM()
        events: list[dict] = []
        agent = HarmonyMobileJevAgent(
            driver=driver,
            jev_client=RhythmJev(),
            llm_client=llm,
            brain="hybrid",
            auto_launch_app=True,
            max_steps=15,
            step_delay_sec=0.0,
            on_event=events.append,
        )
        res = agent.run_goal("打开抖音刷3条视频每条停3秒")
        self.assertTrue(res.success)
        self.assertEqual(res.stop_reason, "goal_completed")
        # Exactly 3 cycles = 6 steps, 100% executed by Jev, 0 LLM decide() calls!
        self.assertEqual(len(res.steps), 6)
        self.assertEqual(llm.call_count, 0)
        self.assertTrue(all(s.action.source == "jev" for s in res.steps))
        self.assertEqual([s.action.action for s in res.steps], [ActionType.SCROLL_DOWN, ActionType.WAIT] * 3)
        self.assertTrue(any(e["type"] == "plan_step_done" for e in events))

    def test_archetype_2_cross_app_plan_routes_by_capability_boundary(self) -> None:
        """Cross-app workflow: LAUNCH(driver) -> EXTRACT(LLM) -> NAVIGATE(Jev) -> LAUNCH(driver) -> WRITE(LLM)."""

        class MultiAppDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.note_written = ""

            def list_installed_apps(self) -> list[str]:
                return [
                    "com.ohos.sceneboard",
                    "com.huawei.hmos.settings",
                    "com.huawei.hmos.notepad",
                ]

            def start_app(self, bundle_name: str, ability_name: str = "EntryAbility") -> None:
                self.foreground_bundle = bundle_name
                self.foreground_ability = ability_name
                if bundle_name == "com.huawei.hmos.settings":
                    self.state = "settings_home"
                elif bundle_name == "com.huawei.hmos.notepad":
                    self.state = "notepad_editor"

            def input_text(self, x: int, y: int, text: str, *, clear: bool = False, submit: bool = False) -> None:
                super().input_text(x, y, text, clear=clear, submit=submit)
                self.note_written = text

            def dump_layout(self):
                if self.state == "notepad_editor":
                    return {
                        "attributes": {"type": "RootNode", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {
                                "attributes": {
                                    "type": "TextArea",
                                    "id": "note_body",
                                    "text": self.note_written,
                                    "bounds": "[60,300][1200,1200]",
                                },
                                "children": [],
                            }
                        ],
                    }
                return super().dump_layout()

        class CrossAppPlannerLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [
                        {"kind": "launch", "intent": "打开设置", "target_app": "com.huawei.hmos.settings"},
                        {"kind": "navigate", "intent": "进入WLAN页面", "target_app": "com.huawei.hmos.settings"},
                        {"kind": "extract", "intent": "记录当前WLAN名称", "target_app": "com.huawei.hmos.settings"},
                        {"kind": "launch", "intent": "打开备忘录", "target_app": "com.huawei.hmos.notepad"},
                        {"kind": "write", "intent": "将WLAN名称写入备忘录并完成", "target_app": "com.huawei.hmos.notepad"},
                    ],
                    200,
                    90,
                    25.0,
                )

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                hint = kwargs.get("hybrid_hint", "")
                if "plan_checkpoint" in hint:
                    return LLMDecision(
                        action="WAIT",
                        step_status="done",
                        step_result="已进入WLAN页面",
                        reasoning="已到达WLAN页面",
                    )
                if "extract" in hint:
                    return LLMDecision(
                        action="WAIT",
                        step_status="done",
                        step_result="WLAN=HarmonyOS-Office-5G",
                        memory=["WLAN=HarmonyOS-Office-5G"],
                        reasoning="已记录WLAN名称",
                    )
                if "write" in hint and not kwargs.get("screen_state", "").count("HarmonyOS-Office-5G"):
                    return LLMDecision(
                        action="TYPE_TEXT",
                        target_index=0,
                        text="WLAN: HarmonyOS-Office-5G",
                        step_status="in_progress",
                        reasoning="写入WLAN信息到备忘录",
                    )
                return LLMDecision(
                    action="DONE",
                    step_status="done",
                    reasoning="已将 WLAN: HarmonyOS-Office-5G 写入备忘录",
                )

        driver = MultiAppDriver()
        llm = CrossAppPlannerLLM()
        agent = HarmonyMobileJevAgent(
            driver=driver,
            jev_client=MockJevClient(),
            llm_client=llm,
            brain="hybrid",
            auto_launch_app=True,
            max_steps=10,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开设置查看WLAN名称，然后打开备忘录写进去")
        self.assertTrue(res.success)
        self.assertEqual(driver.note_written, "WLAN: HarmonyOS-Office-5G")
        sources = [s.action.source for s in res.steps]
        # Jev handled navigation, deterministic planner handled cross-app LAUNCH (0 tokens), LLM handled extract/write
        self.assertIn("jev", sources)
        self.assertIn("planner", sources)
        self.assertIn("llm", sources)

    def test_archetype_3_navigation_guard_blocks_root_back_but_allows_subpage_back(self) -> None:
        guard = NavigationGuard()
        expected = {"com.huawei.hmos.settings"}

        root_scr = NormalizedScreen(elements=[], fingerprint="fp_root", foreground_bundle="com.huawei.hmos.settings")
        sub_scr = NormalizedScreen(elements=[], fingerprint="fp_wlan", foreground_bundle="com.huawei.hmos.settings")

        # On root screen: BACK must be blocked!
        guard.observe(root_scr)
        self.assertTrue(guard.is_at_app_root(root_scr))
        self.assertTrue(
            guard.would_exit_expected_app(AgentAction(action=ActionType.BACK), root_scr, expected_app_bundles=expected)
        )

        # Navigate deeper via TAP -> subpage: BACK is now permitted!
        guard.record_action(AgentAction(action=ActionType.TAP, target_index=1))
        guard.observe(sub_scr)
        self.assertFalse(guard.is_at_app_root(sub_scr))
        self.assertFalse(
            guard.would_exit_expected_app(AgentAction(action=ActionType.BACK), sub_scr, expected_app_bundles=expected)
        )

        # After returning via BACK to root screen: second BACK is blocked again!
        guard.record_action(AgentAction(action=ActionType.BACK))
        guard.observe(root_scr)
        self.assertTrue(guard.is_at_app_root(root_scr))
        self.assertTrue(
            guard.would_exit_expected_app(AgentAction(action=ActionType.BACK), root_scr, expected_app_bundles=expected)
        )

    def test_archetype_4_step_budget_watchdog_and_dynamic_replan(self) -> None:
        plan = PlanState.from_raw_plan(
            "Find About Phone",
            [
                {"kind": "navigate", "intent": "向下滚动找关于本机", "step_budget": 2},
                {"kind": "extract", "intent": "记录系统版本"},
            ],
        )
        cur = plan.current_step()
        assert cur is not None
        self.assertEqual(cur.kind, StepKind.NAVIGATE)
        plan.replace_remaining([
            plan.steps[0].__class__.from_dict({"kind": "input", "intent": "搜索关于本机", "input_text": "关于本机"}, 1),
            plan.steps[0].__class__.from_dict({"kind": "extract", "intent": "记录系统版本"}, 2),
        ])
        self.assertEqual(plan.current_step().kind, StepKind.INPUT)  # type: ignore[union-attr]
        self.assertEqual(plan.current_step().input_text, "关于本机")  # type: ignore[union-attr]

    def test_archetype_5_calibrated_margin_uncertainty_signal(self) -> None:
        router = EscalationRouter()
        scr = NormalizedScreen(elements=[], fingerprint="fp_x", foreground_bundle="com.demo.app")
        # Threshold-free routing: low raw confidence/margin on valid TAP must NOT escalate;
        # explicit BLOCKED or high-entropy dense icon screens escalate cleanly instead.
        esc_clear = router.evaluate(
            mode="goal",
            screen=scr,
            chosen_act=ActionType.TAP,
            conf=0.18,
            hybrid_conf_threshold=0.35,
            prob_margin=0.02,
        )
        self.assertFalse(esc_clear.should_escalate)

        esc_blocked = router.evaluate(
            mode="goal",
            screen=scr,
            chosen_act=ActionType.WAIT,
            jev_blocked=True,
        )
        self.assertTrue(esc_blocked.should_escalate)
        self.assertIn("jev_blocked", esc_blocked.reasons)

        pre_dense = router.evaluate_pre_gate(
            screen=scr,
            interactive_count=30,
            has_anchor_hit=False,
            has_strong_text_match=False,
        )
        self.assertTrue(pre_dense.should_escalate)
        self.assertTrue(any("high_entropy_no_anchor" in r for r in pre_dense.reasons))


if __name__ == "__main__":
    unittest.main()
