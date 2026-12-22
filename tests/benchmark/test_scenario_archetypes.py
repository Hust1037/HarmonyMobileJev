"""Generalization benchmark suite covering universal mobile agent invariants (offline).

Validates retained architectural invariants:
1. Simple navigation 0-LLM checklist execution (100% Jev)
2. Manager–Jev checklist execution across multi-step navigation
3. Universal Root-Back Protection (NavigationGuard)
4. Step-Budget PlanState & dynamic replacement
5. Calibrated EscalationRouter signals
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
    def test_archetype_1_simple_navigation_runs_zero_llm_via_checklist(self) -> None:
        class SettingsSimpleDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.page = "root"

            def list_installed_apps(self):
                return ["com.huawei.hmos.settings"]

            def get_foreground_app(self):
                return ("com.huawei.hmos.settings", "MainAbility")

            def tap(self, x: int, y: int) -> bool:
                if self.page == "root":
                    self.page = "wlan"
                return True

            def dump_layout(self):
                if self.page == "root":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2844]"},
                        "children": [
                            {"attributes": {"type": "Button", "text": "WLAN", "clickable": True, "bounds": "[60,300][600,400]"}, "children": []},
                        ],
                    }
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2844]"},
                    "children": [
                        {"attributes": {"type": "Text", "text": "蓝牙", "bounds": "[60,200][600,300]"}, "children": []},
                    ],
                }

        class SpyManager(MockLLMClient):
            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                return LLMDecision(action="", request_accomplished=True, reasoning="unexpected")

        class PickWlanJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                return JevResponse(
                    model="mock",
                    choices={"action": JevChoiceResult("TAP", {"TAP": 0.9}, 0.9)},
                    input_tokens=40,
                )

        llm = SpyManager()
        agent = HarmonyMobileJevAgent(
            driver=SettingsSimpleDriver(),
            jev_client=PickWlanJev(),
            llm_client=llm,
            brain="hybrid",
            checklist_mode=True,
            auto_launch_app=True,
            max_steps=5,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开设置进入 蓝牙 页面")
        self.assertTrue(res.success)
        self.assertEqual(llm.call_count, 0)
        self.assertTrue(res.metrics.get("jev_only_success"))

    def test_archetype_2_manager_checklist_drives_multi_step_jev_and_completes(self) -> None:
        class SettingsMultiDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.page = "home"

            def list_installed_apps(self):
                return ["com.huawei.hmos.settings"]

            def get_foreground_app(self):
                return ("com.huawei.hmos.settings", "MainAbility")

            def tap(self, x: int, y: int) -> bool:
                if self.page == "home":
                    self.page = "wlan"
                elif self.page == "wlan":
                    self.page = "detail"
                return True

            def dump_layout(self):
                label = {"home": "WLAN", "wlan": "当前网络", "detail": "HarmonyOS-5G"}[self.page]
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2844]"},
                    "children": [
                        {"attributes": {"type": "Button", "text": label, "clickable": True, "bounds": "[80,300][600,400]"}, "children": []},
                    ],
                }

        class MultiPhaseManager(MockLLMClient):
            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                if self.call_count == 1:
                    return LLMDecision(
                        action="",
                        reasoning="plan",
                        checklist=[
                            {"id": 1, "intent": "点击 WLAN", "tick_rule": {"type": "text_visible", "text": "当前网络"}},
                            {"id": 2, "intent": "点击 当前网络", "tick_rule": {"type": "text_visible", "text": "HarmonyOS-5G"}},
                        ],
                    )
                return LLMDecision(action="", request_accomplished=True, answer="HarmonyOS-5G", reasoning="done")

        class PickSingleJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                return JevResponse(
                    model="mock",
                    choices={"action": JevChoiceResult("TAP", {"TAP": 0.9}, 0.9)},
                    input_tokens=40,
                )

        agent = HarmonyMobileJevAgent(
            driver=SettingsMultiDriver(),
            jev_client=PickSingleJev(),
            llm_client=MultiPhaseManager(),
            brain="hybrid",
            checklist_mode=True,
            auto_launch_app=True,
            max_steps=8,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("在设置中查看 WLAN 详情")
        self.assertTrue(res.success)
        self.assertEqual([s.action.source for s in res.steps], ["jev", "jev"])

    def test_archetype_3_navigation_guard_blocks_root_back_but_allows_subpage_back(self) -> None:
        guard = NavigationGuard()
        expected = {"com.huawei.hmos.settings"}

        root_scr = NormalizedScreen(elements=[], fingerprint="fp_root", foreground_bundle="com.huawei.hmos.settings")
        sub_scr = NormalizedScreen(elements=[], fingerprint="fp_wlan", foreground_bundle="com.huawei.hmos.settings")

        guard.observe(root_scr)
        self.assertTrue(guard.is_at_app_root(root_scr))
        self.assertTrue(
            guard.would_exit_expected_app(AgentAction(action=ActionType.BACK), root_scr, expected_app_bundles=expected)
        )

        guard.record_action(AgentAction(action=ActionType.TAP, target_index=1))
        guard.observe(sub_scr)
        self.assertFalse(guard.is_at_app_root(sub_scr))
        self.assertFalse(
            guard.would_exit_expected_app(AgentAction(action=ActionType.BACK), sub_scr, expected_app_bundles=expected)
        )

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
