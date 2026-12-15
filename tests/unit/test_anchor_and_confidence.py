"""Unit tests for Jev confidence decoupling, prompt enrichment, and multi-turn delegation."""

from __future__ import annotations

import unittest

from harmony_mobile_jev.cognition.criteria import build_interactive_criteria, select_focused_max_items
from harmony_mobile_jev.cognition.jev_client import MockJevClient
from harmony_mobile_jev.cognition.llm_client import LLMDecision, MockLLMClient
from harmony_mobile_jev.cognition.router import EscalationRouter
from harmony_mobile_jev.core.models import (
    ActionType,
    Bounds,
    JevChoiceResult,
    JevResponse,
    NormalizedScreen,
    UIElement,
)
from harmony_mobile_jev.execution.drivers.mock_driver import MockHarmonyDriver
from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent


class TestAnchorAndConfidence(unittest.TestCase):
    def test_semantic_icon_labels_and_status_header_in_jev_state(self) -> None:
        elements = [
            UIElement(0, "Row", "北京 12.14-12.15", "top_city_date", "", Bounds(40, 120, 600, 210), True, False, False),
            UIElement(1, "Image", "", "iv_calendar_picker", "", Bounds(620, 120, 720, 210), True, False, False),
            UIElement(2, "Text", "全季酒店结果页", "", "", Bounds(40, 320, 600, 400), False, False, False),
        ]
        scr = NormalizedScreen(
            elements=elements,
            fingerprint="fp_meituan_res",
            foreground_bundle="com.sankuai.hmeituan",
        )
        self.assertEqual(elements[1].to_jev_label(), "icon(calendar)")
        state_str = scr.to_jev_state(max_elements=6, exclude_indices={0, 1})
        self.assertIn("Status: 北京 12.14-12.15", state_str)
        self.assertIn("[2] 全季酒店结果页", state_str)

    def test_decoupled_confidence_allows_diluted_16way_target_with_clear_margin(self) -> None:
        router = EscalationRouter()
        scr = NormalizedScreen(elements=[], fingerprint="fp_16", foreground_bundle="com.sankuai.hmeituan")

        # Threshold-free Post-Gate ignores diluted confidence/margin when target is valid
        esc_ok = router.evaluate(
            mode="goal",
            screen=scr,
            chosen_act=ActionType.TAP,
            conf=0.15,
            hybrid_conf_threshold=0.35,
            target_conf=0.12,
            target_margin=0.01,
            target_count=16,
        )
        self.assertFalse(esc_ok.should_escalate)

        # Invalid/dead-end target or dense unlabeled high-entropy screen escalates without thresholds
        esc_invalid = router.evaluate(
            mode="goal",
            screen=scr,
            chosen_act=ActionType.TAP,
            target_invalid=True,
        )
        self.assertTrue(esc_invalid.should_escalate)
        self.assertIn("invalid_target", esc_invalid.reasons)

        pre_high_entropy = router.evaluate_pre_gate(
            screen=scr,
            interactive_count=28,
            has_anchor_hit=False,
            has_strong_text_match=False,
        )
        self.assertTrue(pre_high_entropy.should_escalate)
        self.assertTrue(any("high_entropy_no_anchor" in r for r in pre_high_entropy.reasons))

    def test_focused_pruning_and_prompt_enrichment_on_overlay(self) -> None:
        captured: list[dict] = []

        class SpyJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                captured.append({"state": state, "questions": questions})
                return JevResponse(
                    model="mock",
                    choices={
                        "action": JevChoiceResult("DONE", {"DONE": 0.92, "TAP": 0.05}, 0.92),
                    },
                    input_tokens=100,
                )

        class OverlayDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")

            def list_installed_apps(self):
                return ["com.sankuai.hmeituan"]

            def get_foreground_app(self):
                return ("com.sankuai.hmeituan", "EntryAbility")

            def dump_layout(self):
                children = [
                    {"attributes": {"type": "Button", "id": "hotel_entry", "text": "酒店/旅行", "clickable": True, "bounds": "[60,260][300,360]"}, "children": []},
                    {"attributes": {"type": "Text", "text": "剪贴板粘贴建议", "clickable": False, "bounds": "[60,420][400,480]"}, "children": []},
                ]
                for i in range(10):
                    children.append({
                        "attributes": {"type": "Row", "text": f"推荐门店_{i}", "clickable": True, "bounds": f"[60,{520+i*120}][1160,{620+i*120}]"},
                        "children": [],
                    })
                return {"attributes": {"type": "root", "bounds": "[0,0][1260,2720]"}, "children": children}

        driver = OverlayDriver()
        scr = NormalizedScreen(
            elements=[
                UIElement(0, "Button", "酒店/旅行", "hotel_entry", "", Bounds(60, 260, 300, 360), True, False, False),
            ],
            fingerprint="fp_0",
            foreground_bundle="com.sankuai.hmeituan",
        )
        self.assertEqual(select_focused_max_items(scr, "进入酒店"), 1)

        agent = HarmonyMobileJevAgent(
            driver=driver,
            jev_client=SpyJev(),
            llm_client=MockLLMClient(),
            brain="jev",
            max_steps=2,
            step_delay_sec=0.0,
        )
        agent.run_goal("进入酒店频道")
        self.assertGreaterEqual(len(captured), 1)
        q0 = captured[0]["questions"]
        self.assertEqual(q0["action"]["criteria"]["BACK"], "Back (close popup/keyboard)")

    def test_extract_delegates_multi_turn(self) -> None:
        class JitterAndMultiStepDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.tick = 0
                self.stage = 0

            def list_installed_apps(self):
                return ["com.demo.app"]

            def get_foreground_app(self):
                return ("com.demo.app", "MainAbility")

            def tap(self, x: int, y: int) -> bool:
                if self.stage == 0 and y > 400:
                    self.stage = 1
                elif self.stage == 1 and y > 400:
                    self.stage = 2
                return True

            def dump_layout(self):
                self.tick += 1
                if self.stage == 0:
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {"attributes": {"type": "Row", "id": "top_bar", "text": "静态顶栏", "clickable": True, "bounds": "[40,120][900,210]"}, "children": []},
                            {"attributes": {"type": "Button", "id": "step1_btn", "text": "进入子列表", "clickable": True, "bounds": "[40,500][600,620]"}, "children": []},
                            {"attributes": {"type": "Text", "text": f"动态广告_{self.tick}", "clickable": False, "bounds": "[40,900][600,1000]"}, "children": []},
                        ],
                    }
                if self.stage == 1:
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {"attributes": {"type": "Text", "text": "子列表页", "clickable": False, "bounds": "[40,120][600,210]"}, "children": []},
                            {"attributes": {"type": "Button", "id": "step2_btn", "text": "打开最终页", "clickable": True, "bounds": "[40,500][600,620]"}, "children": []},
                        ],
                    }
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {"attributes": {"type": "Text", "text": "最终结果: 99元", "clickable": False, "bounds": "[40,300][800,420]"}, "children": []},
                    ],
                }

        class ExtractPlanLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [{"kind": "extract", "intent": "进入最终页并提取价格", "target_app": "com.demo.app", "step_budget": 6}],
                    100,
                    30,
                    10.0,
                )

            def decide(self, *, mode, goal, screen_state, recent_actions, **kwargs):
                self.call_count += 1
                if "最终结果: 99元" in screen_state:
                    return LLMDecision(action="DONE", step_status="done", step_result="99元", reasoning="提取完成")
                if self.call_count == 1:
                    return LLMDecision(
                        action="TAP",
                        target_index=0,
                        handoff="jev",
                        subgoal="先进入子列表再打开最终页",
                        executor_steps=3,
                        reasoning="尝试点击并委派Jev继续导航",
                    )
                return LLMDecision(action="TAP", target_index=1, handoff="jev", subgoal="打开最终页", executor_steps=2)

        class MultiTurnNavJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                act_c = questions.get("action", {}).get("criteria", {})
                tgt_c = questions.get("target", {}).get("criteria", {})
                if "最终结果" in state.get("screen", "") and "DONE" in act_c:
                    return JevResponse("mock", {"action": JevChoiceResult("DONE", {"DONE": 0.95}, 0.95)}, input_tokens=50)
                for k, v in tgt_c.items():
                    if "进入子列表" in v or "打开最终页" in v:
                        return JevResponse(
                            "mock",
                            {
                                "action": JevChoiceResult("TAP", {"TAP": 0.92}, 0.92),
                                "target": JevChoiceResult(k, {k: 0.90}, 0.90),
                            },
                            input_tokens=50,
                        )
                return super().system_one(state, questions, **kwargs)

        drv = JitterAndMultiStepDriver()
        llm = ExtractPlanLLM()
        agent = HarmonyMobileJevAgent(
            driver=drv,
            jev_client=MultiTurnNavJev(),
            llm_client=llm,
            brain="hybrid",
            max_steps=8,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("进入最终页并提取价格")
        self.assertTrue(res.success)
        # Jev ran consecutive multi-turn navigation inside EXTRACT and handed back to LLM once on final page
        self.assertEqual([s.action.source for s in res.steps], ["llm", "jev", "jev", "llm"])
        self.assertEqual(llm.call_count, 2)

    def test_positional_row_slot_tags_and_far_right_bottom_icon_survival(self) -> None:
        elements = [
            UIElement(i, "Button", f"商品卡{i}", "", "", Bounds(60, 400 + i * 80, 1100, 460 + i * 80), True, False, False)
            for i in range(18)
        ]
        # Top-right standalone unnamed icon + 4 unnamed bottom-nav icons
        elements.append(UIElement(18, "Image", "", "", "", Bounds(1120, 140, 1210, 220), True, False, False))
        for k, left in enumerate((40, 340, 640, 940)):
            elements.append(
                UIElement(19 + k, "Column", "", "", "", Bounds(left, 2500, left + 260, 2660), True, False, False)
            )
        scr = NormalizedScreen(
            elements=elements,
            fingerprint="fp_dense_icons",
            foreground_bundle="com.wudaokou.hippo_hmos",
        )
        crit = build_interactive_criteria(scr, max_items=12, goal="进入我的完成登录")
        # Far-right unnamed bottom icon [22] and far-left [19] must survive pruning with distinct slots
        self.assertIn("22", crit)
        self.assertIn("19", crit)
        self.assertIn("[nav 4/4R]", crit["22"])
        self.assertIn("[nav 1/4L]", crit["19"])
        self.assertNotEqual(crit["19"], crit["22"])
        # Standalone unnamed top-right icon gets spatial % anchor
        self.assertIn("@92%,7%", scr.element_zone_tag(elements[18], compact_for_jev=True))
        # LLM prompt state also gets horizontal x% + slot for unnamed icons
        prompt_state = scr.to_prompt_state(max_elements=30)
        self.assertIn("nav(4/4R)", prompt_state)
        self.assertIn("@92%,7%", prompt_state)

    def test_head_mid_tail_prompt_state(self) -> None:
        # Head + Mid + Tail sampling preserves footer action buttons even on 80-element screens
        els = [
            UIElement(i, "Row", f"列表项_{i}", "", "", Bounds(40, 200 + (i % 20) * 90, 1200, 270 + (i % 20) * 90), True, False, False)
            for i in range(78)
        ] + [
            UIElement(78, "Text", "共1晚 ¥389", "", "", Bounds(60, 2500, 500, 2600), False, False, False),
            UIElement(79, "Button", "确定筛选", "btn_confirm", "", Bounds(800, 2480, 1180, 2620), True, False, False),
        ]
        scr = NormalizedScreen(elements=els, fingerprint="fp_80", foreground_bundle="com.demo.app")
        prompt_state = scr.to_prompt_state(max_elements=45)
        self.assertIn("[0] Row", prompt_state)
        self.assertIn("[79] Button(click)", prompt_state)
        self.assertIn("确定筛选", prompt_state)
        self.assertIn("共1晚 ¥389", prompt_state)


if __name__ == "__main__":
    unittest.main()
