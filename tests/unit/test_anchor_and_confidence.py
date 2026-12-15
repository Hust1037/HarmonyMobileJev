"""Unit tests for Jev confidence decoupling, prompt enrichment, and persistent AnchorMemory."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from harmony_mobile_jev.cognition.anchor_memory import AnchorMemory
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

        # If AnchorMemory hits on that same 28-element screen, Jev runs without LLM!
        pre_anchored = router.evaluate_pre_gate(
            screen=scr,
            interactive_count=28,
            has_anchor_hit=True,
            has_strong_text_match=False,
        )
        self.assertFalse(pre_anchored.should_escalate)

    def test_focused_pruning_and_prompt_enrichment_on_anchor_and_overlay(self) -> None:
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

        with tempfile.TemporaryDirectory() as tmpdir:
            mem_path = Path(tmpdir) / "anchors.json"
            driver = OverlayDriver()
            scr = NormalizedScreen(
                elements=[
                    UIElement(0, "Button", "酒店/旅行", "hotel_entry", "", Bounds(60, 260, 300, 360), True, False, False),
                ],
                fingerprint="fp_0",
                foreground_bundle="com.sankuai.hmeituan",
            )
            am = AnchorMemory(store_path=mem_path, enable_persistence=True)
            am.record_outcome(screen=scr, intent="进入酒店频道", element=scr.elements[0], succeeded=True)
            self.assertEqual(
                select_focused_max_items(scr, "进入酒店", anchor_indices={0}),
                1,
            )

            agent = HarmonyMobileJevAgent(
                driver=driver,
                jev_client=SpyJev(),
                llm_client=MockLLMClient(),
                brain="jev",
                max_steps=2,
                step_delay_sec=0.0,
                anchor_memory_path=mem_path,
            )
            agent.run_goal("进入酒店频道")
            self.assertGreaterEqual(len(captured), 1)
            q0 = captured[0]["questions"]
            self.assertEqual(q0["action"]["criteria"]["BACK"], "Back (close popup/keyboard)")
            self.assertIn("[prefer anchor]", q0["target"]["instructions"])
            self.assertLessEqual(len(q0["target"]["criteria"]), 6)
            self.assertIn("[anchor]", q0["target"]["criteria"]["0"])

    def test_persistent_anchor_shortcut_bypasses_step1_llm_and_self_heals(self) -> None:
        class MeituanEntryDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.page = "home"

            def list_installed_apps(self):
                return ["com.sankuai.hmeituan"]

            def get_foreground_app(self):
                return ("com.sankuai.hmeituan", "EntryAbility")

            def tap(self, x: int, y: int) -> bool:
                if self.page == "home" and 50 <= x <= 320 and 240 <= y <= 380:
                    self.page = "hotel"
                return True

            def dump_layout(self):
                if self.page == "home":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {"attributes": {"type": "Row", "id": "hotel_tab", "text": "酒店/旅行", "clickable": True, "bounds": "[60,250][310,370]"}, "children": []},
                            {"attributes": {"type": "Row", "id": "food_tab", "text": "美食外卖", "clickable": True, "bounds": "[340,250][590,370]"}, "children": []},
                        ],
                    }
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {"attributes": {"type": "Text", "text": "南京全季酒店 ¥380", "clickable": False, "bounds": "[60,360][900,480]"}, "children": []},
                    ],
                }

        class ScriptedLLM(MockLLMClient):
            def __init__(self) -> None:
                super().__init__()
                self.seen_pages: list[str] = []

            def decide(self, *, mode, goal, screen_state, recent_actions, **kwargs):
                self.call_count += 1
                if "南京全季酒店" in screen_state:
                    self.seen_pages.append("hotel")
                    return LLMDecision(action="DONE", step_status="done", reasoning="已展示南京全季酒店结果")
                self.seen_pages.append("home")
                return LLMDecision(
                    action="TAP",
                    target_index=0,
                    subgoal="点击酒店/旅行",
                    replan=[{"kind": "navigate", "intent": "点击酒店/旅行"}, {"kind": "extract", "intent": "读取全季酒店"}],
                )

        with tempfile.TemporaryDirectory() as tmpdir:
            mem_path = Path(tmpdir) / "anchor_memory.json"
            # Runs 1..3: learn & persist the verified entry anchor across runs
            for _ in range(3):
                drv = MeituanEntryDriver()
                llm = ScriptedLLM()
                agent = HarmonyMobileJevAgent(
                    driver=drv,
                    jev_client=MockJevClient(),
                    llm_client=llm,
                    brain="hybrid",
                    max_steps=5,
                    step_delay_sec=0.0,
                    anchor_memory_path=mem_path,
                )
                res = agent.run_goal("打开美团查看下周五南京全季酒店")
                self.assertTrue(res.success)

            # Run 4 (fresh agent loading from disk): Step 1 skips LLM & Jev via AnchorMemory shortcut!
            drv4 = MeituanEntryDriver()
            llm4 = ScriptedLLM()
            jev4 = MockJevClient()
            agent4 = HarmonyMobileJevAgent(
                driver=drv4,
                jev_client=jev4,
                llm_client=llm4,
                brain="hybrid",
                max_steps=5,
                step_delay_sec=0.0,
                anchor_memory_path=mem_path,
            )
            res4 = agent4.run_goal("打开美团查看下周五南京全季酒店")
            self.assertTrue(res4.success)
            self.assertEqual(res4.steps[0].action.source, "anchor")
            self.assertEqual(res4.steps[0].action.target_index, 0)
            self.assertEqual(jev4.call_count, 0)
            self.assertEqual(llm4.seen_pages, ["hotel"])

            # Self-healing: if anchor click fails to transition screen, fail_count disables direct_shortcut
            stale_scr = NormalizedScreen(
                elements=[
                    UIElement(0, "Row", "酒店/旅行", "hotel_tab", "", Bounds(60, 250, 310, 370), True, False, False),
                    UIElement(1, "Row", "美食外卖", "food_tab", "", Bounds(340, 250, 590, 370), True, False, False),
                ],
                fingerprint="fp_home",
                foreground_bundle="com.sankuai.hmeituan",
            )
            agent4.anchor_memory.record_outcome(
                screen=stale_scr,
                intent="打开美团查看下周五南京全季酒店",
                element=stale_scr.elements[0],
                succeeded=False,
            )
            matches_after = agent4.anchor_memory.match_screen(
                stale_scr, intent="打开美团查看下周五南京全季酒店"
            )
            self.assertFalse(any(m.direct_shortcut for m in matches_after))

    def test_anchor_ignores_same_page_sig_jitter_and_extract_delegates_multi_turn(self) -> None:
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
                # Stage 0 -> 1 -> 2 when tapping nav buttons; tapping 0 at stage 0 stays on stage 0 with feed jitter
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
                    # First tap stays on stage 0 (same page_sig despite feed jitter) -> must NOT learn top_bar anchor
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

        with tempfile.TemporaryDirectory() as tmpdir:
            mem_path = Path(tmpdir) / "anchors.json"
            drv = JitterAndMultiStepDriver()
            llm = ExtractPlanLLM()
            agent = HarmonyMobileJevAgent(
                driver=drv,
                jev_client=MultiTurnNavJev(),
                llm_client=llm,
                brain="hybrid",
                max_steps=8,
                step_delay_sec=0.0,
                anchor_memory_path=mem_path,
            )
            res = agent.run_goal("进入最终页并提取价格")
            self.assertTrue(res.success)
            # Jev ran consecutive multi-turn navigation inside EXTRACT and handed back to LLM once on final page
            self.assertEqual([s.action.source for s in res.steps], ["llm", "jev", "jev", "llm"])
            self.assertEqual(llm.call_count, 2)
            # Step 1 tapped top_bar without structural page transition -> top_bar must NOT be memorized
            stage0_scr = NormalizedScreen(
                elements=[
                    UIElement(0, "Row", "静态顶栏", "top_bar", "", Bounds(40, 120, 900, 210), True, False, False),
                    UIElement(1, "Button", "进入子列表", "step1_btn", "", Bounds(40, 500, 600, 620), True, False, False),
                ],
                fingerprint="fp_s0",
                foreground_bundle="com.demo.app",
            )
            self.assertEqual(agent.anchor_memory.match_screen(stage0_scr, intent="静态顶栏"), [])

    def test_positional_row_slot_tags_and_far_right_bottom_icon_survival(self) -> None:
        from harmony_mobile_jev.cognition.criteria import build_interactive_criteria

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

    def test_head_mid_tail_prompt_state_and_static_only_anchor_memory(self) -> None:
        # 1. Head + Mid + Tail sampling preserves footer action buttons even on 80-element screens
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

        # 2. Static-only AnchorMemory refuses dynamic dates/prices/counters even with an element_id
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "anchor.json"
            mem_path.write_text(
                '{"com.demo.app": [{"bundle": "com.demo.app", "page_sig": "顶部", "element_id": "date_bar", "text_hint": "12.25 住 2晚", "success_count": 5, "fail_count": 0}]}',
                encoding="utf-8",
            )
            am = AnchorMemory(store_path=mem_path, enable_persistence=True)
            dyn_el = UIElement(0, "Row", "12.25 住 2晚", "date_bar", "", Bounds(40, 200, 1100, 320), True, False, False)
            price_el = UIElement(1, "Button", "¥389 起", "price_btn", "", Bounds(40, 340, 1100, 460), True, False, False)
            static_el = UIElement(2, "Button", "酒店/旅行", "hotel_tab", "", Bounds(40, 480, 400, 600), True, False, False)
            test_scr = NormalizedScreen(elements=[dyn_el, price_el, static_el], fingerprint="fp_t", foreground_bundle="com.demo.app")
            am.record_outcome(screen=test_scr, intent="选12月25日日期", element=dyn_el, succeeded=True)
            am.record_outcome(screen=test_scr, intent="查看价格", element=price_el, succeeded=True)
            am.record_outcome(screen=test_scr, intent="进入酒店频道", element=static_el, succeeded=True)
            self.assertEqual(am.match_screen(test_scr, intent="12.25 住 2晚"), [])
            self.assertEqual(am.match_screen(test_scr, intent="查看价格"), [])
            self.assertEqual(len(am.match_screen(test_scr, intent="进入酒店频道")), 1)


if __name__ == "__main__":
    unittest.main()
