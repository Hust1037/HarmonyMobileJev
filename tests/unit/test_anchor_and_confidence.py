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

    def test_calibrated_dense_ui_confidence_gate_uses_margin_not_only_top1(self) -> None:
        from harmony_mobile_jev.runtime.executor_backends import JevBackend
        from harmony_mobile_jev.runtime.jev_ranking import evaluate_jev_confidence_gate
        from harmony_mobile_jev.runtime.run_state import RunState

        dense_el = UIElement(0, "Row", "热卖商品", "item_0", "", Bounds(40, 400, 600, 560), True, False, False)
        unnamed_el = UIElement(1, "Image", "", "icon_btn", "", Bounds(900, 120, 980, 200), True, False, False)

        # 1. Dense N=36 diluted Top-1 (0.22 < 0.35) WITH clear Top-2 lead (0.18) must pass
        reason_clear, _, margin_clear = evaluate_jev_confidence_gate(
            chosen_act="TAP",
            act_conf=0.80,
            action_probs={"TAP": 0.80, "BACK": 0.12},
            target_conf=0.22,
            target_probs={"0": 0.22, "1": 0.04, "2": 0.03},
            target_count=36,
            picked_element=dense_el,
            dense_grid_cells=0,
            base_thresh=0.35,
        )
        self.assertIsNone(reason_clear)
        self.assertAlmostEqual(margin_clear or 0.0, 0.18, places=4)

        # 2. Dense N=36 near-uniform noise (Step 13 style: conf=0.0521) must abstain low_confidence
        reason_noise, _, _ = evaluate_jev_confidence_gate(
            chosen_act="TAP",
            act_conf=0.80,
            action_probs={"TAP": 0.80, "BACK": 0.10},
            target_conf=0.0521,
            target_probs={"0": 0.0521, "1": 0.049, "2": 0.045},
            target_count=36,
            picked_element=dense_el,
            dense_grid_cells=0,
            base_thresh=0.35,
        )
        self.assertEqual(reason_noise, "low_confidence")

        # 3. Dense N=40 Top-1/Top-2 tie (0.24 vs 0.21) must abstain ambiguous_target
        reason_tie, _, _ = evaluate_jev_confidence_gate(
            chosen_act="TAP",
            act_conf=0.75,
            action_probs={"TAP": 0.75, "BACK": 0.15},
            target_conf=0.24,
            target_probs={"0": 0.24, "1": 0.21, "2": 0.08},
            target_count=40,
            picked_element=dense_el,
            dense_grid_cells=0,
            base_thresh=0.35,
        )
        self.assertEqual(reason_tie, "ambiguous_target")

        # 4. Dense unnamed icon mid-confidence tie (0.42 vs 0.38) must abstain ambiguous_target
        reason_icon_tie, _, _ = evaluate_jev_confidence_gate(
            chosen_act="TAP",
            act_conf=0.80,
            action_probs={"TAP": 0.80, "BACK": 0.10},
            target_conf=0.42,
            target_probs={"1": 0.42, "2": 0.38},
            target_count=24,
            picked_element=unnamed_el,
            dense_grid_cells=12,
            base_thresh=0.35,
        )
        self.assertEqual(reason_icon_tie, "ambiguous_target")

        # 5. Sparse N=5 low confidence (Step 3 style: 0.288) must abstain low_confidence
        reason_sparse, _, _ = evaluate_jev_confidence_gate(
            chosen_act="TAP",
            act_conf=0.70,
            action_probs={"TAP": 0.70, "BACK": 0.20},
            target_conf=0.288,
            target_probs={"0": 0.288, "1": 0.25},
            target_count=5,
            picked_element=dense_el,
            dense_grid_cells=0,
            base_thresh=0.35,
        )
        self.assertEqual(reason_sparse, "low_confidence")

        # 6. End-to-end JevBackend honors margin calibration in hybrid mode
        class DilutedJev(MockJevClient):
            def __init__(self, target_probs: dict[str, float]) -> None:
                super().__init__()
                self._tp = target_probs

            def system_one(self, state, questions, **kwargs):
                keys = list((questions.get("target") or {}).get("criteria") or {})
                probs = dict(self._tp)
                top_k = max(probs, key=lambda k: probs[k]) if probs else keys[0]
                return JevResponse(
                    model="diluted",
                    choices={
                        "action": JevChoiceResult("TAP", {"TAP": 0.85, "BACK": 0.10}, 0.85),
                        "target": JevChoiceResult(top_k, probs, probs[top_k]),
                    },
                    input_tokens=50,
                )

        els36 = [
            UIElement(i, "Row", f"推荐商品_{i}", f"row_{i}", "", Bounds(40, 200 + i * 50, 800, 240 + i * 50), True, False, False)
            for i in range(36)
        ]
        scr36 = NormalizedScreen(elements=els36, fingerprint="fp36", foreground_bundle="com.taobao.taobao4hmos")
        clear_probs = {str(i): (0.22 if i == 0 else (0.04 if i == 1 else 0.02)) for i in range(36)}
        tie_probs = {str(i): (0.22 if i == 0 else (0.19 if i == 1 else 0.02)) for i in range(36)}

        agent_clear = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(), jev_client=DilutedJev(clear_probs), llm_client=MockLLMClient(), brain="hybrid"
        )
        dec_ok = JevBackend().decide(
            agent=agent_clear, state=RunState(goal="g"), screen=scr36, subgoal="点推荐商品_0", input_text=None, step_num=1, shot_path=None
        )
        self.assertFalse(dec_ok.abstain)
        self.assertAlmostEqual(dec_ok.raw_action.get("target_margin", 0.0), 0.18, places=4)

        agent_tie = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(), jev_client=DilutedJev(tie_probs), llm_client=MockLLMClient(), brain="hybrid"
        )
        dec_tie = JevBackend().decide(
            agent=agent_tie, state=RunState(goal="g"), screen=scr36, subgoal="点推荐商品_0", input_text=None, step_num=1, shot_path=None
        )
        self.assertTrue(dec_tie.abstain)
        self.assertEqual(dec_tie.abstain_reason, "ambiguous_target")

    def test_jev_backend_offers_long_press_only_for_long_press_subgoals(self) -> None:
        from harmony_mobile_jev.runtime.executor_backends import JevBackend
        from harmony_mobile_jev.runtime.run_state import RunState

        captured: list[dict] = []

        class LpSpyJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                captured.append(questions)
                acts = list((questions.get("action") or {}).get("criteria") or {})
                picked_act = "LONG_PRESS" if "LONG_PRESS" in acts else "TAP"
                return JevResponse(
                    model="lp",
                    choices={
                        "action": JevChoiceResult(picked_act, {picked_act: 0.90, "TAP": 0.05}, 0.90),
                        "target": JevChoiceResult("0", {"0": 0.90, "1": 0.05}, 0.90),
                    },
                    input_tokens=20,
                )

        scr = NormalizedScreen(
            elements=[
                UIElement(0, "Text", "笔记正文内容", "note_body", "", Bounds(40, 240, 900, 420), True, False, False),
                UIElement(1, "Button", "完成", "done", "", Bounds(960, 120, 1180, 200), True, False, False),
            ],
            fingerprint="fp_lp",
            foreground_bundle="com.huawei.hmos.notepad",
        )
        agent = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(), jev_client=LpSpyJev(), llm_client=MockLLMClient(), brain="hybrid"
        )
        dec_lp = JevBackend().decide(
            agent=agent, state=RunState(goal="g"), screen=scr, subgoal="长按笔记正文弹出菜单", input_text=None, step_num=1, shot_path=None
        )
        self.assertIn("LONG_PRESS", captured[0]["action"]["criteria"])
        self.assertIsNotNone(dec_lp.action)
        assert dec_lp.action is not None
        self.assertEqual(dec_lp.action.action, ActionType.LONG_PRESS)
        self.assertEqual(dec_lp.action.target_index, 0)

        dec_tap = JevBackend().decide(
            agent=agent, state=RunState(goal="g"), screen=scr, subgoal="点击完成按钮", input_text=None, step_num=2, shot_path=None
        )
        self.assertNotIn("LONG_PRESS", captured[1]["action"]["criteria"])
        assert dec_tap.action is not None
        self.assertEqual(dec_tap.action.action, ActionType.TAP)


if __name__ == "__main__":
    unittest.main()
