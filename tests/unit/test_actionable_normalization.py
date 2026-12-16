"""Generic tests for actionable-target normalization, candidate retention and tap-guard."""

from __future__ import annotations

import gzip
import json
import unittest
from pathlib import Path
from typing import Any

from harmony_mobile_jev.cognition.context_manager import (
    MobileContextManager,
    fit_context_to_budget,
)
from harmony_mobile_jev.cognition.criteria import build_interactive_criteria, build_jev_candidates
from harmony_mobile_jev.cognition.jev_client import MockJevClient
from harmony_mobile_jev.cognition.llm_client import MockLLMClient
from harmony_mobile_jev.core.intent import extract_target_literals, literal_matches_text
from harmony_mobile_jev.core.models import (
    ActionType,
    AgentAction,
    Bounds,
    NormalizedScreen,
    StepTrace,
    UIElement,
    compute_page_signature,
)
from harmony_mobile_jev.execution.drivers.mock_driver import MockHarmonyDriver
from harmony_mobile_jev.execution.executor import ActionExecutor, find_tap_conflict
from harmony_mobile_jev.perception.ui_normalizer import (
    normalize_harmony_layout,
    normalize_portal_state,
)
from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent
from harmony_mobile_jev.runtime.executor_backends import (
    JevBackend,
    _excluded_targets,
    stable_element_identity,
)
from harmony_mobile_jev.runtime.run_state import RunState

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "meituan_date_picker_dump.json.gz"


def _el(
    index: int,
    text: str,
    bounds: tuple[int, int, int, int],
    *,
    clickable: bool = True,
    editable: bool = False,
    node_type: str = "Custom",
) -> UIElement:
    return UIElement(
        index=index,
        node_type=node_type,
        text=text,
        element_id="",
        description="",
        bounds=Bounds(*bounds),
        clickable=clickable,
        scrollable=False,
        editable=editable,
    )


class _RecordingDriver:
    def __init__(self) -> None:
        self.taps: list[tuple[int, int]] = []

    def tap(self, x: int, y: int) -> None:
        self.taps.append((int(x), int(y)))


class TestMeituanFixtureNormalization(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with gzip.open(FIXTURE, "rt", encoding="utf-8") as fh:
            cls.raw = json.load(fh)
        cls.screen = normalize_harmony_layout(cls.raw, foreground_bundle="", foreground_ability="")

    def test_day_cell_25_is_a_clickable_candidate(self) -> None:
        matches = [
            el
            for el in self.screen.elements
            if el.text.strip() == "圣诞节入住, 25"
            and el.bounds.to_str() == "[897,1371][1075,1577]"
        ]
        self.assertEqual(len(matches), 1)
        self.assertTrue(matches[0].clickable)
        self.assertFalse(matches[0].editable)

    def test_wrapper_containers_and_large_empty_layers_are_removed(self) -> None:
        bounds_seen = {el.bounds.to_str() for el in self.screen.elements}
        for wrapper in (
            "[0,128][1260,2844]",
            "[0,128][1260,273]",
            "[125,139][1027,258]",
            "[0,427][1260,2844]",
            "[0,427][1260,996]",
        ):
            self.assertNotIn(wrapper, bounds_seen)
        screen_area = self.screen.screen_width * self.screen.screen_height
        for el in self.screen.elements:
            if (el.clickable or el.editable) and not (el.text or "").strip():
                self.assertLess(
                    el.bounds.area / screen_area,
                    0.08,
                    f"large unlabeled clickable layer left: {el.bounds.to_str()}",
                )

    def test_day_25_reaches_criteria_for_target_subgoal(self) -> None:
        subgoal = "点击日历面板中的「25」（12月25日 周五）日期单元格作为入住日期"
        criteria = build_interactive_criteria(
            self.screen, max_items=32, goal=subgoal, compact=True
        )
        labels = list(criteria.values())
        day_node = next(
            el for el in self.screen.elements if el.text.strip() == "圣诞节入住, 25"
        )
        self.assertIn(str(day_node.index), criteria)
        self.assertTrue(any("25" in label for label in labels))

    def test_day_25_tap_point_hits_itself(self) -> None:
        day_node = next(
            el for el in self.screen.elements if el.text.strip() == "圣诞节入住, 25"
        )
        cx, cy = day_node.bounds.center
        self.assertIsNone(find_tap_conflict(self.screen, day_node, cx, cy))


class TestGenericNormalizerRules(unittest.TestCase):
    def test_semantic_controls_are_preserved_before_static_text_on_cap(self) -> None:
        children: list[dict[str, Any]] = [
            {
                "attributes": {
                    "type": "Text",
                    "text": f"说明文字{i}",
                    "bounds": f"[20,{100 + i * 60}][600,{140 + i * 60}]",
                },
                "children": [],
            }
            for i in range(15)
        ]
        children.append(
            {
                "attributes": {
                    "type": "Button",
                    "text": "25",
                    "clickable": True,
                    "bounds": "[700,2400][1100,2560]",
                },
                "children": [],
            }
        )
        tree = {
            "attributes": {"type": "RootNode", "bounds": "[0,0][1260,2720]"},
            "children": children,
        }
        scr = normalize_harmony_layout(tree, max_elements=5)
        self.assertLessEqual(len(scr.elements), 5)
        self.assertTrue(any("25" in el.text for el in scr.elements))

    def test_wrapper_and_nested_empty_duplicate_are_dropped(self) -> None:
        tree = {
            "attributes": {"type": "RootNode", "bounds": "[0,0][1260,2720]"},
            "children": [
                {
                    "attributes": {
                        "type": "Custom",
                        "clickable": True,
                        "bounds": "[0,120][1260,1500]",
                    },
                    "children": [
                        {
                            "attributes": {
                                "type": "Custom",
                                "clickable": True,
                                "bounds": "[100,600][400,900]",
                                "text": "选项甲",
                            },
                            "children": [],
                        },
                        {
                            "attributes": {
                                "type": "Custom",
                                "clickable": True,
                                "bounds": "[500,600][800,900]",
                            },
                            "children": [
                                {
                                    "attributes": {
                                        "type": "Text",
                                        "text": "25",
                                        "bounds": "[540,620][760,700]",
                                    },
                                    "children": [],
                                }
                            ],
                        },
                        {
                            "attributes": {
                                "type": "Custom",
                                "clickable": True,
                                "text": "圣诞节入住, 25",
                                "bounds": "[897,371][1075,577]",
                            },
                            "children": [
                                {
                                    "attributes": {
                                        "type": "Custom",
                                        "clickable": True,
                                        "bounds": "[901,371][1072,577]",
                                    },
                                    "children": [],
                                }
                            ],
                        },
                    ],
                }
            ],
        }
        scr = normalize_harmony_layout(tree)
        texts = [el.text for el in scr.elements]
        self.assertNotIn("选项甲 | 25 | 圣诞节入住, 25", texts)
        self.assertIn("选项甲", texts)
        self.assertIn("圣诞节入住, 25", texts)
        self.assertIn("25", texts)
        # Expanded nested empty duplicate must not remain as its own candidate.
        self.assertEqual(sum(1 for el in scr.elements if not (el.text or "").strip()), 0)

    def test_portal_flat_wrappers_filtered_and_semantic_kept(self) -> None:
        payload = {
            "portal": True,
            "screen": [1260, 2844],
            "fg_bundle": "com.demo.app",
            "elements": [
                {"type": "Custom", "bounds": [0, 128, 1260, 2844], "clickable": True, "text": ""},
                {"type": "Custom", "bounds": [897, 1371, 1075, 1577], "clickable": True, "text": "25"},
                {"type": "Text", "bounds": [100, 100, 300, 150], "clickable": False, "text": "标题"},
            ],
        }
        scr = normalize_portal_state(payload)
        texts = [el.text for el in scr.elements]
        self.assertIn("25", texts)
        self.assertNotEqual(scr.elements[0].bounds.to_str(), "[0,128][1260,2844]")


class TestTapConflictGuard(unittest.TestCase):
    def test_card_center_covered_by_inner_button_is_rejected(self) -> None:
        card = _el(0, "全季酒店", (0, 300, 1260, 1000))
        button = _el(1, "立即预订", (400, 560, 860, 680))
        screen = NormalizedScreen(
            elements=[card, button],
            fingerprint="fp",
            foreground_bundle="com.demo",
            screen_width=1260,
            screen_height=2720,
        )
        conflict = find_tap_conflict(screen, card, *card.bounds.center)
        self.assertIsNotNone(conflict)
        assert conflict is not None
        self.assertEqual(conflict.index, 1)

        driver = _RecordingDriver()
        executor = ActionExecutor(driver)  # type: ignore[arg-type]
        ok, _, err = executor.execute(
            AgentAction(action=ActionType.TAP, target_index=0), screen
        )
        self.assertFalse(ok)
        self.assertIn("hit_test_conflict", str(err))
        self.assertEqual(driver.taps, [])

    def test_literal_target_candidate_retention_and_guard(self) -> None:
        elements = [
            _el(0, f"无关按钮{i}", (100, 300 + i * 100, 500, 380 + i * 100))
            for i in range(12)
        ]
        # Target label is far down the list and beyond the small max_items budget.
        elements.append(_el(12, "确认选择 25 日", (900, 2300, 1200, 2420)))
        screen = NormalizedScreen(
            elements=elements,
            fingerprint="fp",
            foreground_bundle="com.demo",
            screen_width=1260,
            screen_height=2844,
        )
        criteria = build_interactive_criteria(
            screen, max_items=6, goal='点击日历中的"25"', compact=True
        )
        self.assertIn("12", criteria)

        # Option A: when clean leaves <= 50, ALL clean leaves go to Jev without heuristic dropping;
        # on > 50 (e.g. 70 items), literal match survives inside the single 50-item batch.
        dense_elements = [
            _el(i, f"条目{i}", (100, 200 + (i % 20) * 100, 500, 280 + (i % 20) * 100))
            for i in range(69)
        ] + [_el(69, "确认选择 25 日", (900, 2300, 1200, 2420))]
        dense_screen = NormalizedScreen(
            elements=dense_elements,
            fingerprint="fp_70",
            foreground_bundle="com.demo",
            screen_width=1260,
            screen_height=2844,
        )
        crit50 = build_jev_candidates(dense_screen, max_items=50, goal='点击日历中的"25"')
        self.assertEqual(len(crit50), 50)
        self.assertIn("69", crit50)

        # JevBackend no longer hard-abstains on literal_not_in_candidates; it asks Jev directly.
        no_target = NormalizedScreen(
            elements=[_el(0, "设置", (100, 400, 400, 500)), _el(1, "地图", (500, 400, 800, 500))],
            fingerprint="fp2",
            foreground_bundle="com.demo",
            screen_width=1260,
            screen_height=2844,
        )
        jev = MockJevClient()
        agent = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(scenario="compliant"),
            jev_client=jev,
            llm_client=MockLLMClient(),
            brain="hybrid",
        )
        dec = JevBackend().decide(
            agent=agent,
            state=RunState(goal="g"),
            screen=no_target,
            subgoal='点击日历中的"25"日期格',
            input_text=None,
            step_num=1,
            shot_path=None,
        )
        self.assertEqual(jev.call_count, 1)
        self.assertNotEqual(dec.abstain_reason, "literal_not_in_candidates")

    def test_stable_identity_dedup_and_cross_window_hit_test(self) -> None:
        el_card1 = _el(1, "全季酒店", (100, 600, 900, 740))
        el_card2 = _el(2, "全季酒店", (100, 1200, 900, 1340))
        scr1 = NormalizedScreen(
            elements=[_el(0, "返回", (40, 120, 160, 200)), el_card1, el_card2],
            fingerprint="fp_list_1",
            foreground_bundle="com.hotel",
            screen_width=1260,
            screen_height=2844,
        )
        # Re-rendered screen shifts card1 from index 1 -> index 2, and card2 -> index 3
        scr2 = NormalizedScreen(
            elements=[
                _el(0, "返回", (40, 120, 160, 200)),
                _el(1, "排序", (200, 120, 360, 200)),
                _el(2, "全季酒店", (100, 600, 900, 740)),
                _el(3, "全季酒店", (100, 1200, 900, 1340)),
            ],
            fingerprint="fp_list_2",
            foreground_bundle="com.hotel",
            screen_width=1260,
            screen_height=2844,
        )
        sid_card1 = stable_element_identity(el_card1, scr1)
        state = RunState(goal="选全季酒店")
        state.steps.append(
            StepTrace(
                step=1,
                timestamp="2026-12-16T00:00:00Z",
                screen_fingerprint="fp_list_1",
                foreground_bundle="com.hotel",
                element_count=3,
                action=AgentAction(action=ActionType.TAP, target_index=1),
                executed=False,
                observe_ms=10.0,
                decide_ms=10.0,
                execute_ms=0.0,
                error="hit_test_conflict",
            )
        )
        state.action_history.append(
            {
                "step": 1,
                "act": "TAP",
                "idx": 1,
                "ok": False,
                "stable_id": sid_card1,
                "page_sig": compute_page_signature(scr1),
            }
        )
        excl = _excluded_targets(state, scr2)
        self.assertIn(2, excl)      # shifted card1 excluded by stable identity
        self.assertNotIn(3, excl)   # distinct card2 at different Y row preserved

        # Cross-window larger overlay covering target center triggers hit_test conflict
        bg = UIElement(0, "Button", "提交", "", "", Bounds(200, 1800, 800, 1950), True, False, False, window_id="10")
        upper = UIElement(1, "Column", "弹窗蒙层", "", "", Bounds(0, 1000, 1260, 2600), True, False, False, window_id="20")
        cw_scr = NormalizedScreen(elements=[bg, upper], fingerprint="fp_cw", foreground_bundle="com.hotel")
        cw_conflict = find_tap_conflict(cw_scr, bg, *bg.bounds.center)
        self.assertIsNotNone(cw_conflict)
        assert cw_conflict is not None
        self.assertEqual(cw_conflict.index, 1)

    def test_extract_target_literals(self) -> None:
        self.assertEqual(extract_target_literals('点击日历面板中的「25」（12月25日 周五）'), ["25"])
        self.assertEqual(extract_target_literals("选择12月25日的格子"), ["25"])
        self.assertEqual(extract_target_literals("打开设置"), [])
        self.assertEqual(extract_target_literals('点击 "确定" 按钮'), ["确定"])

    def test_literal_matches_text_is_token_and_boundary_aware(self) -> None:
        self.assertTrue(literal_matches_text("圣诞节, 25", "圣诞节入住, 25"))
        self.assertTrue(literal_matches_text("圣诞节, 25", "圣诞节, 25"))
        self.assertTrue(literal_matches_text("25", "圣诞节入住, 25"))
        self.assertTrue(literal_matches_text("25", "12.25"))
        self.assertFalse(literal_matches_text("25", "立减125"))
        self.assertFalse(literal_matches_text("圣诞节, 25", "白金8.5折, 立减125"))


class TestManagerCalendarStateVisibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        fixture = (
            Path(__file__).resolve().parents[1]
            / "fixtures"
            / "meituan_date_picker_selected_checkin.json.gz"
        )
        with gzip.open(fixture, "rt", encoding="utf-8") as fh:
            raw = json.load(fh)
        cls.screen = normalize_harmony_layout(
            raw, foreground_bundle="com.sankuai.hmeituan", foreground_ability="EntryAbility"
        )

    def test_jev_criteria_keeps_punctuated_literal_target(self) -> None:
        subgoal = '点击日历中"圣诞节, 25"（12月25日）单元格设为入住日期'
        criteria = build_interactive_criteria(
            self.screen, max_items=32, goal=subgoal, compact=True
        )
        labels = list(criteria.values())
        self.assertTrue(any("25" in label for label in labels))
        self.assertTrue(any("圣诞节入住, 25" in label for label in labels))

    def test_manager_prompt_contains_calendar_draft_state(self) -> None:
        manager = MobileContextManager(enable_persistent_memory=False)
        state = manager.prepare_llm_state(
            mode="goal",
            goal="打开美团酒店，搜索全季酒店，入住日期选下周五（1晚）",
            screen=self.screen,
            steps=[],
            installed_apps=[],
            launcher_bundles=frozenset({"com.ohos.sceneboard"}),
            plan_steps=None,
            working_memory=None,
            role="manager",
            session_summary="",
        )
        self.assertIn("请选择离店日期", state.screen_state)
        self.assertIn("圣诞节入住, 25", state.screen_state)
        self.assertIn('"26"', state.screen_state)
        self.assertNotIn("id=View(", state.screen_state)

    def test_budget_trim_preserves_state_hint_and_spreads_rows(self) -> None:
        state_str = self.screen.to_prompt_state(
            max_elements=120,
            include_id=False,
            max_text_len=64,
            deduplicate_pipe=True,
            include_zone=True,
        )
        # Force Tier-4 trimming but expect state hints + digits to survive.
        fitted = fit_context_to_budget(
            goal="打开美团酒店",
            screen_state=state_str,
            recent_actions=[],
            max_chars=2200,
        )
        trimmed = fitted["screen_state"]
        self.assertIn("请选择离店日期", trimmed)
        self.assertIn("圣诞节入住, 25", trimmed)
        self.assertLessEqual(len(trimmed), len(state_str))


if __name__ == "__main__":
    unittest.main()
