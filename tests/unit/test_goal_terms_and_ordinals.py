"""Unit tests for generic goal-term stopwording and structural list ordinals."""

from __future__ import annotations

import unittest

from harmony_mobile_jev.cognition.criteria import (
    build_interactive_criteria,
    compute_body_ordinals,
    extract_goal_ordinal,
)
from harmony_mobile_jev.core.intent import extract_goal_terms
from harmony_mobile_jev.core.models import Bounds, NormalizedScreen, UIElement


def _el(
    index: int,
    node_type: str,
    text: str,
    *,
    top: int,
    height: int = 200,
    width: int = 1200,
    clickable: bool = True,
    editable: bool = False,
    element_id: str = "",
) -> UIElement:
    return UIElement(
        index=index,
        node_type=node_type,
        text=text,
        element_id=element_id,
        description="",
        bounds=Bounds(30, top, 30 + width, top + height),
        clickable=clickable,
        scrollable=False,
        editable=editable,
    )


def _results_screen(body_count: int = 6) -> NormalizedScreen:
    elements = [
        _el(0, "Text", "搜索结果", top=100, height=80, clickable=False),
        _el(1, "TextInput", "搜索", top=200, height=100, editable=True, element_id="search_box"),
    ]
    for i in range(body_count):
        elements.append(
            _el(
                len(elements),
                "ListItem",
                f"结果标题{i} 摘要内容{i}",
                top=600 + i * 240,
            )
        )
    for i, tab in enumerate(("首页", "我的")):
        elements.append(
            _el(len(elements), "TabBar", tab, top=2400, height=200, width=600)
        )
    return NormalizedScreen(
        elements=elements,
        fingerprint="fp",
        foreground_bundle="com.demo.app",
        screen_width=1260,
        screen_height=2720,
    )


class TestGoalTermStopwords(unittest.TestCase):
    def test_generic_verbs_and_ui_nouns_are_dropped(self) -> None:
        terms = extract_goal_terms("点击查看详情页面的内容")
        for generic in ("点击", "查看", "页面", "内容"):
            self.assertNotIn(generic, terms)

    def test_object_terms_and_synonyms_survive(self) -> None:
        terms = extract_goal_terms("打开设置并进入电池页面")
        self.assertIn("设置", terms)
        self.assertIn("电池", terms)
        self.assertNotIn("打开", terms)
        # bilingual alias expansion still works for surviving object terms
        self.assertIn("battery", terms)

    def test_cross_boundary_bigram_is_dropped(self) -> None:
        terms = extract_goal_terms("打开设置")
        self.assertIn("设置", terms)
        self.assertNotIn("开设", terms)

    def test_stopword_key_does_not_leak_synonyms(self) -> None:
        # "信息" is a generic noun; its app alias must not enter the ranking terms
        self.assertNotIn("mms", extract_goal_terms("查看信息"))

    def test_actionable_button_terms_survive_wrapper_verbs(self) -> None:
        for phrase, expected in (("点击发送", "发送"), ("点确认按钮", "确认"), ("点击分享", "分享"), ("点击复制", "复制")):
            terms = extract_goal_terms(phrase)
            self.assertIn(expected, terms)


class TestGoalOrdinals(unittest.TestCase):
    def test_extract_goal_ordinal(self) -> None:
        self.assertEqual(extract_goal_ordinal("打开第2个搜索结果"), 2)
        self.assertEqual(extract_goal_ordinal("进入第一个问题"), 1)
        self.assertEqual(extract_goal_ordinal("open the third item"), 3)
        self.assertIsNone(extract_goal_ordinal("读取第一句话"))
        self.assertIsNone(extract_goal_ordinal("打开设置"))

    def test_body_ordinals_follow_reading_order(self) -> None:
        screen = _results_screen(body_count=6)
        ordinals = compute_body_ordinals(screen)
        self.assertEqual(sorted(ordinals.values()), [1, 2, 3])
        self.assertEqual(ordinals[2], 1)
        self.assertEqual(ordinals[3], 2)
        self.assertEqual(ordinals[4], 3)

    def test_header_footer_and_inputs_are_excluded(self) -> None:
        screen = _results_screen(body_count=6)
        ordinals = compute_body_ordinals(screen)
        self.assertNotIn(1, ordinals)  # header search input
        self.assertFalse(any(idx >= len(screen.elements) - 2 for idx in ordinals))  # tabs

    def test_too_few_body_items_yields_no_ordinals(self) -> None:
        self.assertEqual(compute_body_ordinals(_results_screen(body_count=2)), {})


class TestOrdinalAwareCriteria(unittest.TestCase):
    def test_requested_ordinal_survives_pruning_and_is_labelled(self) -> None:
        screen = _results_screen(body_count=6)
        criteria = build_interactive_criteria(
            screen,
            max_items=4,
            goal="打开第2个搜索结果",
            compact=True,
        )
        self.assertIn("3", criteria)
        self.assertIn("[#2]", criteria["3"])
        self.assertTrue(any("[#1]" in v for v in criteria.values()))

    def test_labels_carry_ordinals_without_ordinal_goal(self) -> None:
        screen = _results_screen(body_count=6)
        criteria = build_interactive_criteria(screen, max_items=8, goal="浏览列表", compact=True)
        tagged = [v for v in criteria.values() if "[#" in v]
        self.assertTrue(tagged)

    def test_two_tall_cards_tagged_when_goal_requests_ordinal(self) -> None:
        screen = _results_screen(body_count=2)
        criteria = build_interactive_criteria(
            screen,
            max_items=6,
            goal="打开第2个搜索结果",
            compact=True,
        )
        self.assertIn("3", criteria)
        self.assertIn("[#2]", criteria["3"])


if __name__ == "__main__":
    unittest.main()
