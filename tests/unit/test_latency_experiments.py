"""Tests for the latency-experiment switches (ranking reuse, fallback, router, settle).

Every switch is default-off: an unconfigured run must behave exactly as before.
"""

from __future__ import annotations

import contextlib
import os
import unittest
from collections.abc import Iterator
from typing import Any
from unittest import mock

from harmony_mobile_jev.cognition.checklist import evaluate_mismatch, should_block_mismatch
from harmony_mobile_jev.cognition.criteria import (
    build_jev_candidates,
    resolve_jev_max_candidates,
    resolve_jev_max_elements,
)
from harmony_mobile_jev.cognition.llm_client import LLMDecision
from harmony_mobile_jev.cognition.planner import PlanStep, StepKind
from harmony_mobile_jev.core.models import (
    ActionType,
    AgentAction,
    Bounds,
    JevChoiceResult,
    JevResponse,
    NormalizedScreen,
    UIElement,
)
from harmony_mobile_jev.execution.drivers.mock_driver import MockHarmonyDriver
from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent
from harmony_mobile_jev.runtime.executor_backends import (
    BackendDecision,
    build_jev_ranking,
    resolve_ranked_pick,
    stable_element_identity,
)

try:  # `discover -s tests/unit` imports this file as a top-level module
    from .test_manager_loop_checklist import ChecklistDriver, ScriptedManager
except ImportError:
    from test_manager_loop_checklist import ChecklistDriver, ScriptedManager


class StuckDriver(ChecklistDriver):
    """Taps never change the screen, so the fingerprint stays put across steps."""

    def tap(self, x: int, y: int) -> None:
        self.history.append(f"TAP:{x},{y}")


class SlowDriver(ChecklistDriver):
    """The navigation tap only lands after one extra observation."""

    def __init__(self) -> None:
        super().__init__()
        self.pending = 0

    def tap(self, x: int, y: int) -> None:
        self.history.append(f"TAP:{x},{y}")
        if self.state == "settings_home" and 360 <= y <= 520:
            self.pending = 2

    def dump_layout(self) -> dict[str, Any]:
        if self.pending > 0:
            self.pending -= 1
            if self.pending == 0:
                self.state = "bluetooth_page"
        return super().dump_layout()


class RankingJev:
    """Jev double returning a full probability ranking over the real candidate keys."""

    def __init__(
        self,
        ranked_labels: list[str],
        *,
        action: str = "TAP",
        abstain: bool = False,
    ) -> None:
        self.ranked_labels = list(ranked_labels)
        self.action = action
        self.abstain = abstain
        self.calls: list[dict[str, Any]] = []

    def system_one(self, state: Any, questions: dict[str, Any], **kwargs: Any) -> JevResponse:
        self.calls.append({"state": state, "questions": questions})
        criteria: dict[str, str] = (questions.get("target") or {}).get("criteria") or {}
        order: list[str] = []
        for label in self.ranked_labels:
            for key, desc in criteria.items():
                if label in desc and key not in order:
                    order.append(key)
        for key in criteria:
            if key not in order:
                order.append(key)
        probs = {key: round(max(0.01, 0.9 - 0.1 * i), 4) for i, key in enumerate(order)}
        choices: dict[str, JevChoiceResult] = {
            "action": JevChoiceResult(
                choice="BLOCKED" if self.abstain else self.action,
                probabilities={"TAP": 0.9, "BLOCKED": 0.1},
                confidence=0.9,
            )
        }
        if order:
            choices["target"] = JevChoiceResult(
                choice=order[0], probabilities=probs, confidence=probs[order[0]]
            )
        return JevResponse(model="ranking", choices=choices, input_tokens=13, latency_ms=13.0)


@contextlib.contextmanager
def _env(**flags: str) -> Iterator[None]:
    with mock.patch.dict(os.environ, {k: str(v) for k, v in flags.items()}, clear=False):
        yield


def _make_agent(
    driver: MockHarmonyDriver,
    jev: Any,
    llm: Any,
    *,
    max_steps: int = 8,
    danger_policy: str | None = None,
    events: list[dict[str, Any]] | None = None,
) -> HarmonyMobileJevAgent:
    kwargs: dict[str, Any] = {
        "driver": driver,
        "jev_client": jev,
        "llm_client": llm,
        "brain": "hybrid",
        "max_steps": max_steps,
        "step_delay_sec": 0.0,
        "execution_arch": "manager",
        "auto_launch_app": True,
        "allow_ondemand_screenshots": False,
        "checklist_mode": True,
        "on_event": (events.append if events is not None else None),
    }
    if danger_policy is not None:
        kwargs["danger_policy"] = danger_policy
    return HarmonyMobileJevAgent(**kwargs)


def _checklist_manager(intents: list[dict[str, Any]]) -> ScriptedManager:
    def turn_fn(turn_no: int, kwargs: dict[str, Any]) -> LLMDecision:
        if turn_no == 1:
            return LLMDecision(
                action="", reasoning="init", checklist=intents, input_tokens=5, output_tokens=2
            )
        return LLMDecision(
            action="",
            reasoning="done",
            request_accomplished=True,
            answer="ok",
            input_tokens=5,
            output_tokens=2,
        )

    return ScriptedManager(turn_fn)


def _mismatch_item() -> dict[str, Any]:
    return {
        "intent": '点击 "蓝牙" 相关页',
        "tick_rule": {"type": "app_visited", "bundle": "com.ohos.sceneboard"},
    }


class TestProfilingBaseline(unittest.TestCase):
    def test_observe_timed_splits_dump_and_normalize(self) -> None:
        agent = _make_agent(ChecklistDriver(), RankingJev([]), ScriptedManager())
        screen, total_ms, dump_ms, normalize_ms = agent._observe_timed()
        self.assertIsNotNone(screen)
        for value in (total_ms, dump_ms, normalize_ms):
            self.assertGreaterEqual(value, 0.0)
        self.assertAlmostEqual(total_ms, dump_ms + normalize_ms, places=3)

    def test_observe_still_returns_two_tuple(self) -> None:
        agent = _make_agent(ChecklistDriver(), RankingJev([]), ScriptedManager())
        result = agent._observe()
        self.assertEqual(len(result), 2)

    def test_metrics_carry_latency_attribution(self) -> None:
        jev = RankingJev(["更多连接"])
        agent = _make_agent(ChecklistDriver(), jev, ScriptedManager())
        res = agent.run_goal("打开设置进入 蓝牙 页面")
        m = res.metrics
        for key in (
            "observe_ms",
            "observe_dump_ms",
            "observe_normalize_ms",
            "observe_count",
            "sleep_ms",
            "execute_ms",
            "wall_ms",
            "jev_calls",
        ):
            self.assertIn(key, m)
        self.assertGreaterEqual(m["wall_ms"], m["observe_ms"])
        self.assertEqual(m["jev_calls"], len(jev.calls))

    def test_evaluate_mismatch_matches_should_block_mismatch(self) -> None:
        agent = _make_agent(
            ChecklistDriver(home_extra=[("蓝牙与设备", 540, 700, "item_bt")]),
            RankingJev([]),
            ScriptedManager(),
        )
        screen, _ = agent._observe()
        item = PlanStep(id=1, kind=StepKind.NAVIGATE, intent='点击 "蓝牙" 相关页')
        for idx in range(len(screen.elements)):
            decision = BackendDecision(
                action=AgentAction(action=ActionType.TAP, target_index=idx)
            )
            self.assertEqual(
                evaluate_mismatch(item, decision, screen)[0],
                should_block_mismatch(item, decision, screen),
            )


class TestDefaultOff(unittest.TestCase):
    def test_abstain_event_unchanged_without_ranking_flag(self) -> None:
        events: list[dict[str, Any]] = []
        jev = RankingJev(["更多连接"], abstain=True)
        agent = _make_agent(ChecklistDriver(), jev, _checklist_manager([_mismatch_item()]), events=events)
        agent.run_goal("打开设置进入 蓝牙 页面并查看开关")
        responses = [e for e in events if e["type"] == "jev_response"]
        self.assertTrue(responses)
        self.assertEqual(responses[0]["action"], "")

    def test_abstain_carries_ranking_when_flag_on(self) -> None:
        events: list[dict[str, Any]] = []
        jev = RankingJev(["更多连接"], abstain=True)
        with _env(HMJEV_JEV_RANKING_CACHE="1"):
            agent = _make_agent(
                ChecklistDriver(), jev, _checklist_manager([_mismatch_item()]), events=events
            )
            agent.run_goal("打开设置进入 蓝牙 页面并查看开关")
        responses = [e for e in events if e["type"] == "jev_response"]
        self.assertTrue(responses)
        self.assertEqual(responses[0]["action"], "BLOCKED")

    def test_mismatch_still_escalates_without_fallback_flag(self) -> None:
        events: list[dict[str, Any]] = []
        driver = ChecklistDriver(home_extra=[("蓝牙与设备", 540, 700, "item_bt")])
        jev = RankingJev(["更多连接", "蓝牙与设备"])
        agent = _make_agent(
            driver, jev, _checklist_manager([_mismatch_item()]), max_steps=1, events=events
        )
        res = agent.run_goal("打开设置进入 蓝牙 页面并查看开关")
        self.assertEqual(res.metrics["escalations"].get("mismatch_blocked"), 1)
        self.assertFalse(any(h.startswith("TAP:") for h in driver.history))
        self.assertNotIn("jev_fallback_picks", res.metrics)


class TestMismatchFallback(unittest.TestCase):
    def _run(self, driver: Any, jev: Any, **env: str) -> tuple[Any, Any]:
        with _env(HMJEV_JEV_RANKING_CACHE="1", HMJEV_JEV_MISMATCH_FALLBACK="1", **env):
            agent = _make_agent(driver, jev, _checklist_manager([_mismatch_item()]), max_steps=1)
            res = agent.run_goal("打开设置进入 蓝牙 页面并查看开关")
        return res, driver

    def test_fallback_picks_ranked_match_without_second_jev_call(self) -> None:
        driver = ChecklistDriver(home_extra=[("蓝牙与设备", 540, 700, "item_bt")])
        jev = RankingJev(["更多连接", "蓝牙与设备"])
        res, driver = self._run(driver, jev)
        self.assertEqual(len(jev.calls), 1)
        self.assertTrue(any(h.startswith("TAP:") for h in driver.history))
        self.assertEqual(res.metrics.get("jev_fallback_picks"), 1)
        self.assertIsNone(res.metrics["escalations"].get("mismatch_blocked"))

    def test_fallback_emits_event_and_needs_no_ranking_cache_flag(self) -> None:
        driver = ChecklistDriver(home_extra=[("蓝牙与设备", 540, 700, "item_bt")])
        jev = RankingJev(["更多连接", "蓝牙与设备"])
        events: list[dict[str, Any]] = []
        with _env(HMJEV_JEV_MISMATCH_FALLBACK="1"):
            agent = _make_agent(
                driver, jev, _checklist_manager([_mismatch_item()]), max_steps=1, events=events
            )
            res = agent.run_goal("打开设置进入 蓝牙 页面并查看开关")
        self.assertEqual(res.metrics.get("jev_fallback_picks"), 1)
        fallbacks = [e for e in events if e["type"] == "mismatch_fallback"]
        self.assertEqual(len(fallbacks), 1)
        self.assertNotEqual(fallbacks[0]["from_index"], fallbacks[0]["to_index"])
        self.assertGreater(fallbacks[0]["probability"], 0.0)

    def test_fallback_vetoed_by_danger_when_policy_blocks(self) -> None:
        driver = ChecklistDriver(home_extra=[("蓝牙删除全部", 540, 700, "item_del")])
        jev = RankingJev(["更多连接", "蓝牙删除全部"])
        with _env(HMJEV_JEV_RANKING_CACHE="1", HMJEV_JEV_MISMATCH_FALLBACK="1"):
            agent = _make_agent(
                driver,
                jev,
                _checklist_manager([_mismatch_item()]),
                max_steps=1,
                danger_policy="block",
            )
            res = agent.run_goal("打开设置进入 蓝牙 页面并查看开关")
        self.assertFalse(any(h.startswith("TAP:") for h in driver.history))
        self.assertEqual(res.metrics["escalations"].get("danger_blocked"), 1)


class TestRankingReuse(unittest.TestCase):
    def _run(self, driver: Any, jev: Any, max_steps: int = 3, **env: str) -> Any:
        with _env(
            HMJEV_JEV_RANKING_CACHE="1", HMJEV_JEV_REUSE="1", **env
        ):
            agent = _make_agent(
                driver, jev, _checklist_manager([_mismatch_item()]), max_steps=max_steps
            )
            return agent.run_goal("打开设置进入 蓝牙 页面并查看开关")

    def test_reuse_picks_next_untried_candidate_without_jev_call(self) -> None:
        driver = StuckDriver(home_extra=[("候选A", 540, 700, "item_a")])
        jev = RankingJev(["更多连接", "候选A"])
        res = self._run(driver, jev)
        taps = [h for h in driver.history if h.startswith("TAP:")]
        self.assertEqual(len(jev.calls), 1)
        self.assertGreaterEqual(len(taps), 2)
        self.assertNotEqual(taps[0], taps[1])
        self.assertGreaterEqual(res.metrics.get("jev_reused_steps", 0), 1)

    def test_reuse_disabled_by_default(self) -> None:
        driver = StuckDriver(home_extra=[("候选A", 540, 700, "item_a")])
        jev = RankingJev(["更多连接", "候选A"])
        with _env(HMJEV_JEV_RANKING_CACHE="1"):
            agent = _make_agent(driver, jev, _checklist_manager([_mismatch_item()]), max_steps=3)
            res = agent.run_goal("打开设置进入 蓝牙 页面并查看开关")
        self.assertNotIn("jev_reused_steps", res.metrics)

    def test_reuse_capped_by_max(self) -> None:
        driver = StuckDriver(
            home_extra=[("候选A", 540, 700, "item_a"), ("候选B", 720, 880, "item_b")]
        )
        jev = RankingJev(["更多连接", "候选A", "候选B"])
        res = self._run(driver, jev, max_steps=4, HMJEV_JEV_REUSE_MAX="1")
        self.assertEqual(res.metrics.get("jev_reused_steps"), 1)


class TestFreeRouter(unittest.TestCase):
    def test_literal_direct_skips_jev(self) -> None:
        driver = ChecklistDriver()
        jev = RankingJev(["更多连接"])
        item = {"intent": '点击 "更多连接"', "tick_rule": {"type": "left_screen"}}
        with _env(HMJEV_ROUTER_LITERAL_DIRECT="1"):
            agent = _make_agent(driver, jev, _checklist_manager([item]), max_steps=1)
            res = agent.run_goal("打开设置进入 蓝牙 页面并查看开关")
        self.assertEqual(len(jev.calls), 0)
        self.assertTrue(any(h.startswith("TAP:") for h in driver.history))
        self.assertEqual(res.metrics["router_decisions"].get("literal_direct"), 1)

    def test_literal_direct_falls_through_when_ambiguous(self) -> None:
        driver = ChecklistDriver(
            home_extra=[("更多连接", 540, 700, "item_a"), ("更多连接", 720, 880, "item_b")]
        )
        jev = RankingJev(["更多连接"])
        item = {"intent": '点击 "更多连接"', "tick_rule": {"type": "left_screen"}}
        with _env(HMJEV_ROUTER_LITERAL_DIRECT="1"):
            agent = _make_agent(driver, jev, _checklist_manager([item]), max_steps=1)
            res = agent.run_goal("打开设置进入 蓝牙 页面并查看开关")
        self.assertEqual(len(jev.calls), 1)
        self.assertNotIn("literal_direct", res.metrics.get("router_decisions", {}))

    def test_needs_llm_router_skips_jev_for_extraction_item(self) -> None:
        jev = RankingJev(["更多连接"])
        item = {"intent": "提取页面上的版本号", "tick_rule": {"type": "text_visible", "text": "蓝牙"}}
        with _env(HMJEV_ROUTER="1"):
            agent = _make_agent(ChecklistDriver(), jev, _checklist_manager([item]), max_steps=2)
            res = agent.run_goal("打开设置进入 蓝牙 页面并查看开关")
        self.assertEqual(len(jev.calls), 0)
        self.assertEqual(res.metrics["escalations"].get("router_needs_llm"), 1)

    def test_router_off_by_default(self) -> None:
        jev = RankingJev(["更多连接"])
        item = {"intent": "提取页面上的版本号", "tick_rule": {"type": "text_visible", "text": "蓝牙"}}
        agent = _make_agent(ChecklistDriver(), jev, _checklist_manager([item]), max_steps=1)
        res = agent.run_goal("打开设置进入 蓝牙 页面并查看开关")
        self.assertGreaterEqual(len(jev.calls), 1)
        self.assertNotIn("router_decisions", res.metrics)


class TestSettleReobserve(unittest.TestCase):
    def test_off_by_default(self) -> None:
        agent = _make_agent(SlowDriver(), RankingJev(["更多连接"]), ScriptedManager())
        res = agent.run_goal("打开设置进入 蓝牙 页面")
        self.assertNotIn("settle_reobserves", res.metrics)

    def test_reobserve_recovers_and_avoids_no_progress(self) -> None:
        with _env(HMJEV_SETTLE_REOBSERVE_SEC="0.05"):
            agent = _make_agent(SlowDriver(), RankingJev(["更多连接"]), ScriptedManager())
            res = agent.run_goal("打开设置进入 蓝牙 页面")
        self.assertGreaterEqual(res.metrics.get("settle_reobserves", 0), 1)
        self.assertGreaterEqual(res.metrics.get("settle_recoveries", 0), 1)
        self.assertIsNone(res.metrics["escalations"].get("no_progress"))


class TestDangerPolicyDefault(unittest.TestCase):
    def test_default_is_block(self) -> None:
        agent = _make_agent(ChecklistDriver(), RankingJev([]), ScriptedManager())
        self.assertEqual(agent.danger_policy, "block")

    def test_env_can_select_record_only(self) -> None:
        with _env(HMJEV_DANGER_POLICY="record_only"):
            agent = _make_agent(ChecklistDriver(), RankingJev([]), ScriptedManager())
        self.assertEqual(agent.danger_policy, "record_only")

    def test_explicit_argument_beats_env(self) -> None:
        with _env(HMJEV_DANGER_POLICY="record_only"):
            agent = _make_agent(
                ChecklistDriver(), RankingJev([]), ScriptedManager(), danger_policy="block"
            )
        self.assertEqual(agent.danger_policy, "block")


class TestRankingTriedSet(unittest.TestCase):
    """The target Jev already executed must not be re-picked by a later reuse."""

    @staticmethod
    def _screen() -> NormalizedScreen:
        def _el(index: int, label: str, top: int) -> UIElement:
            return UIElement(
                index=index,
                node_type="Text",
                text=label,
                element_id=f"row_{index}",
                description="",
                bounds=Bounds(40, top, 1200, top + 120),
                clickable=True,
                scrollable=False,
                editable=False,
            )

        return NormalizedScreen(
            elements=[_el(0, "更多连接", 600), _el(1, "蓝牙与设备", 800)],
            fingerprint="fp_home",
            foreground_bundle="com.huawei.hmos.settings",
            screen_width=1260,
            screen_height=2720,
        )

    def test_chosen_target_is_marked_tried(self) -> None:
        screen = self._screen()
        ranking = build_jev_ranking(
            screen=screen,
            item_key="item",
            step_num=1,
            target_probs={"0": 0.9, "1": 0.1},
            action_probs={"TAP": 0.9},
            chosen_target_index=0,
        )
        self.assertIsNotNone(ranking)
        assert ranking is not None
        self.assertEqual(ranking.tried_stable_ids, {stable_element_identity(screen.elements[0], screen)})

    def test_resolve_skips_the_tried_top_candidate(self) -> None:
        screen = self._screen()
        ranking = build_jev_ranking(
            screen=screen,
            item_key="item",
            step_num=1,
            target_probs={"0": 0.9, "1": 0.1},
            action_probs={"TAP": 0.9},
            chosen_target_index=0,
        )
        assert ranking is not None
        pick = resolve_ranked_pick(
            ranking, screen=screen, excluded=set(), extra_tried=ranking.tried_stable_ids
        )
        self.assertIsNotNone(pick)
        assert pick is not None
        self.assertEqual(pick[0], 1)

    def test_without_a_tried_entry_the_top_candidate_wins(self) -> None:
        screen = self._screen()
        ranking = build_jev_ranking(
            screen=screen,
            item_key="item",
            step_num=1,
            target_probs={"0": 0.9, "1": 0.1},
            action_probs={"TAP": 0.9},
        )
        assert ranking is not None
        self.assertEqual(ranking.tried_stable_ids, set())
        pick = resolve_ranked_pick(ranking, screen=screen, excluded=set(), extra_tried=set())
        assert pick is not None
        self.assertEqual(pick[0], 0)


class TestSwitchDependencies(unittest.TestCase):
    """A single experiment flag must be enough; the ranking data is an internal detail."""

    def test_fallback_alone_enables_ranking_data(self) -> None:
        with _env(HMJEV_JEV_MISMATCH_FALLBACK="1"):
            agent = _make_agent(ChecklistDriver(), RankingJev([]), ScriptedManager())
        self.assertTrue(agent.jev_mismatch_fallback)
        self.assertTrue(agent.jev_ranking_cache)

    def test_reuse_alone_enables_ranking_data(self) -> None:
        with _env(HMJEV_JEV_REUSE="1"):
            agent = _make_agent(ChecklistDriver(), RankingJev([]), ScriptedManager())
        self.assertTrue(agent.jev_reuse)
        self.assertTrue(agent.jev_ranking_cache)

    def test_all_off_by_default(self) -> None:
        agent = _make_agent(ChecklistDriver(), RankingJev([]), ScriptedManager())
        self.assertFalse(agent.jev_ranking_cache)
        self.assertFalse(agent.jev_mismatch_fallback)
        self.assertFalse(agent.jev_reuse)

    def test_256_candidate_and_expanded_screen_budget_envs(self) -> None:
        elements = [
            UIElement(
                index=i,
                node_type="Text" if i < 10 else "Button",
                text=f"控件_{i}",
                element_id="",
                description="",
                bounds=Bounds(40, 200 + (i % 20) * 60, 400, 250 + (i % 20) * 60),
                clickable=(i >= 10),
                scrollable=False,
                editable=False,
            )
            for i in range(210)
        ]
        screen = NormalizedScreen(
            elements=elements,
            fingerprint="fp_210",
            foreground_bundle="com.demo.audit",
            screen_width=1260,
            screen_height=2720,
        )
        with _env(HMJEV_JEV_MAX_CANDIDATES="256", HMJEV_JEV_MAX_ELEMENTS="80"):
            self.assertEqual(resolve_jev_max_candidates(), 256)
            self.assertEqual(resolve_jev_max_elements(), 80)
            cands = build_jev_candidates(screen, goal="点进隐私设置")
            self.assertEqual(len(cands), 200)
            jev_state = screen.to_jev_state(max_elements=resolve_jev_max_elements())
            self.assertGreaterEqual(len(jev_state.splitlines()), 70)

    def test_router_routes_notes_clipboard_copy_gesture_straight_to_llm(self) -> None:
        jev = RankingJev(["备忘录正文"])
        item = {
            "intent": "长按备忘录正文并全选复制到剪切板",
            "tick_rule": {"type": "left_screen"},
        }
        with _env(HMJEV_ROUTER="1"):
            agent = _make_agent(ChecklistDriver(), jev, _checklist_manager([item]), max_steps=2)
            res = agent.run_goal("打开备忘录复制预留数据并审计")
        self.assertEqual(len(jev.calls), 0)
        self.assertEqual(res.metrics["escalations"].get("router_needs_llm"), 1)


if __name__ == "__main__":
    unittest.main()
