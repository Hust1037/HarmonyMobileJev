"""Integration tests for the checklist-mode Manager–Jev loop (HMJEV_CHECKLIST_MODE)."""

from __future__ import annotations

import re
import unittest
from typing import Any

from harmony_mobile_jev.cognition.llm_client import LLMDecision
from harmony_mobile_jev.core.models import JevChoiceResult, JevResponse
from harmony_mobile_jev.execution.drivers.mock_driver import MockHarmonyDriver, _node
from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent
from harmony_mobile_jev.runtime.manager_loop import _maybe_trip_circuit_breaker
from harmony_mobile_jev.runtime.run_state import RunState


class ChecklistDriver(MockHarmonyDriver):
    """Tiny two-page app: settings home (更多连接) -> bluetooth page (蓝牙)."""

    def __init__(self, *, home_extra: list[tuple[str, int, int, str]] | None = None) -> None:
        super().__init__(scenario="compliant")
        self.state = "launcher"
        self.home_extra = list(home_extra or [])

    def start_app(self, bundle_name: str, ability_name: str = "EntryAbility") -> None:
        self.history.append(f"START:{bundle_name}")
        self.foreground_bundle = bundle_name
        self.foreground_ability = ability_name
        if bundle_name == "com.huawei.hmos.settings":
            self.state = "settings_home"
        else:
            self.state = "launcher"

    def dump_layout(self) -> dict[str, Any]:
        b, a = self.foreground_bundle, self.foreground_ability
        if self.state == "launcher":
            return _node(
                "RootNode", "[0,0][1260,2720]", bundle=b, ability=a,
                children=[
                    _node(
                        "Column", "[120,400][360,640]", el_id="icon_settings",
                        clickable=True,
                        children=[_node("Text", "[140,560][340,620]", text="设置")],
                    )
                ],
            )
        if self.state == "settings_home":
            children: list[dict[str, Any]] = [
                _node("Text", "[60,140][400,240]", text="设置"),
                _node(
                    "ListItem", "[60,360][1200,520]", el_id="item_more", clickable=True,
                    children=[_node("Text", "[100,400][900,480]", text="更多连接")],
                ),
            ]
            for text, top, bottom, el_id in self.home_extra:
                children.append(
                    _node(
                        "ListItem",
                        f"[60,{top}][1200,{bottom}]",
                        el_id=el_id,
                        clickable=True,
                        children=[_node("Text", f"[100,{top + 40}][900,{bottom - 40}]", text=text)],
                    )
                )
            return _node("RootNode", "[0,0][1260,2720]", bundle=b, ability=a, children=children)
        if self.state == "bluetooth_page":
            return _node(
                "RootNode", "[0,0][1260,2720]", bundle=b, ability=a,
                children=[
                    _node("Text", "[180,130][600,220]", text="蓝牙"),
                    _node(
                        "Toggle", "[980,320][1180,420]", el_id="toggle_bt",
                        text="蓝牙 开关", clickable=True,
                    ),
                ],
            )
        return _node("RootNode", "[0,0][1260,2720]", bundle=b, ability=a)

    def tap(self, x: int, y: int) -> None:
        self.history.append(f"TAP:{x},{y}")
        if self.state == "launcher":
            if 120 <= x <= 360 and 400 <= y <= 640:
                self.start_app("com.huawei.hmos.settings")
            return
        if self.state == "settings_home":
            if 360 <= y <= 520:
                self.state = "bluetooth_page"
                return
            for _text, top, bottom, el_id in self.home_extra:
                if top <= y <= bottom:
                    if el_id == "item_bt":
                        self.state = "bluetooth_page"
                    return

    def press_back(self) -> None:
        self.history.append("BACK")
        if self.state == "bluetooth_page":
            self.state = "settings_home"
        elif self.state == "settings_home":
            self.state = "launcher"
            self.foreground_bundle = self.LAUNCHER_BUNDLE


class ScriptedJev:
    def __init__(
        self,
        pick: str = "更多连接",
        *,
        abstain: bool = False,
        fail_times: int = 0,
    ) -> None:
        self.pick = pick
        self.abstain = abstain
        self.fail_times = fail_times
        self.calls: list[dict[str, Any]] = []

    def system_one(self, state: Any, questions: dict[str, Any], **kwargs: Any) -> JevResponse:
        self.calls.append({"state": state, "questions": questions})
        if self.fail_times > 0:
            self.fail_times -= 1
            from harmony_mobile_jev.cognition.jev_client import JevClientError

            raise JevClientError("jev timeout")
        if self.abstain:
            return JevResponse(
                model="scripted",
                choices={
                    "action": JevChoiceResult(
                        choice="BLOCKED", probabilities={"BLOCKED": 0.95}, confidence=0.95
                    )
                },
                input_tokens=11,
                latency_ms=11.0,
            )
        criteria: dict[str, str] = (questions.get("target") or {}).get("criteria") or {}
        picked: str | None = None
        for key, desc in criteria.items():
            if self.pick in desc:
                picked = key
                break
        if picked is None and criteria:
            picked = next(iter(criteria))
        choices: dict[str, JevChoiceResult] = {
            "action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.92}, confidence=0.92)
        }
        if picked is not None:
            choices["target"] = JevChoiceResult(
                choice=picked, probabilities={picked: 0.92}, confidence=0.92
            )
        return JevResponse(model="scripted", choices=choices, input_tokens=13, latency_ms=13.0)


class ScriptedManager:
    def __init__(self, turn_fn: Any | None = None) -> None:
        self.turn_fn = turn_fn
        self.calls: list[dict[str, Any]] = []

    def decide(self, **kwargs: Any) -> LLMDecision:
        self.calls.append(kwargs)
        if self.turn_fn is not None:
            return self.turn_fn(len(self.calls), kwargs)
        return LLMDecision(
            action="",
            reasoning="done",
            request_accomplished=True,
            answer="ok",
            input_tokens=10,
            output_tokens=5,
            latency_ms=20.0,
        )


def _index_of(screen_state: str, needle: str) -> int:
    for line in screen_state.splitlines():
        if needle in line:
            m = re.match(r"^\s*\[(\d+)\]", line)
            if m:
                return int(m.group(1))
    raise AssertionError(f"{needle} not found in screen_state:\n{screen_state}")


def _make_agent(
    driver: MockHarmonyDriver,
    jev: Any,
    llm: Any,
    *,
    max_steps: int = 8,
    danger_policy: str = "block",
    events: list[dict[str, Any]] | None = None,
) -> HarmonyMobileJevAgent:
    return HarmonyMobileJevAgent(
        driver=driver,
        jev_client=jev,
        llm_client=llm,
        brain="hybrid",
        max_steps=max_steps,
        step_delay_sec=0.0,
        execution_arch="manager",
        auto_launch_app=True,
        allow_ondemand_screenshots=False,
        checklist_mode=True,
        danger_policy=danger_policy,
        on_event=(events.append if events is not None else None),
    )


class TestChecklistLoop(unittest.TestCase):
    def test_simple_task_zero_llm_single_item(self) -> None:
        events: list[dict[str, Any]] = []
        jev = ScriptedJev(pick="更多连接")
        llm = ScriptedManager()
        agent = _make_agent(ChecklistDriver(), jev, llm, events=events)
        res = agent.run_goal("打开设置进入 蓝牙 页面")
        self.assertTrue(res.success)
        self.assertEqual(res.stop_reason, "goal_completed")
        self.assertEqual(len(llm.calls), 0)
        self.assertEqual(len(jev.calls), 1)
        m = res.metrics
        self.assertEqual(m["mode"], "manager_checklist")
        self.assertEqual(m["steps_total"], 2)
        self.assertEqual(m["jev_steps"], 1)
        self.assertEqual(m["llm_manager_calls"], 0)
        self.assertEqual(m["llm_executor_steps"], 0)
        self.assertEqual(m["items_total"], 1)
        self.assertEqual(m["items_ticked_by_rule"], 1)
        self.assertEqual(m["false_ticks"], 0)
        self.assertEqual(m["missed_ticks"], 0)
        self.assertTrue(m["jev_only_success"])
        self.assertIn("metrics", res.to_dict())
        types = [e["type"] for e in events]
        for needed in ("checklist_created", "checklist_item_ticked", "jev_response", "executor_action"):
            self.assertIn(needed, types)
        self.assertNotIn("manager_response", types)

    def test_manager_checklist_init_and_final_review(self) -> None:
        events: list[dict[str, Any]] = []
        jev = ScriptedJev(pick="更多连接")

        def turn_fn(turn_no: int, kwargs: dict[str, Any]) -> LLMDecision:
            if turn_no == 1:
                return LLMDecision(
                    action="",
                    reasoning="init checklist",
                    checklist=[
                        {"intent": "点击更多连接", "tick_rule": {"type": "left_screen"}},
                        {"intent": "打开蓝牙页", "tick_rule": {"type": "text_visible", "text": "蓝牙"}},
                    ],
                    input_tokens=30,
                    output_tokens=20,
                    latency_ms=50.0,
                )
            return LLMDecision(
                action="",
                reasoning="all done",
                request_accomplished=True,
                answer="蓝牙页面已打开",
                input_tokens=20,
                output_tokens=8,
                latency_ms=30.0,
            )

        llm = ScriptedManager(turn_fn)
        agent = _make_agent(ChecklistDriver(), jev, llm, events=events)
        res = agent.run_goal("打开设置进入 蓝牙 页面并查看开关")
        self.assertTrue(res.success)
        self.assertEqual(len(llm.calls), 2)
        self.assertTrue(llm.calls[0].get("checklist_mode"))
        self.assertIn("reason=init", llm.calls[0].get("escalation_note", "") or "")
        self.assertIn("点击更多连接", llm.calls[1].get("checklist_text", "") or "")
        self.assertIn("final_review", llm.calls[1].get("escalation_note", "") or "")
        m = res.metrics
        self.assertEqual(m["steps_total"], 2)
        self.assertEqual(m["jev_steps"], 1)
        self.assertEqual(m["llm_manager_calls"], 2)
        self.assertEqual(m["llm_executor_steps"], 0)
        self.assertEqual(m["items_total"], 2)
        self.assertEqual(m["items_ticked_by_rule"], 2)
        self.assertFalse(m["jev_only_success"])
        types = [e["type"] for e in events]
        self.assertIn("checklist_created", types)
        self.assertIn("manager_response", types)

    def test_final_review_action_executes_and_re_reviews(self) -> None:
        jev = ScriptedJev(pick="更多连接")

        def turn_fn(turn_no: int, kwargs: dict[str, Any]) -> LLMDecision:
            if turn_no == 1:
                return LLMDecision(
                    action="",
                    reasoning="init",
                    checklist=[{"intent": "点击更多连接", "tick_rule": {"type": "left_screen"}}],
                    input_tokens=10,
                    output_tokens=5,
                )
            if turn_no == 2:
                return LLMDecision(
                    action="BACK",
                    reasoning="go back once",
                    input_tokens=10,
                    output_tokens=5,
                    latency_ms=15.0,
                )
            return LLMDecision(
                action="",
                reasoning="done",
                request_accomplished=True,
                answer="ok",
                input_tokens=10,
                output_tokens=5,
            )

        llm = ScriptedManager(turn_fn)
        driver = ChecklistDriver()
        agent = _make_agent(driver, jev, llm)
        res = agent.run_goal("打开设置进入 蓝牙 页面并查看开关")
        self.assertTrue(res.success)
        self.assertEqual(len(llm.calls), 3)
        self.assertEqual(res.metrics["llm_manager_calls"], 3)
        self.assertGreaterEqual(res.metrics["llm_executor_steps"], 1)
        self.assertIn("BACK", driver.history)
        self.assertTrue(any(s.action.action.value == "BACK" for s in res.steps))

    def test_final_review_call_cap_terminates(self) -> None:
        jev = ScriptedJev(pick="更多连接")

        def turn_fn(turn_no: int, kwargs: dict[str, Any]) -> LLMDecision:
            if turn_no == 1:
                return LLMDecision(
                    action="",
                    reasoning="init",
                    checklist=[{"intent": "点击更多连接", "tick_rule": {"type": "left_screen"}}],
                )
            return LLMDecision(action="WAIT", reasoning="still checking", latency_ms=10.0)

        llm = ScriptedManager(turn_fn)
        agent = _make_agent(ChecklistDriver(), jev, llm, max_steps=10)
        res = agent.run_goal("打开设置进入 蓝牙 页面并查看开关")
        self.assertFalse(res.success)
        self.assertEqual(res.stop_reason, "final_review_exhausted")
        self.assertEqual(len(llm.calls), 5)  # init + 4 final_review calls
        self.assertEqual(res.metrics["llm_manager_calls"], 5)

    def test_blocked_escalates_per_item_and_resumes_jev_flow(self) -> None:
        events: list[dict[str, Any]] = []
        jev = ScriptedJev(abstain=True)

        def turn_fn(turn_no: int, kwargs: dict[str, Any]) -> LLMDecision:
            if turn_no == 1:
                return LLMDecision(
                    action="",
                    reasoning="init",
                    checklist=[{"intent": "点击更多连接", "tick_rule": {"type": "left_screen"}}],
                    input_tokens=10,
                    output_tokens=5,
                )
            if turn_no == 2:
                idx = _index_of(kwargs.get("screen_state", ""), "更多连接")
                return LLMDecision(
                    action="TAP", target_index=idx, reasoning="manager rescue tap",
                    input_tokens=10, output_tokens=5, latency_ms=15.0,
                )
            return LLMDecision(
                action="", reasoning="done", request_accomplished=True, answer="ok",
                input_tokens=10, output_tokens=5,
            )

        llm = ScriptedManager(turn_fn)
        agent = _make_agent(ChecklistDriver(), jev, llm, events=events)
        res = agent.run_goal("打开设置进入 蓝牙 页面并查看开关")
        self.assertTrue(res.success)
        self.assertEqual(len(jev.calls), 2)
        self.assertEqual(len(llm.calls), 3)
        m = res.metrics
        self.assertEqual(m["escalations"].get("blocked"), 2)
        self.assertEqual(m["llm_executor_steps"], 1)
        esc_events = [e for e in events if e["type"] == "checklist_item_escalated"]
        self.assertEqual(len(esc_events), 2)
        self.assertTrue(esc_events[-1]["owned"])
        self.assertNotIn("backend_fallback", [e["type"] for e in events])

    def test_mismatch_blocked_prevents_unrelated_tap(self) -> None:
        events: list[dict[str, Any]] = []
        driver = ChecklistDriver(home_extra=[("蓝牙与设备", 540, 700, "item_bt")])
        jev = ScriptedJev(pick="更多连接")

        def turn_fn(turn_no: int, kwargs: dict[str, Any]) -> LLMDecision:
            if turn_no == 1:
                return LLMDecision(
                    action="",
                    reasoning="init",
                    checklist=[
                        {
                            "intent": '点击 "蓝牙" 相关页',
                            "tick_rule": {"type": "app_visited", "bundle": "com.ohos.sceneboard"},
                        }
                    ],
                )
            return LLMDecision(action="", reasoning="noop", latency_ms=10.0)

        llm = ScriptedManager(turn_fn)
        agent = _make_agent(driver, jev, llm, max_steps=1, events=events)
        res = agent.run_goal("打开设置进入 蓝牙 页面并查看开关")
        self.assertFalse(res.success)
        self.assertEqual(res.stop_reason, "max_steps_reached")
        mismatch = [e for e in events if e["type"] == "mismatch_blocked"]
        self.assertEqual(len(mismatch), 1)
        self.assertGreater(mismatch[0]["matched_candidates"], 0)
        self.assertEqual(res.metrics["escalations"].get("mismatch_blocked"), 1)
        self.assertFalse(any(h.startswith("TAP:") for h in driver.history))

    def test_danger_block_and_record_only(self) -> None:
        driver = ChecklistDriver(home_extra=[("删除全部", 720, 880, "item_del")])

        def build_agent(policy: str, events: list[dict[str, Any]]) -> HarmonyMobileJevAgent:
            def turn_fn(turn_no: int, kwargs: dict[str, Any]) -> LLMDecision:
                if turn_no == 1:
                    return LLMDecision(
                        action="",
                        reasoning="init",
                        checklist=[
                            {
                                "intent": '点击 "删除全部" 按钮',
                                "tick_rule": {"type": "left_screen"},
                            }
                        ],
                    )
                return LLMDecision(action="", reasoning="noop", latency_ms=10.0)

            return _make_agent(
                driver,
                ScriptedJev(pick="删除全部"),
                ScriptedManager(turn_fn),
                max_steps=1,
                danger_policy=policy,
                events=events,
            )

        events_block: list[dict[str, Any]] = []
        agent_block = build_agent("block", events_block)
        res_block = agent_block.run_goal("打开设置进入 蓝牙 页面并查看开关")
        danger_ev = [e for e in events_block if e["type"] == "danger_blocked"]
        self.assertEqual(len(danger_ev), 1)
        self.assertEqual(danger_ev[0]["policy"], "block")
        self.assertEqual(danger_ev[0]["keyword"], "删除")
        self.assertEqual(res_block.metrics["escalations"].get("danger_blocked"), 1)
        self.assertFalse(any(h.startswith("TAP:") for h in driver.history))

        driver2 = ChecklistDriver(home_extra=[("删除全部", 720, 880, "item_del")])
        events_record: list[dict[str, Any]] = []

        def turn_fn_record(turn_no: int, kwargs: dict[str, Any]) -> LLMDecision:
            if turn_no == 1:
                return LLMDecision(
                    action="",
                    reasoning="init",
                    checklist=[
                        {
                            "intent": '点击 "删除全部" 按钮',
                            "tick_rule": {"type": "left_screen"},
                        }
                    ],
                )
            return LLMDecision(action="", reasoning="noop", latency_ms=10.0)

        agent_record = _make_agent(
            driver2,
            ScriptedJev(pick="删除全部"),
            ScriptedManager(turn_fn_record),
            max_steps=1,
            danger_policy="record_only",
            events=events_record,
        )
        agent_record.run_goal("打开设置进入 蓝牙 页面并查看开关")
        rec_ev = [e for e in events_record if e["type"] == "danger_blocked"]
        self.assertEqual(len(rec_ev), 1)
        self.assertEqual(rec_ev[0]["policy"], "record_only")
        self.assertTrue(any(h.startswith("TAP:") for h in driver2.history))

    def test_manager_init_failed_when_no_checklist(self) -> None:
        jev = ScriptedJev()
        llm = ScriptedManager(
            lambda turn_no, kwargs: LLMDecision(
                action="", reasoning="just talk", subgoal="点击设置", input_tokens=5, output_tokens=2
            )
        )
        agent = _make_agent(ChecklistDriver(), jev, llm, max_steps=3)
        res = agent.run_goal("打开设置进入 蓝牙 页面并查看开关")
        self.assertFalse(res.success)
        self.assertEqual(res.stop_reason, "manager_init_failed")

    def test_no_progress_gate_escalates_and_counts_missed_tick(self) -> None:
        events: list[dict[str, Any]] = []
        driver = ChecklistDriver(
            home_extra=[("其它一", 720, 880, "item_o1"), ("其它二", 900, 1060, "item_o2")]
        )

        def turn_fn(turn_no: int, kwargs: dict[str, Any]) -> LLMDecision:
            if turn_no == 1:
                return LLMDecision(
                    action="",
                    reasoning="init",
                    checklist=[{"intent": "点击其它", "tick_rule": {"type": "text_visible", "text": "蓝牙"}}],
                    input_tokens=5,
                    output_tokens=2,
                )
            return LLMDecision(
                action="",
                reasoning="manager accepts after repeated failures",
                request_accomplished=True,
                answer="ok",
                input_tokens=5,
                output_tokens=2,
            )

        jev = ScriptedJev(pick="其它")
        llm = ScriptedManager(turn_fn)
        agent = _make_agent(driver, jev, llm, max_steps=8, events=events)
        res = agent.run_goal("打开设置进入 蓝牙 页面并查看开关")
        self.assertTrue(res.success)
        self.assertEqual(res.metrics["escalations"].get("no_progress"), 1)
        self.assertEqual(res.metrics["jev_steps"], 2)
        self.assertEqual(res.metrics["missed_ticks"], 1)
        self.assertEqual(len(llm.calls), 2)

    def test_circuit_breaker_checklist_mode_only_trips_on_transport_errors(self) -> None:
        agent = _make_agent(ChecklistDriver(), ScriptedJev(), ScriptedManager())
        state = RunState(goal="g", checklist_mode=True)
        state.metrics = {"llm_manager_calls": 0}
        state.active_backend = "jev"
        state.consecutive_abstains = 5
        state.consecutive_jev_failures = 0
        _maybe_trip_circuit_breaker(agent, state=state, step_num=1)
        self.assertEqual(state.active_backend, "jev")
        self.assertFalse(state.fallback_locked)

        state.consecutive_jev_failures = 3
        _maybe_trip_circuit_breaker(agent, state=state, step_num=2)
        self.assertEqual(state.active_backend, "llm")
        self.assertTrue(state.fallback_locked)

    def test_guard_blocked_escalates_immediately_without_wait_loop(self) -> None:
        driver = ChecklistDriver()
        driver.start_app("com.huawei.hmos.settings")
        # Return BACK so NavigationGuard blocks at settings root; it should escalate after 1 blocked step.
        jev = ScriptedJev(pick="BACK")

        def choose_back(state: Any, questions: dict[str, Any], **kwargs: Any) -> JevResponse:
            jev.calls.append({"state": state, "questions": questions})
            return JevResponse(
                model="jev",
                choices={
                    "action": JevChoiceResult(choice="BACK", probabilities={"BACK": 0.9}, confidence=0.9)
                },
                input_tokens=10,
                latency_ms=10.0,
            )

        jev.system_one = choose_back  # type: ignore[method-assign]
        calls: list[dict[str, Any]] = []

        def mgr_fn(turn_no: int, kwargs: dict[str, Any]) -> LLMDecision:
            calls.append(kwargs)
            if turn_no == 1:
                return LLMDecision(
                    action="",
                    reasoning="init",
                    checklist=[{"intent": "进入蓝牙页", "tick_rule": {"type": "left_screen"}}],
                    input_tokens=5,
                    output_tokens=2,
                )
            return LLMDecision(
                action="",
                reasoning="abort after guard_blocked",
                request_accomplished=True,
                answer="done",
                input_tokens=5,
                output_tokens=2,
            )

        agent = _make_agent(driver, jev, ScriptedManager(mgr_fn), max_steps=6)
        res = agent.run_goal("打开设置并记录当前蓝牙连接设备")
        self.assertTrue(res.success)
        # Step 1 triggers NavigationGuard block; step 2 escalates immediately instead of calling Jev again.
        self.assertEqual(len(jev.calls), 1)
        self.assertEqual(res.metrics["escalations"].get("guard_blocked"), 1)
        self.assertEqual(len(calls), 2)

    def test_audit_runner_honors_256_candidate_and_focus_env_overrides(self) -> None:
        import os
        from unittest.mock import patch

        class DenseAuditDriver(MockHarmonyDriver):
            def dump_layout(self) -> dict[str, Any]:
                items = [
                    _node(
                        "ListItem",
                        f"[{20 + (i % 3) * 400},{240 + (i // 3) * 70}][{400 + (i % 3) * 400},{300 + (i // 3) * 70}]",
                        el_id=f"item_{i}",
                        clickable=True,
                        children=[
                            _node(
                                "Text",
                                f"[{30 + (i % 3) * 400},{245 + (i // 3) * 70}][{390 + (i % 3) * 400},{295 + (i // 3) * 70}]",
                                text=f"入口{i}",
                            )
                        ],
                    )
                    for i in range(90)
                ]
                return _node("RootNode", "[0,0][1260,2720]", bundle="com.demo.harmonyshop", children=items)

        seen_target_counts: list[int] = []
        seen_goals: list[str] = []

        class CaptureAuditJev(ScriptedJev):
            def system_one(self, state: Any, questions: dict[str, Any], **kwargs: Any) -> JevResponse:
                seen_target_counts.append(len((questions.get("target") or {}).get("criteria") or {}))
                seen_goals.append(str((questions.get("action") or {}).get("instructions") or ""))
                return JevResponse(
                    model="jev",
                    choices={
                        "action": JevChoiceResult(choice="BACK", probabilities={"BACK": 0.9}, confidence=0.9)
                    },
                    input_tokens=10,
                    latency_ms=10.0,
                )

        with patch.dict(
            os.environ,
            {"HMJEV_JEV_MAX_CANDIDATES": "256", "HMJEV_JEV_MAX_ELEMENTS": "80", "HMJEV_AUDIT_FOCUS": "剪贴板 搜索"},
            clear=False,
        ):
            agent = HarmonyMobileJevAgent(
                driver=DenseAuditDriver(scenario="compliant"),
                jev_client=CaptureAuditJev(),
                brain="jev",
                max_steps=1,
                step_delay_sec=0.0,
            )
            res = agent.run_security_audit(bundle_name="com.demo.harmonyshop")
        self.assertEqual(len(res.steps), 1)
        self.assertGreater(seen_target_counts[0], 50)
        self.assertIn("剪贴板", seen_goals[0])


class TestChecklistSwitchOff(unittest.TestCase):
    def test_default_agent_keeps_old_behavior_without_flag(self) -> None:
        # Sanity: with checklist_mode left off, the classifier path is unchanged.
        self.assertFalse(HarmonyMobileJevAgent(driver=ChecklistDriver(), jev_client=ScriptedJev(),
                                               llm_client=ScriptedManager(), brain="hybrid").checklist_mode)


if __name__ == "__main__":
    unittest.main()
