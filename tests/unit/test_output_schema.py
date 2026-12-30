"""Tests for Mobilerun-aligned LLM output schemas, role budgets, targeted repair, and pre-escalation."""

from __future__ import annotations

import unittest
from typing import Any

from harmony_mobile_jev.cognition.jev_client import MockJevClient
from harmony_mobile_jev.cognition.llm_client import GenerativeLLMClient, LLMClientError, LLMDecision, MockLLMClient, _build_user_prompt
from harmony_mobile_jev.cognition.output_schema import (
    OutputValidationError,
    build_mobile_action_tool,
    resolve_output_token_budget,
    validate_and_sanitize_decision,
)
from harmony_mobile_jev.execution.drivers.mock_driver import MockHarmonyDriver
from harmony_mobile_jev.runtime import HarmonyMobileJevAgent


class TestMobilerunOutputConstraints(unittest.TestCase):
    def test_role_scoped_output_token_budgets(self) -> None:
        self.assertEqual(resolve_output_token_budget(mode="goal", role="executor", has_plan=False), 256)
        self.assertEqual(resolve_output_token_budget(mode="goal", role="manager", has_plan=True), 400)
        self.assertEqual(resolve_output_token_budget(mode="audit", role="executor", has_plan=False), 480)

    def test_validator_rejects_invalid_index_missing_text_and_premature_done(self) -> None:
        with self.assertRaises(OutputValidationError):
            validate_and_sanitize_decision(
                {"action": "TAP", "target_index": 99, "reasoning": "tap invalid"},
                mode="goal",
                role="executor",
                has_plan=False,
                valid_indices={0, 1, 2},
            )

        with self.assertRaises(OutputValidationError):
            validate_and_sanitize_decision(
                {"action": "TYPE_TEXT", "target_index": 1, "text": "", "reasoning": "empty"},
                mode="goal",
                role="executor",
                has_plan=False,
                valid_indices={0, 1, 2},
            )

        done_ok = validate_and_sanitize_decision(
            {"action": "DONE", "reasoning": "goal already achieved on screen"},
            mode="goal",
            role="manager",
            has_plan=True,
            plan_steps=[{"id": 1, "kind": "write", "intent": "写入备忘录", "status": "pending"}],
        )
        self.assertEqual(done_ok["action"], "DONE")
        self.assertEqual(done_ok["handoff"], "jev")

        # Premature DONE while an input/navigate step is in_progress and later steps remain pending must be rejected
        with self.assertRaises(OutputValidationError):
            validate_and_sanitize_decision(
                {"action": "DONE", "reasoning": "hallucinated done from keyboard clipboard bar"},
                mode="goal",
                role="manager",
                has_plan=True,
                plan_steps=[
                    {"id": 2, "kind": "input", "intent": "输入如何看待华为手机", "status": "in_progress"},
                    {"id": 3, "kind": "navigate", "intent": "打开第一个回答", "status": "pending"},
                    {"id": 4, "kind": "extract", "intent": "读取第一句话", "status": "pending"},
                ],
            )

        clean = validate_and_sanitize_decision(
            {
                "action": "TAP",
                "target_index": 1,
                "reasoning": "x" * 150,
                "replan": [{"kind": "navigate", "intent": "should be stripped"}],
                "step_status": "done",
                "memory": ["a", "b", "c", "d", "e"],
            },
            mode="goal",
            role="executor",
            has_plan=False,
            valid_indices={0, 1, 2},
        )
        self.assertEqual(len(clean["reasoning"]), 80)
        self.assertEqual(clean["replan"], [])
        self.assertEqual(clean["step_status"], "")
        self.assertEqual(len(clean["memory"]), 4)

    def test_anthropic_native_tool_use_and_targeted_repair_loop(self) -> None:
        client = GenerativeLLMClient(provider="anthropic", api_key="sk-test", model="claude-test")
        sent_payloads: list[dict[str, Any]] = []
        responses = [
            # Attempt 0: returns invalid target_index=99 via tool_use
            (
                {
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu_1",
                            "name": "emit_mobile_action",
                            "input": {"action": "TAP", "target_index": 99, "reasoning": "bad index"},
                        }
                    ],
                    "usage": {"input_tokens": 100, "cache_read_input_tokens": 400, "output_tokens": 35},
                },
                {},
            ),
            # Attempt 1: targeted repair fixes index to 1
            (
                {
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu_2",
                            "name": "emit_mobile_action",
                            "input": {"action": "TAP", "target_index": 1, "reasoning": "tap settings"},
                        }
                    ],
                    "usage": {"input_tokens": 120, "cache_read_input_tokens": 400, "output_tokens": 30},
                },
                {},
            ),
        ]

        def fake_post(url: str, payload: dict[str, Any], headers: dict[str, str]):
            sent_payloads.append(payload)
            return responses.pop(0)

        client._post_json = fake_post  # type: ignore[method-assign]
        dec = client.decide(
            mode="goal",
            goal="打开设置",
            screen_state="Bundle: com.ohos.sceneboard\nElements (2):\n  [0] Text '时钟'\n  [1] Column(click) '设置'",
            recent_actions=[],
            role="executor",
        )
        self.assertEqual(len(sent_payloads), 2)
        self.assertEqual(sent_payloads[0]["max_tokens"], 256)
        self.assertEqual(sent_payloads[0]["tool_choice"], {"type": "tool", "name": "emit_mobile_action"})
        self.assertIn("[Output Repair 1/2]", sent_payloads[1]["messages"][0]["content"])
        self.assertIn("target_index=99", sent_payloads[1]["messages"][0]["content"])
        self.assertEqual(dec.action, "TAP")
        self.assertEqual(dec.target_index, 1)
        self.assertEqual(dec.input_tokens, 1020)
        self.assertEqual(dec.output_tokens, 65)

    def test_pre_escalation_skips_wasted_jev_call_on_visual_fallback(self) -> None:
        class SpyJev(MockJevClient):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def system_one(self, state, questions, **kwargs):
                self.calls += 1
                return super().system_one(state, questions, **kwargs)

        class WebViewOnlyDriver(MockHarmonyDriver):
            def get_foreground_app(self):
                return ("com.example.h5", "WebAbility")

            def dump_layout(self):
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {
                            "attributes": {"type": "Web", "bounds": "[0,120][1260,2600]"},
                            "children": [],
                        }
                    ],
                }

        class ChecklistBlindSpotLLM(MockLLMClient):
            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                esc_note = str(kwargs.get("escalation_note") or "")
                if "blind_spot" in esc_note:
                    return LLMDecision(action="TAP", tap_xy=(600, 1200), reasoning="visual_fallback tap")
                return LLMDecision(
                    action="",
                    reasoning="init checklist",
                    checklist=[{"id": 1, "intent": "点击确认按钮"}],
                )

        jev = SpyJev()
        llm = ChecklistBlindSpotLLM()
        agent = HarmonyMobileJevAgent(
            driver=WebViewOnlyDriver(),
            jev_client=jev,
            llm_client=llm,
            brain="hybrid",
            checklist_mode=True,
            max_steps=2,
            step_delay_sec=0.0,
            auto_launch_app=False,
        )
        res = agent.run_goal("完成H5页面确认")
        # Visual fallback screen skips Jev HTTP call and routes directly to Manager LLM
        self.assertEqual(jev.calls, 0)
        self.assertGreater(llm.call_count, 0)
        self.assertTrue(any("visual_fallback" in s.action.note for s in res.steps))

    def test_openai_tool_rejection_falls_back_to_strict_json_and_clamps(self) -> None:
        client = GenerativeLLMClient(provider="openai", api_key="sk-test", model="gpt-test")
        calls: list[dict[str, Any]] = []

        def fake_post(url: str, payload: dict[str, Any], headers: dict[str, str]):
            calls.append(payload)
            if "tools" in payload:
                raise LLMClientError("LLM HTTP 400 from endpoint: unsupported parameter 'tools'")
            return (
                {
                    "choices": [
                        {
                            "message": {
                                "content": '{"action": "BACK", "reasoning": "return to home", "handoff": "jev"}'
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 210, "completion_tokens": 18},
                },
                {},
            )

        client._post_json = fake_post  # type: ignore[method-assign]
        dec = client.decide(
            mode="goal",
            goal="返回上一页",
            screen_state="Bundle: com.huawei.hmos.settings\nElements (1):\n  [0] Text '设置'",
            recent_actions=[],
            role="executor",
        )
        self.assertTrue(client._tools_rejected)
        self.assertEqual(len(calls), 2)
        self.assertNotIn("tools", calls[1])
        self.assertEqual(dec.action, "BACK")

    def test_flat_prompt_and_conditional_tool_schema_prune_bloat(self) -> None:
        prompt = _build_user_prompt(
            mode="goal",
            goal="查看版本并写入备忘录",
            screen_state="Foreground: com.huawei.hmos.settings\nElements:\n  [0] Text 'HarmonyOS 7.0.0'",
            recent_actions=[{"step": 1, "src": "jev", "act": "TAP", "idx": 2, "ok": True}],
            installed_apps=None,
            hybrid_hint="",
            working_memory=["版本=HarmonyOS 7.0.0"],
            plan_steps=[{"id": 1, "kind": "navigate", "intent": "进关于本机", "status": "done", "result": "ok"}],
        )
        self.assertIn("Plan: [✓] #1(navigate)", prompt)
        self.assertIn("Memory: 版本=HarmonyOS 7.0.0", prompt)
        self.assertIn("Recent: #1 jev TAP[2] -> ok", prompt)
        self.assertNotIn('"status": "done"', prompt)

        tool = build_mobile_action_tool(
            mode="goal",
            role="executor",
            has_plan=False,
            allow_tap_xy=False,
            allow_app_launch=False,
        )
        props = tool["input_schema"]["properties"]
        self.assertNotIn("tap_xy", props)
        self.assertNotIn("bundle_name", props)

    def test_jev_omits_arrived_question_and_editable_nav_auto_advances(self) -> None:
        class SearchFlowDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.page = "home"
                self.typed = ""

            def get_foreground_app(self):
                return ("com.demo.shop", "MainAbility")

            def dump_layout(self):
                if self.page == "home":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {"attributes": {"type": "Row", "text": "搜索框", "clickable": True, "bounds": "[100,180][1100,260]"}, "children": []},
                        ],
                    }
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {"attributes": {"type": "TextInput", "text": self.typed, "bounds": "[100,180][960,260]"}, "children": []},
                    ],
                }

            def tap(self, x: int, y: int) -> None:
                if self.page == "home":
                    self.page = "input"

            def input_text(self, x: int, y: int, text: str, *, clear: bool = False, submit: bool = False) -> None:
                self.typed = text
                self.page = "done"

        class SpyNoArrivedJev(MockJevClient):
            def __init__(self) -> None:
                super().__init__()
                self.question_keys: list[set[str]] = []

            def system_one(self, state, questions, **kwargs):
                self.question_keys.append(set(questions.keys()))
                return super().system_one(state, questions, **kwargs)

        class ChecklistWriteLLM(MockLLMClient):
            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                if self.call_count == 1:
                    return LLMDecision(
                        action="",
                        reasoning="创建搜索清单",
                        checklist=[
                            {
                                "id": 1,
                                "intent": "点击搜索框进入搜索页",
                                "tick_rule": {"type": "left_screen"},
                            },
                            {
                                "id": 2,
                                "intent": "在输入框中输入\"耳机\"并提交",
                                "tick_rule": {"type": "input_filled", "text": "耳机"},
                            },
                        ],
                    )
                return LLMDecision(
                    action="TYPE_TEXT",
                    target_index=0,
                    text="耳机",
                    submit=True,
                    reasoning="输入并搜索耳机",
                )

        class PickFirstJev(SpyNoArrivedJev):
            def system_one(self, state, questions, **kwargs):
                self.question_keys.append(set(questions.keys()))
                tgt_c = questions.get("target", {}).get("criteria", {})
                if tgt_c and "TAP" in questions.get("action", {}).get("criteria", {}):
                    from harmony_mobile_jev.core.models import JevChoiceResult, JevResponse

                    k = next(iter(tgt_c))
                    return JevResponse(
                        model="mock",
                        choices={
                            "action": JevChoiceResult("TAP", {"TAP": 0.9}, 0.9),
                            "target": JevChoiceResult(k, {k: 0.9}, 0.9),
                        },
                        input_tokens=40,
                    )
                if "TYPE_TEXT" in questions.get("action", {}).get("criteria", {}):
                    from harmony_mobile_jev.core.models import JevChoiceResult, JevResponse

                    return JevResponse(
                        model="mock",
                        choices={"action": JevChoiceResult("TYPE_TEXT", {"TYPE_TEXT": 0.9}, 0.9)},
                        input_tokens=40,
                    )
                return super().system_one(state, questions, **kwargs)

        jev = PickFirstJev()
        llm = ChecklistWriteLLM()
        drv = SearchFlowDriver()
        agent = HarmonyMobileJevAgent(
            driver=drv,
            jev_client=jev,
            llm_client=llm,
            brain="hybrid",
            checklist_mode=True,
            auto_launch_app=False,
            max_steps=4,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("搜索耳机")
        self.assertGreaterEqual(len(res.steps), 2)
        # `arrived` question omitted to save Jev tokens
        self.assertTrue(all("arrived" not in qs for qs in jev.question_keys))
        self.assertEqual(res.steps[0].action.source, "jev")
        self.assertEqual(res.steps[1].action.action.value, "TYPE_TEXT")
        self.assertEqual(drv.typed, "耳机")

    def test_thinking_starvation_empty_output_recovers_with_headroom_and_tool_fallback(self) -> None:
        client = GenerativeLLMClient(provider="anthropic", api_key="sk-test", model="MiniMax-M2.5")
        calls: list[dict[str, Any]] = []
        responses = [
            # Attempt 0: thinking eats max_tokens=256 -> empty text/tool_use
            (
                {
                    "content": [{"type": "thinking", "thinking": "long internal reasoning..."}],
                    "stop_reason": "max_tokens",
                    "usage": {"input_tokens": 200, "output_tokens": 256},
                },
                {},
            ),
            # Attempt 1: bumped max_tokens=1536 succeeds cleanly with tool_use
            (
                {
                    "content": [
                        {"type": "thinking", "thinking": "brief"},
                        {
                            "type": "tool_use",
                            "id": "tu_ok",
                            "name": "emit_mobile_action",
                            "input": {"action": "TAP", "target_index": 0, "reasoning": "点击关闭开屏"},
                        },
                    ],
                    "stop_reason": "tool_use",
                    "usage": {"input_tokens": 200, "output_tokens": 60},
                },
                {},
            ),
        ]

        def fake_post(url: str, payload: dict[str, Any], headers: dict[str, str]):
            calls.append(payload)
            return responses.pop(0)

        client._post_json = fake_post  # type: ignore[method-assign]
        dec = client.decide(
            mode="goal",
            goal="打开闲鱼",
            screen_state="Foreground: com.taobao.idlefish4ohos\nElements:\n  [0] Text(click) '跳过'",
            recent_actions=[],
            role="executor",
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["max_tokens"], 256)
        self.assertEqual(calls[1]["max_tokens"], 1536)
        self.assertTrue(client._model_uses_thinking)
        self.assertEqual(dec.action, "TAP")
        self.assertEqual(dec.target_index, 0)

    def test_non_keyboard_selections_coerced_to_navigate_and_unconfirmed_done_rejected(self) -> None:
        from harmony_mobile_jev.cognition.planner import PlanStep, StepKind
        from harmony_mobile_jev.cognition.router import WorkingMemory
        from harmony_mobile_jev.core.models import Bounds, NormalizedScreen, UIElement
        from harmony_mobile_jev.runtime.loop_finalize import (
            screen_matches_completion_cues as _screen_matches_completion_cues,
        )

        st_pick = PlanStep.from_dict({"kind": "input", "intent": "选择明天入住", "input_text": "明天"}, 1)
        self.assertEqual(st_pick.kind, StepKind.NAVIGATE)
        self.assertIsNone(st_pick.input_text)

        dec_replan = validate_and_sanitize_decision(
            {
                "action": "TAP",
                "target_index": 0,
                "replan": [
                    {"kind": "input", "intent": "打开日历选择下周五", "input_text": "下周五"},
                    {"kind": "input", "intent": "搜索\"全季酒店\"", "input_text": "全季酒店"},
                ],
                "reasoning": "先选日期再搜索",
            },
            mode="goal",
            role="manager",
            has_plan=True,
            valid_indices={0},
        )
        self.assertEqual(dec_replan["replan"][0]["kind"], "navigate")
        self.assertIsNone(dec_replan["replan"][0]["input_text"])
        self.assertEqual(dec_replan["replan"][1]["kind"], "input")

        wm = WorkingMemory()
        wm.bind_texts({"日期": "下周五"})
        self.assertIsNone(wm.resolve_text_binding("在搜索框输入关键词"))

        with self.assertRaises(OutputValidationError):
            validate_and_sanitize_decision(
                {
                    "action": "DONE",
                    "step_status": "done",
                    "reasoning": "已读取全季酒店价格，但页面未确认入住日期为下周五（需在日期栏选下周五）。",
                },
                mode="goal",
                role="manager",
                has_plan=True,
            )

        scr = NormalizedScreen(
            elements=[
                UIElement(0, "Row", "全季酒店 ¥381起", "", "", Bounds(40, 400, 1200, 600), True, False, False),
            ],
            fingerprint="fp_hotel",
            foreground_bundle="com.demo.hotel",
        )
        self.assertFalse(
            _screen_matches_completion_cues(
                scr,
                done_when="日期栏显示下周五",
                goal_subject="全季酒店",
                goal="看下全季酒店最低价格",
            )
        )

    def test_schema_sanitizes_done_when_and_text_bindings(self) -> None:
        dec = validate_and_sanitize_decision(
            {
                "action": "TAP",
                "target_index": 0,
                "subgoal": "进入回答页",
                "done_when": "出现回答正文",
                "text_bindings": [{"slot": "搜索词", "value": "鸿蒙智行"}],
                "handoff": "jev",
                "reasoning": "继续",
            },
            mode="goal",
            role="manager",
            has_plan=True,
            valid_indices={0},
        )
        self.assertEqual(dec["done_when"], "出现回答正文")
        self.assertEqual(dec["text_bindings"], {"搜索词": "鸿蒙智行"})

    def test_allow_app_launch_false_schema_validator_and_client(self) -> None:
        tool_exec = build_mobile_action_tool(
            mode="audit", role="executor", has_plan=False, allow_tap_xy=False, allow_app_launch=False
        )
        props = tool_exec["input_schema"]["properties"]
        self.assertNotIn("OPEN_APP", props["action"]["enum"])
        self.assertNotIn("bundle_name", props)

        with self.assertRaises(OutputValidationError) as ctx:
            validate_and_sanitize_decision(
                {"action": "OPEN_APP", "reasoning": "try launch"},
                mode="audit",
                role="executor",
                has_plan=False,
                valid_indices={0},
                allow_app_launch=False,
            )
        self.assertIn("allow_app_launch=False", str(ctx.exception))

        client = GenerativeLLMClient(provider="anthropic", api_key="sk-test", model="claude-test")
        sent_payloads: list[dict[str, Any]] = []

        def fake_post(url: str, payload: dict[str, Any], headers: dict[str, str]):
            del url, headers
            sent_payloads.append(payload)
            return (
                {
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu_wait",
                            "name": "emit_mobile_action",
                            "input": {"action": "WAIT", "reasoning": "stay in app"},
                        }
                    ],
                    "usage": {"input_tokens": 50, "output_tokens": 10},
                },
                {},
            )

        client._post_json = fake_post  # type: ignore[method-assign]
        client.decide(
            mode="audit",
            goal="审计目标",
            screen_state="Foreground: com.demo.shop\nElements:\n  [0] Button(click) \"首页\"",
            recent_actions=[],
            installed_apps=None,
            role="executor",
        )
        sent_tool = sent_payloads[0]["tools"][0]["input_schema"]["properties"]
        self.assertNotIn("OPEN_APP", sent_tool["action"]["enum"])
        self.assertNotIn("bundle_name", sent_tool)


if __name__ == "__main__":
    unittest.main()
