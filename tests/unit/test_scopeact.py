"""Tests for ScopeAct Delegation Contract & Candidate Actions Builder integrations."""

from __future__ import annotations

import unittest

from harmony_mobile_jev.cognition.jev_client import JevChoiceResult, JevResponse, MockJevClient
from harmony_mobile_jev.cognition.llm_client import LLMDecision, MockLLMClient
from harmony_mobile_jev.cognition.output_schema import validate_and_sanitize_decision, validate_and_sanitize_plan
from harmony_mobile_jev.cognition.planner import PlanState, StepKind
from harmony_mobile_jev.cognition.router import WorkingMemory
from harmony_mobile_jev.core.models import ActionType
from harmony_mobile_jev.execution.drivers.mock_driver import MockHarmonyDriver
from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent


class TestScopeActMechanisms(unittest.TestCase):
    def test_schema_sanitizes_done_when_and_text_bindings(self) -> None:
        plan_steps = validate_and_sanitize_plan(
            {
                "steps": [
                    {
                        "kind": "navigate",
                        "intent": "进入权限管理页",
                        "done_when": "权限列表可见",
                    }
                ]
            }
        )
        self.assertEqual(plan_steps[0]["done_when"], "权限列表可见")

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

    def test_text_bindings_ground_placeholder_input_and_drive_jev_type_text(self) -> None:
        class SearchBoxDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.foreground_bundle = "com.demo.note"
                self.state = "note_search"
                self.typed_values: list[str] = []

            def start_app(self, bundle_name: str, ability_name: str = "EntryAbility") -> None:
                self.foreground_bundle = bundle_name
                self.state = "note_search"

            def input_text(self, x: int, y: int, text: str, submit: bool = False) -> None:
                self.typed_values.append(text)
                super().input_text(x, y, text, submit=submit)

            def dump_layout(self):
                if self.state == "note_search":
                    return {
                        "attributes": {
                            "type": "RootNode",
                            "bounds": "[0,0][1260,2720]",
                            "bundleName": self.foreground_bundle,
                            "abilityName": "MainAbility",
                        },
                        "children": [
                            {
                                "attributes": {
                                    "type": "Text",
                                    "text": "待提取短信: 华为Mate70",
                                    "bounds": "[80,300][900,400]",
                                },
                                "children": [],
                            },
                            {
                                "attributes": {
                                    "type": "TextInput",
                                    "id": "search_box",
                                    "text": "",
                                    "clickable": True,
                                    "editable": True,
                                    "bounds": "[80,140][1180,240]",
                                },
                                "children": [],
                            },
                        ],
                    }
                return super().dump_layout()

        class BindPlannerLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [
                        {"kind": "extract", "intent": "提取短信关键词"},
                        {
                            "kind": "input",
                            "intent": "在搜索框输入关键词",
                            "input_text": "关键词",
                            "done_when": "已输入关键词",
                        },
                    ],
                    100,
                    40,
                    10.0,
                )

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                if self.call_count == 1:
                    return LLMDecision(
                        action="WAIT",
                        reasoning="已提取关键词",
                        memory=["关键词=华为Mate70"],
                        text_bindings={"关键词": "华为Mate70"},
                        step_status="done",
                        step_result="华为Mate70",
                        handoff="jev",
                    )
                return LLMDecision(action="DONE", reasoning="已完成搜索输入", step_status="done")

        class TypeTextJev(MockJevClient):
            def __init__(self) -> None:
                super().__init__()
                self.goals_seen: list[str] = []

            def system_one(self, state, questions, **kwargs):
                self.goals_seen.append(str(state.get("goal") or ""))
                acts = list(questions["action"]["criteria"].keys())
                if "TYPE_TEXT" in acts:
                    return JevResponse(
                        model="mock-jev",
                        choices={
                            "action": JevChoiceResult(
                                choice="TYPE_TEXT", probabilities={"TYPE_TEXT": 0.9}, confidence=0.9
                            )
                        },
                        input_tokens=80,
                        latency_ms=5.0,
                    )
                return JevResponse(
                    model="mock-jev",
                    choices={"action": JevChoiceResult(choice="DONE", probabilities={"DONE": 0.9}, confidence=0.9)},
                    input_tokens=80,
                    latency_ms=5.0,
                )

        driver = SearchBoxDriver()
        jev = TypeTextJev()
        llm = BindPlannerLLM()
        agent = HarmonyMobileJevAgent(
            driver=driver,
            jev_client=jev,
            llm_client=llm,
            brain="hybrid",
            auto_launch_app=False,
            max_steps=6,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开信息提取短信中的关键词，然后在搜索框输入该关键词进行搜索")
        self.assertTrue(res.success)
        self.assertEqual(driver.typed_values, ["华为Mate70"])
        self.assertTrue(any("已输入关键词" in g for g in jev.goals_seen))
        self.assertTrue(any(s.action.source == "jev" and s.action.action == ActionType.TYPE_TEXT for s in res.steps))

    def test_coord_hint_cached_from_llm_and_final_verification_triggered(self) -> None:
        mem = WorkingMemory()
        mem.add_coord_hint("com.demo.cam", "拍照快门", 630, 2350)
        self.assertEqual(mem.get_coord_hints("com.demo.cam"), [("拍照快门", 630, 2350)])

        class BlindCamDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.foreground_bundle = "com.demo.cam"
                self.taps: list[tuple[int, int]] = []
                self.shot_count = 0

            def tap(self, x: int, y: int) -> None:
                self.taps.append((x, y))
                self.shot_count += 1
                super().tap(x, y)

            def dump_layout(self):
                children = [
                    {
                        "attributes": {"type": "XComponent", "bounds": "[0,100][1260,2600]"},
                        "children": [],
                    }
                ]
                if self.shot_count >= 1:
                    children.append(
                        {
                            "attributes": {
                                "type": "Text",
                                "text": f"已拍照片#{self.shot_count}",
                                "bounds": "[40,40][400,90]",
                            },
                            "children": [],
                        }
                    )
                if self.shot_count >= 2:
                    children.append(
                        {
                            "attributes": {
                                "type": "Button",
                                "text": "确认",
                                "clickable": True,
                                "bounds": "[900,2300][1180,2420]",
                            },
                            "children": [],
                        }
                    )
                return {
                    "attributes": {
                        "type": "RootNode",
                        "bounds": "[0,0][1260,2720]",
                        "bundleName": self.foreground_bundle,
                        "abilityName": "MainAbility",
                    },
                    "children": children,
                }

        class ThreeStepPlannerLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [
                        {"kind": "navigate", "intent": "点击拍照按钮"},
                        {"kind": "navigate", "intent": "再次点击拍照按钮"},
                        {"kind": "navigate", "intent": "确认照片", "done_when": "已确认"},
                    ],
                    100,
                    40,
                    10.0,
                )

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                hint = str(kwargs.get("hybrid_hint") or "")
                if "final_verification" in hint:
                    return LLMDecision(action="DONE", reasoning="Final verified", step_status="done")
                return LLMDecision(
                    action="TAP",
                    tap_xy=(630, 2350),
                    reasoning="拍照快门",
                    step_status="done",
                    handoff="jev",
                )

        class CoordAndDoneJev(MockJevClient):
            def __init__(self) -> None:
                super().__init__()
                self.saw_coord_in_target = False

            def system_one(self, state, questions, **kwargs):
                t_crit = (questions.get("target") or {}).get("criteria") or {}
                if "xy0" in t_crit:
                    self.saw_coord_in_target = True
                acts = list(questions["action"]["criteria"].keys())
                # Step 2: 0 ArkUI elements + 1 cached coord -> Jev chooses TAP (auto-resolved to xy0)
                if "TAP" in acts and not t_crit and "DONE" not in acts:
                    return JevResponse(
                        model="mock-jev",
                        choices={"action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.9}, confidence=0.9)},
                        input_tokens=60,
                        latency_ms=5.0,
                    )
                return JevResponse(
                    model="mock-jev",
                    choices={"action": JevChoiceResult(choice="DONE", probabilities={"DONE": 0.9}, confidence=0.9)},
                    input_tokens=60,
                    latency_ms=5.0,
                )

        driver = BlindCamDriver()
        llm = ThreeStepPlannerLLM()
        jev = CoordAndDoneJev()
        agent = HarmonyMobileJevAgent(
            driver=driver,
            jev_client=jev,
            llm_client=llm,
            brain="hybrid",
            auto_launch_app=False,
            allow_ondemand_screenshots=False,
            max_steps=8,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开相机点击拍照两次，然后点击确认照片完成任务")
        self.assertTrue(res.success)
        # Step 1 LLM tap_xy=(630,2350), Step 2 Jev reused cached tap_xy=(630,2350), Step 4 LLM final_verification
        self.assertEqual(driver.taps, [(630, 2350), (630, 2350)])
        self.assertTrue(
            any(s.action.source == "jev" and s.action.tap_xy == (630, 2350) for s in res.steps)
        )
        self.assertTrue(any("final_verification" in s.action.note for s in res.steps))


if __name__ == "__main__":
    unittest.main()
