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

    def test_no_vision_disallows_tap_xy_and_fast_exits_zero_element_blind_screen(self) -> None:
        from harmony_mobile_jev.cognition.output_schema import OutputValidationError

        with self.assertRaises(OutputValidationError):
            validate_and_sanitize_decision(
                {"action": "TAP", "tap_xy": [630, 210], "reasoning": "guess"},
                mode="goal",
                role="manager",
                has_plan=True,
                allow_tap_xy=False,
            )

        class BlindZeroAfterTapDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.foreground_bundle = "com.demo.shop"
                self.in_blind = False
                self.backed = False

            def tap(self, x: int, y: int) -> None:
                self.in_blind = True
                super().tap(x, y)

            def press_back(self) -> None:
                self.in_blind = False
                self.backed = True

            def dump_layout(self):
                if self.in_blind:
                    return {
                        "attributes": {
                            "type": "RootNode",
                            "bounds": "[0,0][1260,2720]",
                            "bundleName": self.foreground_bundle,
                            "abilityName": "MainAbility",
                        },
                        "children": [
                            {"attributes": {"type": "XComponent", "bounds": "[0,0][1260,2720]"}, "children": []}
                        ],
                    }
                if self.backed:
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
                                    "type": "Button",
                                    "text": "生椰拿铁 ¥18",
                                    "clickable": True,
                                    "bounds": "[100,400][1100,560]",
                                },
                                "children": [],
                            }
                        ],
                    }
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
                                "type": "Button",
                                "text": "店铺详情",
                                "clickable": True,
                                "bounds": "[100,400][500,500]",
                            },
                            "children": [],
                        }
                    ],
                }

        class BlindJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                acts = list(questions["action"]["criteria"].keys())
                if "TAP" in acts and not self._step_tapped():
                    self.call_count += 1
                    return JevResponse(
                        model="mock-jev",
                        choices={"action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.9}, confidence=0.9)},
                        input_tokens=50,
                        latency_ms=5.0,
                    )
                return JevResponse(
                    model="mock-jev",
                    choices={"action": JevChoiceResult(choice="DONE", probabilities={"DONE": 0.9}, confidence=0.9)},
                    input_tokens=50,
                    latency_ms=5.0,
                )

            def _step_tapped(self) -> bool:
                return self.call_count > 0

        driver = BlindZeroAfterTapDriver()
        llm = MockLLMClient()
        agent = HarmonyMobileJevAgent(
            driver=driver,
            jev_client=BlindJev(),
            llm_client=llm,
            brain="hybrid",
            auto_launch_app=False,
            allow_ondemand_screenshots=False,
            max_steps=6,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("查看生椰拿铁价格")
        self.assertTrue(res.success)
        # Step 1 TAP -> Step 2 deterministic WAIT -> Step 3 deterministic BACK -> Step 4 DONE (0 LLM calls!)
        self.assertEqual(llm.call_count, 0)
        self.assertEqual(
            [s.action.action for s in res.steps],
            [ActionType.TAP, ActionType.WAIT, ActionType.BACK, ActionType.DONE],
        )

    def test_subgoal_arrival_immediately_focuses_unique_top_search_bar(self) -> None:
        class FlashSearchDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.foreground_bundle = "com.demo.shop"
                self.stage = "home"
                self.typed: list[str] = []

            def tap(self, x: int, y: int) -> None:
                if self.stage == "home":
                    self.stage = "flash_home"
                elif self.stage == "flash_home" and y <= 400:
                    self.stage = "search_input"
                super().tap(x, y)

            def input_text(self, x: int, y: int, text: str, submit: bool = False) -> None:
                self.typed.append(text)
                self.stage = "results"
                super().input_text(x, y, text, submit=submit)

            def dump_layout(self):
                if self.stage == "home":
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
                                    "type": "Button",
                                    "text": "闪购",
                                    "clickable": True,
                                    "bounds": "[200,120][360,200]",
                                },
                                "children": [],
                            }
                        ],
                    }
                if self.stage == "flash_home":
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
                                    "type": "Stack",
                                    "id": "searchBox",
                                    "text": "搜索闪购商品",
                                    "clickable": True,
                                    "bounds": "[80,220][1100,320]",
                                },
                                "children": [],
                            }
                        ],
                    }
                if self.stage == "search_input":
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
                                    "type": "TextInput",
                                    "id": "searchInput",
                                    "text": "",
                                    "clickable": True,
                                    "editable": True,
                                    "bounds": "[80,220][1040,320]",
                                },
                                "children": [],
                            }
                        ],
                    }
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
                                "type": "Button",
                                "text": "瑞幸咖啡 生椰拿铁 ¥18",
                                "clickable": True,
                                "bounds": "[80,400][800,520]",
                            },
                            "children": [],
                        }
                    ],
                }

        class FlashPlanLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [
                        {"kind": "navigate", "intent": "进入闪购界面"},
                        {"kind": "input", "intent": "搜索瑞幸咖啡", "input_text": "瑞幸咖啡"},
                    ],
                    80,
                    30,
                    10.0,
                )

        class FlashJev(MockJevClient):
            def __init__(self) -> None:
                super().__init__()
                self.step_i = 0

            def system_one(self, state, questions, **kwargs):
                self.step_i += 1
                acts = list(questions["action"]["criteria"].keys())
                if "TYPE_TEXT" in acts:
                    return JevResponse(
                        model="mock-jev",
                        choices={"action": JevChoiceResult(choice="TYPE_TEXT", probabilities={"TYPE_TEXT": 0.9}, confidence=0.9)},
                        input_tokens=50,
                        latency_ms=5.0,
                    )
                if self.step_i == 1 and "TAP" in acts:
                    return JevResponse(
                        model="mock-jev",
                        choices={"action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.9}, confidence=0.9)},
                        input_tokens=50,
                        latency_ms=5.0,
                    )
                return JevResponse(
                    model="mock-jev",
                    choices={"action": JevChoiceResult(choice="DONE", probabilities={"DONE": 0.9}, confidence=0.9)},
                    input_tokens=50,
                    latency_ms=5.0,
                )

        driver = FlashSearchDriver()
        agent = HarmonyMobileJevAgent(
            driver=driver,
            jev_client=FlashJev(),
            llm_client=FlashPlanLLM(),
            brain="hybrid",
            auto_launch_app=False,
            max_steps=6,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开淘宝，在闪购界面搜索瑞幸咖啡")
        self.assertTrue(res.success)
        self.assertEqual(driver.typed, ["瑞幸咖啡"])
        # Step 1 TAP(闪购), Step 2 DONE->TAP(searchBox) (no wasted WAIT!), Step 3 TYPE_TEXT, Step 4 DONE
        self.assertEqual(
            [s.action.action for s in res.steps],
            [ActionType.TAP, ActionType.TAP, ActionType.TYPE_TEXT, ActionType.DONE],
        )

    def test_mobilerun_screen_first_dynamic_manager_and_bounded_jev_reassess(self) -> None:
        from harmony_mobile_jev.reporting.console import MobilerunConsole
        import io

        class DynamicShopDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.foreground_bundle = "com.demo.shop"
                self.page = "home"

            def tap(self, x: int, y: int) -> None:
                if self.page == "home":
                    self.page = "channel"
                elif self.page == "channel":
                    self.page = "detail"
                super().tap(x, y)

            def dump_layout(self):
                if self.page == "home":
                    return {
                        "attributes": {
                            "type": "RootNode",
                            "bounds": "[0,0][1260,2720]",
                            "bundleName": self.foreground_bundle,
                            "abilityName": "MainAbility",
                        },
                        "children": [
                            {"attributes": {"type": "Button", "text": "闪购", "clickable": True, "bounds": "[100,140][280,220]"}, "children": []},
                            {"attributes": {"type": "Button", "text": "首页", "clickable": True, "bounds": "[300,140][480,220]"}, "children": []},
                        ],
                    }
                if self.page == "channel":
                    return {
                        "attributes": {
                            "type": "RootNode",
                            "bounds": "[0,0][1260,2720]",
                            "bundleName": self.foreground_bundle,
                            "abilityName": "MainAbility",
                        },
                        "children": [
                            {"attributes": {"type": "Button", "text": "瑞幸咖啡", "clickable": True, "bounds": "[120,600][1100,760]"}, "children": []},
                        ],
                    }
                return {
                    "attributes": {
                        "type": "RootNode",
                        "bounds": "[0,0][1260,2720]",
                        "bundleName": self.foreground_bundle,
                        "abilityName": "MainAbility",
                    },
                    "children": [
                        {"attributes": {"type": "Text", "text": "生椰拿铁 ¥18", "bounds": "[100,400][800,500]"}, "children": []},
                        {"attributes": {"type": "Button", "text": "加入购物车", "clickable": True, "bounds": "[700,2400][1160,2540]"}, "children": []},
                    ],
                }

        class DynamicManagerLLM(MockLLMClient):
            use_dynamic_manager = True

            def __init__(self) -> None:
                super().__init__()
                self.seen_hints: list[str] = []

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                self.seen_hints.append(str(kwargs.get("hybrid_hint") or ""))
                if self.call_count == 1:
                    # Step 1: inspect live screen -> create Plan + delegate subgoal with executor_steps=1
                    return LLMDecision(
                        action="TAP",
                        target_index=0,
                        reasoning="看到首页闪购入口，先点进闪购，随后让Jev进瑞幸咖啡",
                        replan=[
                            {"kind": "navigate", "intent": "进入闪购并打开瑞幸咖啡", "done_when": "见到商品价格"},
                            {"kind": "extract", "intent": "读取生椰拿铁价格"},
                        ],
                        step_status="in_progress",
                        subgoal="点击瑞幸咖啡卡片",
                        done_when="出现生椰拿铁价格",
                        executor_steps=1,
                        text_bindings={"饮品": "生椰拿铁"},
                        handoff="jev",
                    )
                # Step 3: Jev ran 1 step and ttl expired -> Manager reassesses live detail page!
                return LLMDecision(
                    action="DONE",
                    reasoning="生椰拿铁价格为¥18",
                    memory=["生椰拿铁=¥18"],
                    step_status="done",
                    step_result="生椰拿铁=¥18",
                )

        class BoundedExecutorJev(MockJevClient):
            def __init__(self) -> None:
                super().__init__()
                self.seen_goals: list[str] = []

            def system_one(self, state, questions, **kwargs):
                self.seen_goals.append(str(state.get("goal") or ""))
                return JevResponse(
                    model="mock-jev",
                    choices={"action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.9}, confidence=0.9)},
                    input_tokens=60,
                    latency_ms=5.0,
                )

        buf = io.StringIO()
        reporter = MobilerunConsole(stream=buf)
        llm = DynamicManagerLLM()
        jev = BoundedExecutorJev()
        agent = HarmonyMobileJevAgent(
            driver=DynamicShopDriver(),
            jev_client=jev,
            llm_client=llm,
            brain="hybrid",
            auto_launch_app=False,
            max_steps=6,
            step_delay_sec=0.0,
            on_event=reporter.handle_event,
        )
        res = agent.run_goal("打开淘宝在闪购页面打开瑞幸咖啡并查看生椰拿铁价格")
        self.assertTrue(res.success)
        # Step 1: Manager(LLM) init -> Step 2: Executor(Jev, budget=1) -> Step 3: Manager(LLM) reassess & DONE
        self.assertEqual([s.action.source for s in res.steps], ["llm", "jev", "llm"])
        self.assertIn("manager_plan(init:", llm.seen_hints[0])
        self.assertIn("manager_plan(reassess:", llm.seen_hints[1])
        self.assertTrue(any("点击瑞幸咖啡卡片" in g and "出现生椰拿铁价格" in g for g in jev.seen_goals))

        # Both RunResult.to_dict() and ConsoleReporter surface plan, subgoal, done_when, and text_bindings
        summary_dict = res.to_dict()
        self.assertTrue(summary_dict.get("final_plan"))
        self.assertEqual(summary_dict.get("memory"), ["生椰拿铁=¥18"])
        event_types = [e["type"] for e in summary_dict.get("plan_events", [])]
        self.assertIn("plan_created", event_types)
        self.assertIn("subgoal", event_types)
        self.assertIn("text_bindings", event_types)

        console_out = buf.getvalue()
        self.assertIn("done_when=出现生椰拿铁价格", console_out)
        self.assertIn("budget=1", console_out)
        self.assertIn("Text bindings: 饮品=生椰拿铁", console_out)

    def test_completion_first_manager_early_done_and_jev_cue_check(self) -> None:
        from harmony_mobile_jev.core.intent import needs_llm_plan

        # Multi-constraint single-app booking/search goal triggers dynamic Manager planning
        self.assertTrue(needs_llm_plan("打开美团在酒店频道搜索南京市政府附近下周五全季酒店", ["美团"]))
        self.assertFalse(needs_llm_plan("打开设置并进入 WLAN 页面", ["设置"]))

        # Manager setting step_status='done' can finish early even if pending steps remain
        early_done = validate_and_sanitize_decision(
            {
                "action": "DONE",
                "step_status": "done",
                "step_result": "全季酒店最低¥328",
                "reasoning": "页面已显示南京市政府附近下周五全季酒店最低价¥328",
            },
            mode="goal",
            role="manager",
            has_plan=True,
            plan_steps=[
                {"id": 1, "kind": "navigate", "intent": "切换城市与日期", "status": "in_progress"},
                {"id": 2, "kind": "extract", "intent": "查看最低价格", "status": "pending"},
            ],
        )
        self.assertEqual(early_done["action"], "DONE")
        self.assertEqual(early_done["step_status"], "done")

        # Jev Completion-First cue check exposes DONE immediately on step 1 when done_when cues appear
        class CueMatchedDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.foreground_bundle = "com.demo.hotel"

            def dump_layout(self):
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
                                "type": "Button",
                                "text": "全季酒店（南京市政府店） ¥328起",
                                "clickable": True,
                                "bounds": "[80,600][1180,820]",
                            },
                            "children": [],
                        }
                    ],
                }

        class CuePlanLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [
                        {"kind": "navigate", "intent": "确认酒店列表", "done_when": "全季酒店"},
                        {"kind": "navigate", "intent": "查看详情"},
                    ],
                    80,
                    30,
                    10.0,
                )

        class CueCheckingJev(MockJevClient):
            def __init__(self) -> None:
                super().__init__()
                self.saw_cue = False
                self.saw_done_on_step1 = False

            def system_one(self, state, questions, **kwargs):
                if state.get("completion_cue"):
                    self.saw_cue = True
                acts = questions["action"]["criteria"]
                if "DONE" in acts and self.call_count == 0:
                    self.saw_done_on_step1 = True
                self.call_count += 1
                return JevResponse(
                    model="mock-jev",
                    choices={"action": JevChoiceResult(choice="DONE", probabilities={"DONE": 0.9}, confidence=0.9)},
                    input_tokens=50,
                    latency_ms=5.0,
                )

        jev = CueCheckingJev()
        agent = HarmonyMobileJevAgent(
            driver=CueMatchedDriver(),
            jev_client=jev,
            llm_client=CuePlanLLM(),
            brain="hybrid",
            auto_launch_app=False,
            max_steps=4,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("查看全季酒店价格")
        self.assertTrue(res.success)
        self.assertTrue(jev.saw_cue)
        self.assertTrue(jev.saw_done_on_step1)

    def test_dynamic_manager_without_replan_hands_jev_done_back_to_manager(self) -> None:
        class HotelDynamicDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.stage = 0

            def get_foreground_app(self):
                return ("com.demo.hotel", "MainAbility")

            def tap(self, x: int, y: int) -> bool:
                if self.stage == 0:
                    self.stage = 1
                elif self.stage == 1:
                    self.stage = 2
                return True

            def dump_layout(self):
                if self.stage == 0:
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]", "bundleName": "com.demo.hotel"},
                        "children": [
                            {"attributes": {"type": "Button", "text": "南京市人民政府", "clickable": True, "bounds": "[60,300][600,420]"}, "children": []},
                        ],
                    }
                if self.stage == 1:
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]", "bundleName": "com.demo.hotel"},
                        "children": [
                            {"attributes": {"type": "Text", "text": "目的地: 南京市人民政府", "clickable": False, "bounds": "[60,220][800,320]"}, "children": []},
                            {"attributes": {"type": "Button", "text": "搜索全季酒店", "clickable": True, "bounds": "[60,420][800,540]"}, "children": []},
                        ],
                    }
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]", "bundleName": "com.demo.hotel"},
                    "children": [
                        {"attributes": {"type": "Text", "text": "全季酒店（南京市政府店）¥380", "clickable": False, "bounds": "[60,320][1000,480]"}, "children": []},
                    ],
                }

        class DynamicNoReplanLLM(MockLLMClient):
            use_dynamic_manager = True

            def decide(self, *, mode, goal, screen_state, recent_actions, **kwargs):
                self.call_count += 1
                if self.call_count == 1:
                    # Does NOT emit replan -> planned_by_llm remains False, only subgoal + done_when
                    return LLMDecision(
                        action="TAP",
                        target_index=0,
                        handoff="jev",
                        subgoal="返回酒店搜索页确认目的地为南京市人民政府",
                        done_when="南京市人民政府",
                        reasoning="选择南京市人民政府",
                    )
                if self.call_count == 2:
                    # Must be called when Jev reports subgoal DONE on stage 1 (NOT terminate goal!)
                    return LLMDecision(
                        action="TAP",
                        target_index=1,
                        handoff="llm",
                        reasoning="已确认目的地，点击搜索全季酒店",
                    )
                return LLMDecision(
                    action="DONE",
                    step_status="done",
                    reasoning="南京下周五市政府附近全季酒店 ¥380",
                )

        class SubgoalDoneJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                self.call_count += 1
                return JevResponse(
                    model="mock-jev",
                    choices={"action": JevChoiceResult("DONE", {"DONE": 0.90}, 0.90)},
                    input_tokens=50,
                )

        llm = DynamicNoReplanLLM()
        jev = SubgoalDoneJev()
        agent = HarmonyMobileJevAgent(
            driver=HotelDynamicDriver(),
            jev_client=jev,
            llm_client=llm,
            brain="hybrid",
            auto_launch_app=False,
            max_steps=6,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开美团，帮我看下南京下周五市政府附近的全季酒店")
        self.assertTrue(res.success)
        self.assertEqual(llm.call_count, 3)
        self.assertEqual(res.steps[-1].action.source, "llm")
        self.assertIn("¥380", res.steps[-1].action.note)

    def test_extract_input_text_ignores_quoted_ui_labels(self) -> None:
        from harmony_mobile_jev.core.intent import extract_input_text_from_goal

        self.assertIsNone(
            extract_input_text_from_goal("退出搜索浮层后，点击列表页顶部“北京 住 12.25-12.27”栏进入日期页")
        )
        self.assertIsNone(
            extract_input_text_from_goal("点击搜索建议中的“继续在 南京 搜”，把结果切回南京")
        )
        self.assertEqual(
            extract_input_text_from_goal("打开美团并在搜索框输入“全季酒店”"),
            "全季酒店",
        )

    def test_type_text_low_conf_escalates_even_with_clear_margin(self) -> None:
        from harmony_mobile_jev.cognition.router import EscalationRouter
        from harmony_mobile_jev.core.models import NormalizedScreen

        router = EscalationRouter()
        scr = NormalizedScreen(elements=[], fingerprint="fp_type", foreground_bundle="com.sankuai.hmeituan")
        esc_ok = router.evaluate(
            mode="goal",
            screen=scr,
            chosen_act=ActionType.TYPE_TEXT,
            conf=0.20,
            hybrid_conf_threshold=0.35,
            target_conf=0.20,
        )
        self.assertFalse(esc_ok.should_escalate)

        esc_missing = router.evaluate(
            mode="goal",
            screen=scr,
            chosen_act=ActionType.TYPE_TEXT,
            missing_input_text=True,
        )
        self.assertTrue(esc_missing.should_escalate)
        self.assertIn("missing_input_text", esc_missing.reasons)

    def test_drift_tap_blacklists_trigger_and_pre_escalates_app_drift(self) -> None:
        class DriftLoopDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.foreground_bundle = "com.demo.harmonyshop"
                self.in_wechat = False
                self.entered_input = False

            def get_foreground_app(self) -> tuple[str, str]:
                return (self.foreground_bundle, "MainAbility")

            def start_app(self, bundle_name: str, ability_name: str | None = None) -> bool:
                self.in_wechat = bundle_name == "com.tencent.wechat"
                self.foreground_bundle = bundle_name
                return True

            def tap(self, x: int, y: int) -> bool:
                if not self.in_wechat and y <= 240:
                    self.in_wechat = True
                    self.foreground_bundle = "com.tencent.wechat"
                elif not self.in_wechat and y >= 700:
                    self.entered_input = True
                return True

            def dump_layout(self):
                if self.in_wechat:
                    return {
                        "attributes": {
                            "type": "RootNode",
                            "bounds": "[0,0][1260,2720]",
                            "bundleName": "com.tencent.wechat",
                            "abilityName": "MainAbility",
                        },
                        "children": [
                            {
                                "attributes": {
                                    "type": "Text",
                                    "text": "微信个人页",
                                    "clickable": True,
                                    "bounds": "[100,300][400,380]",
                                },
                                "children": [],
                            }
                        ],
                    }
                if self.entered_input:
                    return {
                        "attributes": {
                            "type": "RootNode",
                            "bounds": "[0,0][1260,2720]",
                            "bundleName": "com.demo.harmonyshop",
                            "abilityName": "MainAbility",
                        },
                        "children": [
                            {
                                "attributes": {
                                    "type": "TextInput",
                                    "text": "全季酒店",
                                    "editable": True,
                                    "clickable": True,
                                    "bounds": "[100,180][900,280]",
                                },
                                "children": [],
                            },
                            {
                                "attributes": {
                                    "type": "Text",
                                    "text": "全季酒店 搜索结果 ¥380",
                                    "clickable": False,
                                    "bounds": "[100,500][900,620]",
                                },
                                "children": [],
                            },
                        ],
                    }
                return {
                    "attributes": {
                        "type": "RootNode",
                        "bounds": "[0,0][1260,2720]",
                        "bundleName": "com.demo.harmonyshop",
                        "abilityName": "MainAbility",
                    },
                    "children": [
                        {
                            "attributes": {
                                "type": "Row",
                                "text": "",
                                "clickable": True,
                                "bounds": "[60,150][1180,260]",
                            },
                            "children": [],
                        },
                        {
                            "attributes": {
                                "type": "Button",
                                "text": "刷新页面",
                                "clickable": True,
                                "bounds": "[100,450][500,550]",
                            },
                            "children": [],
                        },
                        {
                            "attributes": {
                                "type": "Button",
                                "text": "酒店频道",
                                "clickable": True,
                                "bounds": "[100,720][900,820]",
                            },
                            "children": [],
                        },
                    ],
                }

        class DriftManagerLLM(MockLLMClient):
            def decide(self, **kwargs):
                self.call_count += 1
                screen_state = kwargs["screen_state"]
                if "微信个人页" in screen_state:
                    return LLMDecision(
                        action="OPEN_APP",
                        bundle_name="com.demo.harmonyshop",
                        handoff="jev",
                        reasoning="回到主应用",
                    )
                if "¥380" in screen_state:
                    return LLMDecision(
                        action="DONE",
                        step_status="done",
                        reasoning="已找到全季酒店 ¥380",
                    )
                if self.call_count == 1:
                    return LLMDecision(
                        action="TAP",
                        target_index=1,
                        handoff="jev",
                        replan=[
                            {"kind": "input", "intent": "搜索全季酒店", "input_text": "全季酒店"}
                        ],
                        subgoal="在搜索框输入全季酒店",
                        reasoning="规划检索",
                    )
                return LLMDecision(
                    action="TAP",
                    target_index=2,
                    handoff="jev",
                    reasoning="点酒店频道",
                )

        class DriftCountingJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                self.call_count += 1
                if "微信" in state.get("screen", ""):
                    raise AssertionError("Jev must not be called when drifted into WeChat")
                acts = list(questions["action"]["criteria"].keys())
                if "DONE" in acts and "¥380" in state.get("screen", ""):
                    return JevResponse(
                        model="mock-jev",
                        choices={"action": JevChoiceResult("DONE", {"DONE": 0.92}, 0.92)},
                        input_tokens=50,
                    )
                t_criteria = questions.get("target", {}).get("criteria", {})
                # Top banner [0] must be blacklisted after 1 drift so it is absent from target choices
                assert "0" not in t_criteria, f"Drifted element [0] leaked into target choices: {t_criteria}"
                pick = next((k for k in t_criteria if "酒店频道" in t_criteria[k]), "2")
                return JevResponse(
                    model="mock-jev",
                    choices={
                        "action": JevChoiceResult("TAP", {"TAP": 0.90}, 0.90),
                        "target": JevChoiceResult(pick, {pick: 0.90}, 0.90),
                    },
                    input_tokens=50,
                )

        driver = DriftLoopDriver()
        llm = DriftManagerLLM()
        jev = DriftCountingJev()
        agent = HarmonyMobileJevAgent(
            driver=driver,
            jev_client=jev,
            llm_client=llm,
            brain="hybrid",
            auto_launch_app=False,
            max_steps=8,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开应用先打开酒店频道，再在搜索框输入全季酒店并查看价格结果", start_bundle="com.demo.harmonyshop")
        self.assertTrue(res.success)
        # Step 2 planner tapped [0] -> drifted to WeChat -> Step 3 LLM OPEN_APP (no Jev call on WeChat)
        # -> Step 4 [0] is blacklisted so planner doesn't repeat it and Jev picks [2] 酒店频道 -> DONE!
        top_planner_taps = [
            s for s in res.steps if s.action.source == "planner" and s.action.target_index == 0
        ]
        self.assertEqual(len(top_planner_taps), 1)
        self.assertTrue(any(s.foreground_bundle == "com.tencent.wechat" for s in res.steps))


if __name__ == "__main__":
    unittest.main()
