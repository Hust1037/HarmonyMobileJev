"""Universal Jev <-> LLM coordination tests (app-agnostic control plane & perception invariants)."""

from __future__ import annotations

import unittest

from harmony_mobile_jev.cognition.criteria import is_top_search_candidate
from harmony_mobile_jev.cognition.jev_client import JevChoiceResult, JevResponse, MockJevClient
from harmony_mobile_jev.cognition.llm_client import LLMDecision, MockLLMClient
from harmony_mobile_jev.cognition.output_schema import validate_and_sanitize_decision
from harmony_mobile_jev.cognition.planner import PlanState, StepKind, is_ungrounded_placeholder_text
from harmony_mobile_jev.core.intent import extract_input_text_from_goal
from harmony_mobile_jev.core.models import ActionType, AgentAction, Bounds, NormalizedScreen, UIElement
from harmony_mobile_jev.execution.drivers.mock_driver import MockHarmonyDriver
from harmony_mobile_jev.execution.executor import ActionExecutor
from harmony_mobile_jev.runtime import HarmonyChatSession, HarmonyMobileJevAgent


class TestUniversalJevLlmCoordination(unittest.TestCase):
    def test_step_budget_extension_returns_control_to_jev_after_llm_rescue(self) -> None:
        class LoopNavDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.n = 0

            def get_foreground_app(self):
                return ("com.demo.app", "MainAbility")

            def dump_layout(self):
                self.n += 1
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {
                            "attributes": {
                                "type": "ListItem",
                                "text": f"Page_{self.n}",
                                "clickable": True,
                                "bounds": "[40,200][1200,320]",
                            },
                            "children": [],
                        }
                    ],
                }

        class BudgetSpyJev(MockJevClient):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def system_one(self, state, questions, **kwargs):
                self.calls += 1
                return JevResponse(
                    model="mock-jev",
                    choices={
                        "action": JevChoiceResult(choice="SCROLL_DOWN", probabilities={"SCROLL_DOWN": 0.85, "TAP": 0.15}, confidence=0.85),
                    },
                    input_tokens=120,
                    latency_ms=10.0,
                )

        class RescueOnceLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [
                        {"kind": "navigate", "intent": "进入目标子页", "target_app": "com.demo.app", "step_budget": 2},
                        {"kind": "extract", "intent": "读取内容", "target_app": "com.demo.app"},
                    ],
                    100,
                    30,
                    10.0,
                )

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                return LLMDecision(action="TAP", target_index=0, handoff="jev", reasoning="点击入口并交回 Jev 继续")

        jev = BudgetSpyJev()
        llm = RescueOnceLLM()
        agent = HarmonyMobileJevAgent(
            driver=LoopNavDriver(),
            jev_client=jev,
            llm_client=llm,
            brain="hybrid",
            auto_launch_app=False,
            max_steps=4,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("查看子页内容")
        # Step 1: Jev (attempts=1, high-confidence SCROLL_DOWN)
        # Step 2: budget exceeded (attempts=2 >= 2) -> LLM rescues once & grants +3 budget
        # Step 3 & Step 4: Jev regains control! (Not permanently latched on LLM)
        sources = [s.action.source for s in res.steps]
        self.assertEqual(sources, ["jev", "llm", "jev", "jev"])
        self.assertEqual(llm.call_count, 1)
        self.assertEqual(jev.calls, 3)

    def test_dead_end_backtrack_blacklists_element_for_both_jev_and_llm(self) -> None:
        class DeadEndDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.in_dead_end = False
                self.home_visit = 0

            def get_foreground_app(self):
                return ("com.demo.shop", "MainAbility")

            def dump_layout(self):
                if self.in_dead_end:
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [{"attributes": {"type": "XComponent", "bounds": "[0,0][1260,2600]"}, "children": []}],
                    }
                self.home_visit += 1
                # Dynamic feed changes fingerprint on return, while element_id stays identical!
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {
                            "attributes": {"type": "Stack", "id": "top_icon_0", "text": "扫码", "clickable": True, "bounds": "[20,180][120,260]"},
                            "children": [],
                        },
                        {
                            "attributes": {"type": "Row", "id": "main_bar", "text": f"推荐_{self.home_visit}", "clickable": True, "bounds": "[160,180][1080,260]"},
                            "children": [],
                        },
                    ],
                }

            def tap(self, x: int, y: int) -> None:
                if x < 140:
                    self.in_dead_end = True

            def press_back(self) -> None:
                self.in_dead_end = False

        seen_target_keys: list[set[str]] = []

        class SpyJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                t_crit = (questions.get("target") or {}).get("criteria") or {}
                seen_target_keys.append(set(t_crit.keys()))
                # Step 1 picks index 0 (dead-end); after BACK, index 0 must be excluded!
                if "0" in t_crit:
                    return JevResponse(
                        model="mock",
                        choices={
                            "action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.9}, confidence=0.9),
                            "target": JevChoiceResult(choice="0", probabilities={"0": 0.9}, confidence=0.9),
                        },
                        input_tokens=100,
                        latency_ms=10.0,
                    )
                return JevResponse(
                    model="mock",
                    choices={"action": JevChoiceResult(choice="DONE", probabilities={"DONE": 0.95}, confidence=0.95)},
                    input_tokens=100,
                    latency_ms=10.0,
                )

        class BackFromBlindSpotLLM(MockLLMClient):
            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                return LLMDecision(action="BACK", handoff="jev", reasoning="离开相机页")

        agent = HarmonyMobileJevAgent(
            driver=DeadEndDriver(),
            jev_client=SpyJev(),
            llm_client=BackFromBlindSpotLLM(),
            brain="hybrid",
            auto_launch_app=False,
            max_steps=4,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("找商品")
        self.assertTrue(res.success)
        # First visit had both 0 and 1; after TAP(0) -> BACK, index 0 was blacklisted so only 1 remained (omitted 1-item target choice -> empty criteria)
        self.assertIn("0", seen_target_keys[0])
        self.assertNotIn("0", seen_target_keys[-1])

    def test_universal_search_bar_geometry_prior_and_placeholder_grounding(self) -> None:
        # Narrow edge icon beside wide search bar is NOT top search candidate; standalone icon IS
        narrow_scan = UIElement(
            index=0, node_type="Stack", text="", element_id="searchBoxPos0", description="",
            bounds=Bounds(40, 280, 140, 360), clickable=True, scrollable=False, editable=False,
        )
        wide_bar = UIElement(
            index=1, node_type="Swiper", text="热搜词", element_id="search_bar", description="",
            bounds=Bounds(160, 280, 1060, 360), clickable=True, scrollable=False, editable=False,
        )
        scr_with_bar = NormalizedScreen(elements=[narrow_scan, wide_bar], fingerprint="fp1", screen_width=1260, screen_height=2844)
        self.assertFalse(is_top_search_candidate(narrow_scan, scr_with_bar))
        self.assertTrue(is_top_search_candidate(wide_bar, scr_with_bar))

        standalone_icon = UIElement(
            index=0, node_type="Button", text="", element_id="searchMenuButton", description="",
            bounds=Bounds(1080, 180, 1180, 260), clickable=True, scrollable=False, editable=False,
        )
        scr_standalone = NormalizedScreen(elements=[standalone_icon], fingerprint="fp2", screen_width=1260, screen_height=2844)
        self.assertTrue(is_top_search_candidate(standalone_icon, scr_standalone))

        # Regex must NOT backtrack "进行商品搜索" into '索'
        self.assertIsNone(extract_input_text_from_goal("打开淘宝，复制备忘录中的数据到剪切板，然后切回淘宝，进行商品搜索"))
        self.assertEqual(extract_input_text_from_goal("打开拼多多并搜索山地自行车"), "山地自行车")

        # Placeholder input_text must convert INPUT -> WRITE with input_text=None
        self.assertTrue(is_ungrounded_placeholder_text("商品关键词", "打开淘宝搜索剪贴板里的商品"))
        plan = PlanState.from_raw_plan(
            "复制备忘录里的内容去搜索",
            [{"kind": "input", "intent": "输入商品关键词", "input_text": "商品关键词"}],
        )
        self.assertEqual(plan.steps[0].kind, StepKind.WRITE)
        self.assertIsNone(plan.steps[0].input_text)

        # Empty `tap_xy: []` must coerce cleanly to None instead of raising OutputValidationError
        clean = validate_and_sanitize_decision(
            {"action": "BACK", "tap_xy": [], "target_index": "", "reasoning": "go back"},
            mode="goal",
            role="executor",
            has_plan=False,
        )
        self.assertEqual(clean["action"], "BACK")
        self.assertIsNone(clean["tap_xy"])
        self.assertIsNone(clean["target_index"])

    def test_task_boundary_session_scoping_isolates_unrelated_apps(self) -> None:
        agent = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(scenario="compliant"),
            jev_client=MockJevClient(),
            brain="jev",
            max_steps=4,
            step_delay_sec=0.0,
        )
        sess = HarmonyChatSession(agent=agent, enable_persistence=False)
        sess.session_memory.update(["版本=HarmonyOS 7.0.0", "电量=98%"])
        sess.recent_turns.append({"turn": 1, "goal": "打开设置查看电量和系统版本", "success": True, "outcome": "done", "steps": 3})

        # Unrelated app goal -> must NOT inherit old Settings facts
        self.assertFalse(sess.should_inherit_context("打开淘宝搜索耳机"))
        # Same app or explicit continuation cue -> inherits context
        self.assertTrue(sess.should_inherit_context("打开设置查看 WLAN"))
        self.assertTrue(sess.should_inherit_context("把刚才查到的结果写进备忘录"))
        self.assertTrue(sess.should_inherit_context("向下滑看看下面还有什么"))

    def test_executor_clears_residual_text_and_capability_preroutes_gestures(self) -> None:
        recorded_clears: list[tuple[str, bool]] = []

        class ClearSpyDriver(MockHarmonyDriver):
            def input_text(self, x: int, y: int, text: str, *, clear: bool = False, submit: bool = False) -> None:
                recorded_clears.append((text, clear))
                super().input_text(x, y, text, clear=clear, submit=submit)

        scr = NormalizedScreen(
            elements=[
                UIElement(
                    index=0, node_type="TextInput", text="旧关键词", element_id="q", description="",
                    bounds=Bounds(40, 120, 900, 200), clickable=True, scrollable=False, editable=True,
                ),
                UIElement(
                    index=1, node_type="TextInput", text="", element_id="q2", description="",
                    bounds=Bounds(40, 240, 900, 320), clickable=True, scrollable=False, editable=True,
                ),
            ],
            fingerprint="fp_input",
        )
        ex = ActionExecutor(ClearSpyDriver())
        ok1, _, _ = ex.execute(AgentAction(action=ActionType.TYPE_TEXT, target_index=0, text="新词"), scr)
        ok2, _, _ = ex.execute(AgentAction(action=ActionType.TYPE_TEXT, target_index=1, text="空框输入"), scr)
        self.assertTrue(ok1 and ok2)
        self.assertEqual(recorded_clears, [("新词", True), ("空框输入", False)])

        # Gesture/ordinal NAVIGATE steps route directly to LLM without wasting Jev tokens
        class SpyJevZero(MockJevClient):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def system_one(self, state, questions, **kwargs):
                self.calls += 1
                return super().system_one(state, questions, **kwargs)

        class GesturePlanLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [{"kind": "navigate", "intent": "打开第一条备忘并长按全选复制", "target_app": "com.huawei.hmos.notepad"}],
                    60,
                    20,
                    10.0,
                )

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                return LLMDecision(action="DONE", step_status="done", reasoning="done directly by System Two")

        jev = SpyJevZero()
        llm = GesturePlanLLM()
        agent = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(scenario="compliant"),
            jev_client=jev,
            llm_client=llm,
            brain="hybrid",
            auto_launch_app=False,
            max_steps=3,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开第一条备忘长按复制")
        self.assertTrue(res.success)
        self.assertEqual(jev.calls, 0)
        self.assertEqual(llm.call_count, 1)

    def test_latency_first_fast_path_multihop_jev_and_hdc_path_export(self) -> None:
        import os
        from unittest.mock import patch

        from harmony_mobile_jev.cognition.router import EscalationRouter
        from harmony_mobile_jev.core.intent import needs_llm_plan
        from harmony_mobile_jev.execution.drivers.hmdriver2_driver import _ensure_hdc_in_path

        # 1. Simple single-app goals skip upfront llm.plan(); compound/cognitive goals enable it
        self.assertFalse(needs_llm_plan("打开设置并进入 WLAN 页面"))
        self.assertFalse(needs_llm_plan("打开拼多多并搜索山地自行车"))
        self.assertTrue(needs_llm_plan("打开设置查看WLAN名称，然后打开备忘录写进去"))
        self.assertTrue(needs_llm_plan("打开抖音刷3条视频每条3秒"))

        class NoPlanSpyLLM(MockLLMClient):
            def __init__(self) -> None:
                super().__init__()
                self.plan_calls = 0

            def plan(self, *, goal, installed_apps=None):
                self.plan_calls += 1
                return ([], 0, 0, 0.0)

        llm_simple = NoPlanSpyLLM()
        agent_simple = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(scenario="compliant"),
            jev_client=MockJevClient(),
            llm_client=llm_simple,
            brain="hybrid",
            max_steps=5,
            step_delay_sec=0.0,
        )
        res_simple = agent_simple.run_goal("打开设置并进入 WLAN 页面")
        self.assertTrue(res_simple.success)
        self.assertEqual(llm_simple.plan_calls, 0)
        self.assertEqual(llm_simple.call_count, 0)
        self.assertTrue(all(s.action.source == "jev" for s in res_simple.steps))

        # 2. Relaxed repeat_unchanged: unchanged_streak=1 with conf=0.60 stays with Jev
        router = EscalationRouter()
        scr = NormalizedScreen(elements=[], fingerprint="fp_r", foreground_bundle="com.demo.app")
        esc_ok = router.evaluate(
            mode="goal",
            screen=scr,
            chosen_act=ActionType.TAP,
            conf=0.60,
            hybrid_conf_threshold=0.35,
            unchanged_streak=1,
        )
        self.assertFalse(esc_ok.should_escalate)

        # 3. Multi-hop NAVIGATE avoids plan_checkpoint LLM calls & Jev subgoal DONE dispatches LAUNCH
        class MultiHopDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.hop = 0
                self.foreground_bundle = "com.huawei.hmos.settings"

            def list_installed_apps(self) -> list[str]:
                return [
                    "com.ohos.sceneboard",
                    "com.huawei.hmos.settings",
                    "com.huawei.hmos.notepad",
                ]

            def start_app(self, bundle_name: str, ability_name: str = "EntryAbility") -> None:
                self.foreground_bundle = bundle_name

            def tap(self, x: int, y: int) -> None:
                self.hop += 1

            def dump_layout(self):
                if self.foreground_bundle == "com.huawei.hmos.notepad":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {"attributes": {"type": "TextArea", "id": "note", "text": "", "bounds": "[40,200][1200,800]"}, "children": []}
                        ],
                    }
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {"attributes": {"type": "ListItem", "text": f"Menu_{self.hop}", "clickable": True, "bounds": "[40,200][1200,320]"}, "children": []}
                    ],
                }

        class MultiHopJev(MockJevClient):
            def __init__(self) -> None:
                super().__init__()
                self.seen_done: list[bool] = []

            def system_one(self, state, questions, **kwargs):
                crit = (questions.get("action") or {}).get("criteria") or {}
                has_done = "DONE" in crit
                self.seen_done.append(has_done)
                if len(self.seen_done) <= 2:
                    return JevResponse(
                        model="mock",
                        choices={
                            "action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.85}, confidence=0.85),
                            "target": JevChoiceResult(choice="0", probabilities={"0": 0.90}, confidence=0.90),
                        },
                        input_tokens=100,
                        latency_ms=10.0,
                    )
                return JevResponse(
                    model="mock",
                    choices={"action": JevChoiceResult(choice="DONE", probabilities={"DONE": 0.92}, confidence=0.92)},
                    input_tokens=100,
                    latency_ms=10.0,
                )

        class MultiHopLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [
                        {"kind": "navigate", "intent": "进入关于本机页面", "target_app": "com.huawei.hmos.settings", "step_budget": 6},
                        {"kind": "launch", "intent": "打开备忘录", "target_app": "com.huawei.hmos.notepad"},
                        {"kind": "write", "intent": "写入系统版本", "target_app": "com.huawei.hmos.notepad"},
                    ],
                    100,
                    30,
                    10.0,
                )

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                return LLMDecision(action="DONE", step_status="done", reasoning="finished write")

        mh_jev = MultiHopJev()
        mh_llm = MultiHopLLM()
        mh_agent = HarmonyMobileJevAgent(
            driver=MultiHopDriver(),
            jev_client=mh_jev,
            llm_client=mh_llm,
            brain="hybrid",
            auto_launch_app=False,
            max_steps=6,
            step_delay_sec=0.0,
        )
        mh_res = mh_agent.run_goal("查看系统版本，然后打开备忘录写进去")
        self.assertTrue(mh_res.success)
        # Attempt 1: DONE omitted; Attempt 2-3: DONE allowed -> Jev ran all 3 steps + planner LAUNCH -> only 1 LLM decide call!
        self.assertEqual(mh_jev.seen_done, [False, True, True])
        self.assertEqual([s.action.source for s in mh_res.steps], ["jev", "jev", "planner", "llm"])
        self.assertEqual(mh_llm.call_count, 1)

        # 4. _ensure_hdc_in_path exposes resolved SDK hdc directory to subprocess shells
        orig_path = os.environ.get("PATH", "")
        fake_hdc = os.path.join(os.getcwd(), "fake_sdk", "toolchains", "hdc")
        try:
            with patch(
                "harmony_mobile_jev.execution.drivers.hmdriver2_driver.resolve_hdc_bin",
                return_value=fake_hdc,
            ):
                os.environ["PATH"] = "/usr/bin:/bin"
                _ensure_hdc_in_path()
                expected_dir = os.path.dirname(fake_hdc)
                self.assertTrue(os.environ["PATH"].startswith(expected_dir + os.pathsep))
        finally:
            os.environ["PATH"] = orig_path

    def test_jev_client_keepalive_reuse_and_stale_reconnect(self) -> None:
        import http.client
        import json
        from unittest.mock import patch
        from harmony_mobile_jev.cognition.jev_client import TypeSafeJevClient, make_choice

        created_conns: list[object] = []
        sent_headers: list[dict[str, str]] = []
        call_seq = 0

        class FakeResponse:
            def __init__(self, status: int, body: bytes, headers: dict[str, str]) -> None:
                self.status = status
                self._body = body
                self._headers = {k.lower(): v for k, v in headers.items()}
                self.will_close = self._headers.get("connection", "").lower() == "close"

            def read(self) -> bytes:
                return self._body

            def getheader(self, name: str, default=None):
                return self._headers.get(name.lower(), default)

        class FakeHTTPSConnection:
            def __init__(self, netloc: str, timeout: float = 45.0, context=None) -> None:
                self.netloc = netloc
                self.timeout = timeout
                self.sock = None
                self.closed = False
                created_conns.append(self)

            def request(self, method: str, url: str, body: bytes = b"", headers: dict[str, str] | None = None) -> None:
                nonlocal call_seq
                call_seq += 1
                sent_headers.append(dict(headers or {}))
                # On call #2 (reused sock), simulate server closing idle keep-alive socket!
                if call_seq == 2 and self.sock is not None:
                    raise http.client.RemoteDisconnected("Remote end closed connection without response")
                self.sock = object()

            def getresponse(self) -> FakeResponse:
                payload = json.dumps({
                    "model": "bocha-jev-v1",
                    "answers": {
                        "action": {"type": "choice", "choice": "TAP", "probabilities": {"TAP": 0.9}, "confidence": 0.9}
                    },
                    "usage": {"input_tokens": 50, "output_tokens": 0},
                }).encode("utf-8")
                conn_mode = "close" if call_seq >= 4 else "keep-alive"
                return FakeResponse(
                    200,
                    payload,
                    {"Content-Type": "application/json", "Connection": conn_mode, "X-Inference-Latency-Ms": "123.4"},
                )

            def close(self) -> None:
                self.closed = True
                self.sock = None

        with patch("harmony_mobile_jev.cognition.jev_client.http.client.HTTPSConnection", FakeHTTPSConnection):
            client = TypeSafeJevClient(
                api_key="sk-test",
                base_url="https://jev.bocha.cn/v1/systemone",
                model="bocha-jev-v1",
            )
            client._uses_proxy = lambda: False  # type: ignore[method-assign]
            qs = {"action": make_choice("Goal: test", {"TAP": "Tap"})}
            # Call 1: opens conn #1; Call 2: tries reused conn #1 -> RemoteDisconnected -> transparently opens conn #2 and succeeds!
            r1 = client.system_one({"goal": "test", "screen": "App: demo"}, qs)
            r2 = client.system_one({"goal": "test", "screen": "App: demo"}, qs)
            # Call 3: reuses conn #2 -> server returns Connection: close -> clears _conn
            r3 = client.system_one({"goal": "test", "screen": "App: demo"}, qs)
            self.assertIsNone(client._conn)
            self.assertEqual(len(created_conns), 2)
            self.assertEqual([r1.choices["action"].choice, r2.choices["action"].choice, r3.choices["action"].choice], ["TAP", "TAP", "TAP"])
            self.assertAlmostEqual(r3.server_latency_ms or 0.0, 123.4)
            self.assertTrue(all(h.get("Connection") == "keep-alive" for h in sent_headers))
            client.close()

    def test_audit_review_fixes_drivers_normalizer_executor_guard_and_session(self) -> None:
        from pathlib import Path
        import tempfile

        from harmony_mobile_jev.core.intent import extract_target_app_names
        from harmony_mobile_jev.execution.drivers.hdc_driver import (
            HdcError,
            HdcUitestDriver,
            parse_foreground_from_aa_dump,
        )
        from harmony_mobile_jev.execution.drivers.hmdriver2_driver import HmDriver2Adapter
        from harmony_mobile_jev.execution.guard import NavigationGuard
        from harmony_mobile_jev.perception.ui_normalizer import normalize_harmony_layout

        # 1. Intent fixes: no bogus '框中'/'搜索框' extraction, English input stops before 'and'
        self.assertEqual(extract_target_app_names("在搜索框中输入 蓝牙耳机"), [])
        self.assertEqual(
            extract_input_text_from_goal("type wireless earbuds and open settings"),
            "wireless earbuds",
        )

        # 2. aa dump failure returns ("", ""), not fake launcher
        self.assertEqual(parse_foreground_from_aa_dump("unexpected empty output"), ("", ""))

        # 3. HdcUitestDriver clears stale screenshot before screenCap and guards malformed JSON
        with tempfile.TemporaryDirectory() as tmpdir:
            stale_png = Path(tmpdir) / "shot.png"
            stale_png.write_bytes(b"OLD_STALE_PNG")

            class FailCapHdc(HdcUitestDriver):
                def __init__(self) -> None:
                    super().__init__()
                    self.shell_cmds: list[str] = []

                def _shell(self, shell_cmd: str, check: bool = True) -> str:
                    self.shell_cmds.append(shell_cmd)
                    return "Error: screenCap failed"

            cap_drv = FailCapHdc()
            self.assertIsNone(cap_drv.screenshot(stale_png))
            self.assertFalse(stale_png.exists())
            self.assertTrue(any("rm -f" in c and "screenCap" in c for c in cap_drv.shell_cmds))

            class BadJsonHdc(HdcUitestDriver):
                def _run(self, args, check: bool = True) -> str:
                    Path(args[-1]).write_text('{"truncated": ', encoding="utf-8")
                    return ""

            with self.assertRaises(HdcError):
                BadJsonHdc()._recv_remote_layout()

        # 4. HmDriver2Adapter guards malformed JSON and empty {}
        class EmptyHm:
            def dump_hierarchy(self):
                return {}

        with self.assertRaises(RuntimeError):
            HmDriver2Adapter(driver_instance=EmptyHm()).dump_layout()

        class BadJsonHm:
            def dump_hierarchy(self):
                return "{bad"

        with self.assertRaises(RuntimeError):
            HmDriver2Adapter(driver_instance=BadJsonHm()).dump_layout()

        # 5. ui_normalizer: EditText support, no systemui bundle hijack, stronger shifted-y fingerprint
        tree_a = {
            "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
            "children": [
                {"attributes": {"type": "Row", "bundleName": "com.ohos.systemui", "bounds": "[0,0][1260,80]"}, "children": []},
                {"attributes": {"type": "android.widget.EditText", "bundleName": "com.demo.shell", "text": "耳机", "bounds": "[40,200][1100,300]"}, "children": []},
                {"attributes": {"type": "Button", "text": "商品A", "clickable": True, "bounds": "[40,400][1100,520]"}, "children": []},
            ],
        }
        tree_b = {
            "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
            "children": [
                {"attributes": {"type": "Row", "bundleName": "com.ohos.systemui", "bounds": "[0,0][1260,80]"}, "children": []},
                {"attributes": {"type": "android.widget.EditText", "bundleName": "com.demo.shell", "text": "耳机", "bounds": "[40,200][1100,300]"}, "children": []},
                {"attributes": {"type": "Button", "text": "商品A", "clickable": True, "bounds": "[40,700][1100,820]"}, "children": []},
            ],
        }
        scr_a = normalize_harmony_layout(tree_a)
        scr_b = normalize_harmony_layout(tree_b)
        self.assertEqual(scr_a.foreground_bundle, "com.demo.shell")
        self.assertTrue(scr_a.elements[0].editable)
        self.assertNotEqual(scr_a.fingerprint, scr_b.fingerprint)

        # 6. ActionExecutor rejects disabled elements, out-of-bounds tap_xy, and missing enter/long_press
        class BareDriver:
            def tap(self, x: int, y: int) -> None:
                return

        bare_ex = ActionExecutor(BareDriver())  # type: ignore[arg-type]
        scr_exec = NormalizedScreen(
            elements=[
                UIElement(
                    index=0, node_type="Button", text="禁用", element_id="", description="",
                    bounds=Bounds(40, 200, 240, 280), clickable=True, scrollable=False, editable=False, enabled=False,
                )
            ],
            fingerprint="fp_exec",
            screen_width=1260,
            screen_height=2720,
        )
        ok_dis, _, err_dis = bare_ex.execute(AgentAction(action=ActionType.TAP, target_index=0), scr_exec)
        self.assertFalse(ok_dis)
        self.assertIn("Disabled", err_dis or "")
        ok_oob, _, err_oob = bare_ex.execute(AgentAction(action=ActionType.TAP, tap_xy=(2000, 100)), scr_exec)
        self.assertFalse(ok_oob)
        self.assertIn("Out-of-bounds", err_oob or "")
        ok_ent, _, err_ent = bare_ex.execute(AgentAction(action=ActionType.PRESS_ENTER), scr_exec)
        self.assertFalse(ok_ent)
        self.assertIn("press_enter", err_ent or "")
        ok_lp, _, err_lp = bare_ex.execute(AgentAction(action=ActionType.LONG_PRESS, tap_xy=(100, 200)), scr_exec)
        self.assertFalse(ok_lp)
        self.assertIn("long_press", err_lp or "")

        # 7. NavigationGuard unwinds depth when modal is closed via TAP back to root screen
        guard = NavigationGuard()
        s_root = NormalizedScreen(elements=[], fingerprint="root", foreground_bundle="com.demo.app")
        s_modal = NormalizedScreen(elements=[], fingerprint="modal", foreground_bundle="com.demo.app")
        guard.observe(s_root)
        guard.record_action(AgentAction(action=ActionType.TAP, target_index=0))
        guard.observe(s_modal)
        self.assertEqual(guard.in_app_depth["com.demo.app"], 1)
        guard.record_action(AgentAction(action=ActionType.TAP, target_index=1))
        guard.observe(s_root)
        self.assertEqual(guard.in_app_depth["com.demo.app"], 0)
        self.assertTrue(guard.is_at_app_root(s_root))

        # 8. ChatSession does not inherit unrelated generic goals and resets recent_turns/summary
        sess = HarmonyChatSession(
            agent=HarmonyMobileJevAgent(
                driver=MockHarmonyDriver(scenario="compliant"),
                jev_client=MockJevClient(),
                brain="jev",
                max_steps=2,
                step_delay_sec=0.0,
            ),
            enable_persistence=False,
        )
        sess.recent_turns.append({"turn": 1, "goal": "打开设置查看电量", "success": True, "outcome": "98%", "steps": 2})
        sess.rolling_summary = "#1[OK] 打开设置"
        sess.session_memory.update(["电量=98%"])
        self.assertFalse(sess.should_inherit_context("查一下明天天气"))
        sess.run_turn("打开拼多多并搜索自行车")
        self.assertEqual(len(sess.recent_turns), 1)
        self.assertEqual(sess.recent_turns[0]["goal"], "打开拼多多并搜索自行车")
        self.assertEqual(sess.rolling_summary, "")

    def test_shell_assistant_foreground_and_compat_container_resolution(self) -> None:
        from harmony_mobile_jev.cognition.router import EscalationRouter
        from harmony_mobile_jev.execution.drivers.hdc_driver import parse_foreground_from_aa_dump
        from harmony_mobile_jev.execution.drivers.hmdriver2_driver import HmDriver2Adapter
        from harmony_mobile_jev.perception.ui_normalizer import normalize_harmony_layout

        aa_multi = (
            "Mission ID #10\n"
            "  bundle name [com.huawei.shell_assistant]\n"
            "  main name [MainAbility]\n"
            "  state #FOREGROUND\n"
            "Mission ID #18\n"
            "  bundle name [com.zhihu.hmos]\n"
            "  main name [EntryAbility]\n"
            "  state #FOREGROUND\n"
        )
        # 1. parse_foreground_from_aa_dump skips shell_assistant when real user app is #FOREGROUND
        self.assertEqual(parse_foreground_from_aa_dump(aa_multi), ("com.zhihu.hmos", "EntryAbility"))

        # 2. HmDriver2Adapter corrects spurious shell_assistant returned by hmdriver2.current_app()
        class ShellFirstHm:
            def current_app(self):
                return ("com.huawei.shell_assistant", "MainAbility")

            def shell(self, cmd: str):
                return aa_multi

        self.assertEqual(
            HmDriver2Adapter(driver_instance=ShellFirstHm()).get_foreground_app(),
            ("com.zhihu.hmos", "EntryAbility"),
        )

        # 3. ui_normalizer overrides shell_assistant with real layout tree bundleName
        tree = {
            "attributes": {"type": "RootNode", "bounds": "[0,0][1260,2720]"},
            "children": [
                {"attributes": {"type": "Button", "bundleName": "com.zhihu.hmos", "abilityName": "EntryAbility", "text": "热榜", "clickable": True, "bounds": "[40,200][300,300]"}, "children": []},
                {"attributes": {"type": "Button", "bundleName": "com.zhihu.hmos", "text": "关注", "clickable": True, "bounds": "[320,200][580,300]"}, "children": []},
            ],
        }
        scr_fixed = normalize_harmony_layout(tree, foreground_bundle="com.huawei.shell_assistant")
        self.assertEqual(scr_fixed.foreground_bundle, "com.zhihu.hmos")
        self.assertEqual(scr_fixed.foreground_ability, "EntryAbility")

        # 4. Hosted Android-compat container inside shell_assistant does not trigger false app_drift,
        # while native ArkUI shell_assistant still flags drift when another app is expected.
        router = EscalationRouter()
        compat_scr = NormalizedScreen(
            elements=[
                UIElement(
                    index=0, node_type="android.widget.EditText", text="蓝牙耳机",
                    element_id="com.jd.hm.mall:id/search", description="",
                    bounds=Bounds(40, 140, 1000, 240), clickable=True, scrollable=False, editable=True,
                )
            ],
            fingerprint="fp_compat",
            foreground_bundle="com.huawei.shell_assistant",
        )
        esc_compat = router.evaluate(
            mode="goal",
            screen=compat_scr,
            chosen_act=ActionType.TYPE_TEXT,
            conf=0.80,
            hybrid_conf_threshold=0.35,
            expected_app_bundles={"com.jd.hm.mall"},
        )
        self.assertFalse(any("app_drift" in r for r in esc_compat.reasons))

        ark_shell_scr = NormalizedScreen(
            elements=[
                UIElement(
                    index=0, node_type="Column", text="小艺搜索",
                    element_id="search", description="",
                    bounds=Bounds(40, 140, 1000, 240), clickable=True, scrollable=False, editable=False,
                )
            ],
            fingerprint="fp_shell",
            foreground_bundle="com.huawei.shell_assistant",
        )
        esc_drift = router.evaluate(
            mode="goal",
            screen=ark_shell_scr,
            chosen_act=ActionType.TAP,
            conf=0.80,
            hybrid_conf_threshold=0.35,
            expected_app_bundles={"com.zhihu.hmos"},
        )
        self.assertTrue(any("app_drift" in r for r in esc_drift.reasons))

    def test_input_step_advances_on_suggestion_tap_and_ordinal_nav_stays_with_jev(self) -> None:
        class SearchFlowDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.page = "search_input"

            def get_foreground_app(self):
                return ("com.demo.qa", "EntryAbility")

            def dump_layout(self):
                if self.page == "search_input":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {"attributes": {"type": "TextInput", "text": "", "editable": True, "clickable": True, "bounds": "[120,140][1000,240]"}, "children": []},
                            {"attributes": {"type": "Row", "text": "如何看待华为手机", "clickable": True, "bounds": "[80,580][600,660]"}, "children": []},
                        ],
                    }
                if self.page == "results":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {"attributes": {"type": "ListItem", "text": "如何看待华为手机的相关讨论", "clickable": True, "bounds": "[40,400][1220,620]"}, "children": []},
                            {"attributes": {"type": "Text", "text": "其他条目", "clickable": True, "bounds": "[40,660][1220,820]"}, "children": []},
                        ],
                    }
                if self.page == "question":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {"attributes": {"type": "Button", "text": "查看完整回答", "clickable": True, "bounds": "[80,500][500,600]"}, "children": []},
                        ],
                    }
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {"attributes": {"type": "Text", "text": "回答正文：性能与影像稳健", "clickable": False, "bounds": "[60,300][1200,700]"}, "children": []},
                    ],
                }

            def tap(self, x: int, y: int) -> None:
                if self.page == "search_input" and y > 500:
                    self.page = "results"
                elif self.page == "results":
                    self.page = "question"
                elif self.page == "question":
                    self.page = "detail"

        class SuggestionFlowJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                goal_txt = state.get("goal", "")
                if "输入" in goal_txt:
                    return JevResponse(
                        model="mock-jev",
                        choices={
                            "action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.92}, confidence=0.92),
                            "target": JevChoiceResult(choice="1", probabilities={"1": 0.92}, confidence=0.92),
                        },
                        input_tokens=100,
                        latency_ms=10.0,
                    )
                scr_elements = str(state.get("screen", ""))
                if "回答正文" in scr_elements and "DONE" in questions.get("action", {}).get("criteria", {}):
                    return JevResponse(
                        model="mock-jev",
                        choices={"action": JevChoiceResult(choice="DONE", probabilities={"DONE": 0.91}, confidence=0.91)},
                        input_tokens=100,
                        latency_ms=10.0,
                    )
                return JevResponse(
                    model="mock-jev",
                    choices={
                        "action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.90}, confidence=0.90),
                        "target": JevChoiceResult(choice="0", probabilities={"0": 0.90}, confidence=0.90),
                    },
                    input_tokens=100,
                    latency_ms=10.0,
                )

        class SuggestionFlowLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [
                        {"kind": "input", "intent": "输入并搜索'如何看待华为手机'", "input_text": "如何看待华为手机", "target_app": "com.demo.qa", "step_budget": 3},
                        {"kind": "navigate", "intent": "打开搜索结果中的第一个相关问题", "target_app": "com.demo.qa"},
                        {"kind": "extract", "intent": "读取回答内容", "target_app": "com.demo.qa"},
                    ],
                    100,
                    30,
                    10.0,
                )

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                return LLMDecision(
                    action="DONE",
                    step_status="done",
                    step_result="回答正文：性能与影像稳健",
                    reasoning="已完成内容提取",
                )

        llm = SuggestionFlowLLM()
        agent = HarmonyMobileJevAgent(
            driver=SearchFlowDriver(),
            jev_client=SuggestionFlowJev(),
            llm_client=llm,
            brain="hybrid",
            auto_launch_app=False,
            max_steps=8,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("搜索如何看待华为手机并读取第一个问题回答")
        self.assertTrue(res.success)
        # Step 1: Jev taps matching suggestion (advances INPUT immediately)
        # Step 2-3: Jev handles ordinal NAVIGATE ("第一个相关问题") without Path C lock
        # Step 4: Jev sees detail screen -> signals Subgoal DONE -> immediate LLM handoff extracts & finishes
        self.assertEqual([s.action.source for s in res.steps], ["jev", "jev", "jev", "llm"])
        self.assertEqual(llm.call_count, 1)

    def test_extract_delegates_scroll_turns_to_jev_and_returns_to_llm(self) -> None:
        class LongArticleDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.scroll_up_count = 0

            def get_foreground_app(self):
                return ("com.demo.qa", "EntryAbility")

            def dump_layout(self):
                if self.scroll_up_count < 2:
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {"attributes": {"type": "Text", "text": f"正文片段_{self.scroll_up_count}", "clickable": False, "bounds": "[60,400][1200,900]"}, "children": []},
                            {"attributes": {"type": "Button", "text": "赞同", "clickable": True, "bounds": "[60,2400][300,2520]"}, "children": []},
                        ],
                    }
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {"attributes": {"type": "Text", "text": "核心要点：A+B+C", "clickable": False, "bounds": "[60,260][1200,600]"}, "children": []},
                        {"attributes": {"type": "Button", "text": "赞同", "clickable": True, "bounds": "[60,2400][300,2520]"}, "children": []},
                    ],
                }

            def scroll_up(self) -> None:
                self.scroll_up_count += 1

        class ScrollUpJev(MockJevClient):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def system_one(self, state, questions, **kwargs):
                self.calls += 1
                return JevResponse(
                    model="mock-jev",
                    choices={"action": JevChoiceResult(choice="SCROLL_UP", probabilities={"SCROLL_UP": 0.88}, confidence=0.88)},
                    input_tokens=100,
                    latency_ms=10.0,
                )

        class ExtractDelegateLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [{"kind": "extract", "intent": "回到回答顶部并总结核心要点", "target_app": "com.demo.qa"}],
                    100,
                    30,
                    10.0,
                )

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                if self.call_count == 1:
                    return LLMDecision(
                        action="SCROLL_UP",
                        handoff="jev",
                        subgoal="向上滚动回到回答顶部",
                        step_status="in_progress",
                        reasoning="先上滑回到顶部",
                    )
                return LLMDecision(
                    action="DONE",
                    step_status="done",
                    step_result="核心要点：A+B+C",
                    reasoning="已到顶部，提取完成",
                )

        jev = ScrollUpJev()
        llm = ExtractDelegateLLM()
        agent = HarmonyMobileJevAgent(
            driver=LongArticleDriver(),
            jev_client=jev,
            llm_client=llm,
            brain="hybrid",
            auto_launch_app=False,
            max_steps=6,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("先向上滚动回到回答顶部，然后总结核心要点")
        self.assertTrue(res.success)
        # Step 1: LLM initiates SCROLL_UP & hands off -> Step 2: Jev executes SCROLL_UP inside EXTRACT -> Step 3: returns to LLM to extract & finish
        self.assertEqual([s.action.source for s in res.steps], ["llm", "jev", "llm"])
        self.assertEqual(jev.calls, 1)
        self.assertEqual(llm.call_count, 2)

    def test_extract_delegated_jev_done_hands_back_without_finishing_goal(self) -> None:
        class TopReadyDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.scrolled = False

            def get_foreground_app(self):
                return ("com.demo.qa", "EntryAbility")

            def dump_layout(self):
                txt = "最终结论：已到达顶部" if self.scrolled else "底部段落"
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {"attributes": {"type": "Text", "text": txt, "clickable": False, "bounds": "[60,300][1200,700]"}, "children": []},
                        {"attributes": {"type": "Button", "text": "赞同", "clickable": True, "bounds": "[60,2400][300,2520]"}, "children": []},
                    ],
                }

            def scroll_up(self) -> None:
                self.scrolled = True

        class DoneReturnJev(MockJevClient):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def system_one(self, state, questions, **kwargs):
                self.calls += 1
                assert "DONE" in questions.get("action", {}).get("criteria", {})
                return JevResponse(
                    model="mock-jev",
                    choices={"action": JevChoiceResult(choice="DONE", probabilities={"DONE": 0.90}, confidence=0.90)},
                    input_tokens=100,
                    latency_ms=10.0,
                )

        class FinalExtractLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [{"kind": "extract", "intent": "回到顶部读取结论", "target_app": "com.demo.qa"}],
                    100,
                    30,
                    10.0,
                )

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                if self.call_count == 1:
                    return LLMDecision(
                        action="SCROLL_UP",
                        handoff="jev",
                        subgoal="确认已在顶部后交回LLM",
                        step_status="in_progress",
                        reasoning="先上滑回到顶部",
                    )
                return LLMDecision(
                    action="DONE",
                    step_status="done",
                    step_result="最终结论：已到达顶部",
                    reasoning="Jev交回后完成信息提取",
                )

        jev = DoneReturnJev()
        llm = FinalExtractLLM()
        agent = HarmonyMobileJevAgent(
            driver=TopReadyDriver(),
            jev_client=jev,
            llm_client=llm,
            brain="hybrid",
            auto_launch_app=False,
            max_steps=5,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("回到顶部读取结论")
        self.assertTrue(res.success)
        self.assertEqual([s.action.source for s in res.steps], ["llm", "llm"])
        self.assertEqual(jev.calls, 1)
        self.assertEqual(res.steps[-1].action.action, ActionType.DONE)
        self.assertIn("Jev交回后完成信息提取", res.steps[-1].action.note)
        self.assertEqual(llm.call_count, 2)

    def test_search_results_criteria_reserves_body_cards_over_ai_search_tabs(self) -> None:
        from harmony_mobile_jev.cognition.criteria import build_interactive_criteria

        elements = [
            UIElement(0, "TextInput", "如何看待华为手机", "search_input", "", Bounds(120, 140, 1020, 230), True, False, True),
            UIElement(1, "Text", "综合", "", "", Bounds(60, 270, 200, 340), True, False, False),
            UIElement(2, "Text", "AI搜索", "", "", Bounds(220, 270, 400, 340), True, False, False),
            UIElement(3, "Text", "用户", "", "", Bounds(420, 270, 560, 340), True, False, False),
            UIElement(4, "Text", "实时", "", "", Bounds(580, 270, 720, 340), True, False, False),
            UIElement(5, "Text", "文章", "", "", Bounds(740, 270, 880, 340), True, False, False),
            UIElement(6, "Text", "话题", "", "", Bounds(900, 270, 1040, 340), True, False, False),
            UIElement(7, "Row", "AI搜索总结卡片", "", "", Bounds(40, 380, 1220, 540), True, False, False),
        ]
        # Body content cards starting at y=580
        for k in range(8, 16):
            txt = (
                "如何看待华为手机影像与系统体验 | 2.4万赞同"
                if k == 8
                else f"华为手机讨论卡片_{k} | 回答"
            )
            elements.append(
                UIElement(
                    k, "Column", txt, "", "",
                    Bounds(40, 580 + (k - 8) * 210, 1220, 760 + (k - 8) * 210),
                    True, False, False,
                )
            )
        elements.extend([
            UIElement(16, "Column", "首页", "", "", Bounds(40, 2540, 300, 2680), True, False, False),
            UIElement(17, "Column", "我的", "", "", Bounds(900, 2540, 1200, 2680), True, False, False),
        ])
        scr = NormalizedScreen(elements=elements, fingerprint="fp_search_dense", foreground_bundle="com.demo.qa")
        crit = build_interactive_criteria(
            scr,
            max_items=12,
            goal="打开搜索结果中的第一个相关问题 如何看待华为手机",
            boost_search_ui=False,
            compact=True,
        )
        self.assertIn("8", crit)
        self.assertNotIn("0", crit)  # Search input bar should not crowd out body results on results page
        body_kept = sum(1 for k in crit if 8 <= int(k) <= 15)
        self.assertGreaterEqual(body_kept, 8)
        self.assertIn("tab", scr.element_zone_tag(elements[2]))
        self.assertIn("tab", scr.element_zone_tag(elements[2], compact_for_jev=True))
        self.assertNotIn("tab", crit["8"])
        self.assertIn("card", scr.element_zone_tag(elements[8]))

    def test_cross_fp_repeat_tap_guard_excludes_stuck_element_even_when_fp_shifts(self) -> None:
        class ShiftingTabDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.clicks = 0
                self.selected_card = False

            def get_foreground_app(self):
                return ("com.demo.qa", "EntryAbility")

            def dump_layout(self):
                if self.selected_card:
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {"attributes": {"type": "Button", "text": "赞同", "clickable": True, "bounds": "[60,2400][300,2520]"}, "children": []},
                            {"attributes": {"type": "Text", "text": "详情正文：已打开第一条回答", "clickable": False, "bounds": "[60,300][1200,700]"}, "children": []},
                        ],
                    }
                # Slightly shifting tab text mutates fp on every tap of idx=0
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {"attributes": {"type": "Text", "id": "tab_user", "text": f"用户({self.clicks})", "clickable": True, "bounds": "[220,270][380,340]"}, "children": []},
                        {"attributes": {"type": "Column", "id": "first_answer", "text": "第一个回答正文", "clickable": True, "bounds": "[40,600][1220,900]"}, "children": []},
                    ],
                }

            def tap(self, x: int, y: int) -> None:
                if y < 400:
                    self.clicks += 1
                else:
                    self.selected_card = True

        seen_targets: list[set[str]] = []

        class TabLoopJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                t_crit = questions.get("target", {}).get("criteria", {})
                seen_targets.append(set(t_crit.keys()))
                if "0" in t_crit:
                    return JevResponse(
                        model="mock-jev",
                        choices={
                            "action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.70}, confidence=0.70),
                            "target": JevChoiceResult(choice="0", probabilities={"0": 0.70}, confidence=0.70),
                        },
                        input_tokens=100,
                        latency_ms=10.0,
                    )
                if "DONE" in questions.get("action", {}).get("criteria", {}):
                    return JevResponse(
                        model="mock-jev",
                        choices={"action": JevChoiceResult(choice="DONE", probabilities={"DONE": 0.90}, confidence=0.90)},
                        input_tokens=100,
                        latency_ms=10.0,
                    )
                return JevResponse(
                    model="mock-jev",
                    choices={
                        "action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.90}, confidence=0.90),
                        "target": JevChoiceResult(choice="1", probabilities={"1": 0.90}, confidence=0.90),
                    },
                    input_tokens=100,
                    latency_ms=10.0,
                )

        class PlanLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [
                        {"kind": "navigate", "intent": "打开第一个回答", "target_app": "com.demo.qa", "step_budget": 6},
                        {"kind": "extract", "intent": "读取详情正文", "target_app": "com.demo.qa"},
                    ],
                    100,
                    30,
                    10.0,
                )

            def decide(self, **kwargs) -> LLMDecision:
                return LLMDecision(action="DONE", step_status="done", step_result="详情正文：已打开第一条回答", reasoning="已完成")

        agent = HarmonyMobileJevAgent(
            driver=ShiftingTabDriver(),
            jev_client=TabLoopJev(),
            llm_client=PlanLLM(),
            brain="hybrid",
            auto_launch_app=False,
            max_steps=6,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开应用并查看第一个回答内容")
        self.assertTrue(res.success)
        # Step 1 tapped idx=0 ("tab_user"); immediate repeat-key guard excludes "0" already on Step 2 so Jev picks idx=1!
        self.assertGreaterEqual(len(seen_targets), 2)
        self.assertNotIn("0", seen_targets[1])

    def test_stale_background_foreground_bundle_overridden_by_dominant_ui_tree(self) -> None:
        from harmony_mobile_jev.cognition.router import EscalationRouter
        from harmony_mobile_jev.perception.ui_normalizer import normalize_harmony_layout

        # Driver reports a stale sticky #FOREGROUND app (e.g. WeLink) while visible UI tree belongs to Zhihu
        tree = {
            "attributes": {"type": "RootNode", "bounds": "[0,0][1260,2720]"},
            "children": [
                {"attributes": {"type": "Text", "bundleName": "com.zhihu.hmos", "abilityName": "EntryAbility", "text": "热榜", "clickable": True, "bounds": "[40,200][300,300]"}, "children": []},
                {"attributes": {"type": "Text", "bundleName": "com.zhihu.hmos", "text": "关注", "clickable": True, "bounds": "[320,200][580,300]"}, "children": []},
                {"attributes": {"type": "Row", "bundleName": "com.zhihu.hmos", "text": "搜索框", "clickable": True, "bounds": "[60,120][1180,190]"}, "children": []},
            ],
        }
        scr = normalize_harmony_layout(tree, foreground_bundle="com.huawei.it.welink")
        self.assertEqual(scr.foreground_bundle, "com.zhihu.hmos")
        self.assertEqual(scr.foreground_ability, "EntryAbility")

        esc = EscalationRouter().evaluate(
            mode="goal",
            screen=scr,
            chosen_act=ActionType.TAP,
            conf=0.88,
            hybrid_conf_threshold=0.35,
            expected_app_bundles={"com.zhihu.hmos"},
        )
        self.assertFalse(any("app_drift" in r for r in esc.reasons))

        # Even if dumpLayout only stamps bundleName on a single container node, it still overrides stale driver bundle
        single_bundle_tree = {
            "attributes": {"type": "RootNode", "bounds": "[0,0][1260,2720]"},
            "children": [
                {"attributes": {"type": "Row", "bundleName": "com.zhihu.hmos", "text": "搜索框", "clickable": True, "bounds": "[60,120][1180,190]"}, "children": []},
                {"attributes": {"type": "Text", "text": "热榜", "clickable": True, "bounds": "[40,220][300,300]"}, "children": []},
            ],
        }
        scr_single = normalize_harmony_layout(single_bundle_tree, foreground_bundle="com.huawei.it.welink")
        self.assertEqual(scr_single.foreground_bundle, "com.zhihu.hmos")

    def test_llm_in_app_action_calibrates_false_app_drift_bundle(self) -> None:
        class OmittedBundleDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.step = 0

            def list_installed_apps(self):
                return ["com.zhihu.hmos", "com.huawei.it.welink"]

            def get_foreground_app(self):
                # Driver keeps reporting stale mission while layout has no bundleName attrs
                return ("com.huawei.it.welink", "MainAbility")

            def dump_layout(self):
                self.step += 1
                if self.step == 1:
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [{"attributes": {"type": "Row", "text": "搜索框", "clickable": True, "bounds": "[60,120][1180,190]"}, "children": []}],
                    }
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [{"attributes": {"type": "Button", "text": "进入回答", "clickable": True, "bounds": "[60,400][500,520]"}, "children": []}],
                }

        class DriftCalibrateJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                if "DONE" in questions.get("action", {}).get("criteria", {}):
                    return JevResponse(
                        model="mock-jev",
                        choices={"action": JevChoiceResult(choice="DONE", probabilities={"DONE": 0.90}, confidence=0.90)},
                        input_tokens=100,
                        latency_ms=10.0,
                    )
                return JevResponse(
                    model="mock-jev",
                    choices={
                        "action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.88}, confidence=0.88),
                        "target": JevChoiceResult(choice="0", probabilities={"0": 0.88}, confidence=0.88),
                    },
                    input_tokens=100,
                    latency_ms=10.0,
                )

        class DriftCalibrateLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [
                        {"kind": "navigate", "intent": "进入目标页", "target_app": "com.zhihu.hmos"},
                        {"kind": "navigate", "intent": "点击进入回答", "target_app": "com.zhihu.hmos"},
                    ],
                    100,
                    30,
                    10.0,
                )

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                return LLMDecision(action="TAP", target_index=0, handoff="jev", reasoning="当前已在目标页内，点击搜索框")

        llm = DriftCalibrateLLM()
        agent = HarmonyMobileJevAgent(
            driver=OmittedBundleDriver(),
            jev_client=DriftCalibrateJev(),
            llm_client=llm,
            brain="hybrid",
            auto_launch_app=False,
            max_steps=4,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开知乎，先点击搜索框，然后查看第一个回答")
        self.assertTrue(res.success)
        # Step 1 triggers app_drift -> LLM confirms in-app TAP -> Step 2-3 skip repeat app_drift and complete via Jev
        self.assertEqual(llm.call_count, 1)
        self.assertEqual(res.steps[0].action.source, "llm")
        self.assertTrue(all(s.action.source == "jev" for s in res.steps[1:]))

    def test_post_long_press_clipboard_completion_stays_with_llm(self) -> None:
        class CopyMenuDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.stage = "article"

            def list_installed_apps(self):
                return ["com.demo.qa"]

            def get_foreground_app(self):
                return ("com.demo.qa", "EntryAbility")

            def dump_layout(self):
                if self.stage == "article":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {"attributes": {"type": "Text", "text": "第一句话正文内容", "clickable": True, "bounds": "[60,400][1180,560]"}, "children": []},
                            {"attributes": {"type": "Button", "text": "赞同", "clickable": True, "bounds": "[60,2400][300,2520]"}, "children": []},
                        ],
                    }
                if self.stage == "menu_open":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {"attributes": {"type": "SelectMenuButton", "text": "复制", "clickable": True, "bounds": "[300,260][460,340]"}, "children": []},
                            {"attributes": {"type": "Text", "text": "第一句话正文内容", "clickable": True, "bounds": "[60,400][1180,560]"}, "children": []},
                        ],
                    }
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {"attributes": {"type": "Text", "text": "已复制到剪切板", "clickable": False, "bounds": "[300,2200][960,2300]"}, "children": []},
                        {"attributes": {"type": "Button", "text": "赞同", "clickable": True, "bounds": "[60,2400][300,2520]"}, "children": []},
                    ],
                }

            def long_press(self, x: int, y: int) -> None:
                self.stage = "menu_open"

            def tap(self, x: int, y: int) -> None:
                if self.stage == "menu_open":
                    self.stage = "copied"

        class CopySpyJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                # Even if Jev would emit DONE, it must NOT be called after LONG_PRESS until LLM copies & emits DONE
                raise AssertionError("Jev should not run after LONG_PRESS while copy menu is open")

        class CopyFlowLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                # Intentionally simulate a planner that ends at `extract` despite clipboard requirement
                return (
                    [{"kind": "extract", "intent": "读取第一个回答第一句话", "target_app": "com.demo.qa"}],
                    100,
                    30,
                    10.0,
                )

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                if self.call_count == 1:
                    return LLMDecision(
                        action="LONG_PRESS",
                        target_index=0,
                        step_status="done",
                        step_result="第一句话正文内容",
                        handoff="jev",  # Even with stale handoff="jev", LONG_PRESS must stay with LLM
                        reasoning="长按该句以弹出复制菜单",
                    )
                if self.call_count == 2:
                    return LLMDecision(
                        action="TAP",
                        target_index=0,
                        handoff="llm",
                        reasoning="点击复制写入剪切板",
                    )
                return LLMDecision(action="DONE", reasoning="已复制第一句话写入剪切板")

        driver = CopyMenuDriver()
        llm = CopyFlowLLM()
        agent = HarmonyMobileJevAgent(
            driver=driver,
            jev_client=CopySpyJev(),
            llm_client=llm,
            brain="hybrid",
            auto_launch_app=False,
            max_steps=5,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开应用找到第一个回答复制第一句话写入剪切板")
        self.assertTrue(res.success)
        self.assertEqual(driver.stage, "copied")
        self.assertEqual([s.action.action for s in res.steps], [ActionType.LONG_PRESS, ActionType.TAP, ActionType.DONE])
        self.assertEqual(llm.call_count, 3)

    def test_submit_pending_promotes_search_button_and_results_demote_top_search_bar(self) -> None:
        from harmony_mobile_jev.cognition.criteria import build_interactive_criteria

        # (a) Input page with query already typed + "搜索" button -> submit_pending promotes "搜索"
        input_els = [
            UIElement(0, "TextInput", "如何看待华为手机", "search_input", "", Bounds(120, 140, 960, 230), True, False, True),
            UIElement(1, "Text", "搜索", "search_btn", "", Bounds(980, 140, 1180, 230), True, False, False),
        ] + [
            UIElement(k, "Row", f"联想建议_{k}", "", "", Bounds(60, 280 + k * 90, 1180, 350 + k * 90), True, False, False)
            for k in range(2, 14)
        ]
        scr_in = NormalizedScreen(elements=input_els, fingerprint="fp_in", foreground_bundle="com.demo.qa")
        crit_sub = build_interactive_criteria(
            scr_in,
            max_items=8,
            goal="打开与如何看待华为手机相关的结果",
            boost_search_ui=False,
            submit_pending=True,
            compact=True,
        )
        self.assertIn("1", crit_sub)

        # (b) Results page -> top search bar containing exact query must be demoted so body cards win
        res_els = [
            UIElement(0, "Row", "如何看待华为手机", "search_bar", "", Bounds(120, 140, 1020, 230), True, False, False),
            UIElement(1, "Text", "综合", "", "", Bounds(60, 270, 200, 340), True, False, False),
            UIElement(2, "Text", "用户", "", "", Bounds(220, 270, 360, 340), True, False, False),
            UIElement(3, "Text", "AI搜索", "", "", Bounds(380, 270, 560, 340), True, False, False),
        ] + [
            UIElement(k, "Column", f"如何看待华为手机回答卡片_{k}", "", "", Bounds(40, 420 + (k - 4) * 200, 1220, 590 + (k - 4) * 200), True, False, False)
            for k in range(4, 15)
        ]
        scr_res = NormalizedScreen(elements=res_els, fingerprint="fp_res", foreground_bundle="com.demo.qa")
        crit_res = build_interactive_criteria(
            scr_res,
            max_items=10,
            goal="打开第一个回答 如何看待华为手机",
            boost_search_ui=False,
            submit_pending=False,
            compact=True,
        )
        self.assertNotIn("0", crit_res)
        self.assertIn("4", crit_res)

    def test_low_conf_escape_back_after_llm_escalates_instead_of_leaving_page(self) -> None:
        from harmony_mobile_jev.cognition.router import EscalationRouter

        scr = NormalizedScreen(
            elements=[
                UIElement(0, "Column", "回答卡片", "", "", Bounds(40, 420, 1220, 620), True, False, False),
            ],
            fingerprint="fp_page",
            foreground_bundle="com.demo.qa",
        )
        router = EscalationRouter()
        esc = router.evaluate(
            mode="goal",
            screen=scr,
            chosen_act=ActionType.BACK,
            conf=0.35,
            hybrid_conf_threshold=0.35,
            action_history=[("TAP", "llm")],
        )
        self.assertTrue(any("unsafe_escape" in r for r in esc.reasons))

    def test_overridden_horizontal_tab_stays_blacklisted_across_many_steps(self) -> None:
        class PersistentTabDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.turn = 0
                self.done_card = False

            def list_installed_apps(self):
                return ["com.demo.qa"]

            def get_foreground_app(self):
                return ("com.demo.qa", "EntryAbility")

            def dump_layout(self):
                self.turn += 1
                if self.done_card:
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {"attributes": {"type": "Button", "text": "赞同", "clickable": True, "bounds": "[60,2400][300,2520]"}, "children": []},
                            {"attributes": {"type": "Text", "text": "回答正文完成", "clickable": False, "bounds": "[60,300][1200,700]"}, "children": []},
                        ],
                    }
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {"attributes": {"type": "Text", "id": "tab_user", "text": "用户", "clickable": True, "bounds": "[60,270][200,340]"}, "children": []},
                        {"attributes": {"type": "Text", "id": "tab_all", "text": "综合", "clickable": True, "bounds": "[220,270][360,340]"}, "children": []},
                        {"attributes": {"type": "Text", "id": "tab_ai", "text": "AI搜索", "clickable": True, "bounds": "[380,270][560,340]"}, "children": []},
                        {"attributes": {"type": "Column", "id": "card_1", "text": f"第一个回答卡片_{self.turn}", "clickable": True, "bounds": "[40,600][1220,900]"}, "children": []},
                    ],
                }

            def tap(self, x: int, y: int) -> None:
                if y >= 500:
                    self.done_card = True

        seen_target_keys: list[set[str]] = []

        class SpyTabJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                t_keys = set((questions.get("target") or {}).get("criteria", {}).keys())
                seen_target_keys.append(t_keys)
                if "DONE" in questions.get("action", {}).get("criteria", {}):
                    return JevResponse(
                        model="mock-jev",
                        choices={"action": JevChoiceResult(choice="DONE", probabilities={"DONE": 0.90}, confidence=0.90)},
                        input_tokens=100,
                        latency_ms=10.0,
                    )
                if "0" in t_keys:
                    # Try picking wrong tab "用户" on Step 1; triggers low_conf on Step 1 -> LLM overrides
                    return JevResponse(
                        model="mock-jev",
                        choices={
                            "action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.25}, confidence=0.25),
                            "target": JevChoiceResult(choice="0", probabilities={"0": 0.25}, confidence=0.25),
                        },
                        input_tokens=100,
                        latency_ms=10.0,
                    )
                # After "用户" is permanently blacklisted, pick card_1 ("3")
                return JevResponse(
                    model="mock-jev",
                    choices={
                        "action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.90}, confidence=0.90),
                        "target": JevChoiceResult(choice="3", probabilities={"3": 0.90}, confidence=0.90),
                    },
                    input_tokens=100,
                    latency_ms=10.0,
                )

        class SwitchTabLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [
                        {"kind": "navigate", "intent": "打开综合结果中的第一个回答", "target_app": "com.demo.qa"},
                        {"kind": "extract", "intent": "读取回答正文", "target_app": "com.demo.qa"},
                    ],
                    100,
                    30,
                    10.0,
                )

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                if self.call_count == 1:
                    return LLMDecision(action="TAP", target_index=1, handoff="jev", reasoning="切回综合标签")
                return LLMDecision(action="DONE", step_status="done", step_result="回答正文完成", reasoning="完成提取")

        # First let Step 1 execute Jev's tap on idx=0 (high conf), then Step 2 LLM overrides idx=0 -> permanent blacklist!
        class TwoStepTabJev(SpyTabJev):
            def system_one(self, state, questions, **kwargs):
                t_keys = set((questions.get("target") or {}).get("criteria", {}).keys())
                seen_target_keys.append(t_keys)
                if len(seen_target_keys) == 1:
                    return JevResponse(
                        model="mock-jev",
                        choices={
                            "action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.80}, confidence=0.80),
                            "target": JevChoiceResult(choice="0", probabilities={"0": 0.80}, confidence=0.80),
                        },
                        input_tokens=100,
                        latency_ms=10.0,
                    )
                if len(seen_target_keys) == 2:
                    return JevResponse(
                        model="mock-jev",
                        choices={
                            "action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.20}, confidence=0.20),
                            "target": JevChoiceResult(choice="0", probabilities={"0": 0.20}, confidence=0.20),
                        },
                        input_tokens=100,
                        latency_ms=10.0,
                    )
                if "DONE" in questions.get("action", {}).get("criteria", {}):
                    return JevResponse(
                        model="mock-jev",
                        choices={"action": JevChoiceResult(choice="DONE", probabilities={"DONE": 0.90}, confidence=0.90)},
                        input_tokens=100,
                        latency_ms=10.0,
                    )
                return JevResponse(
                    model="mock-jev",
                    choices={
                        "action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.90}, confidence=0.90),
                        "target": JevChoiceResult(choice="3", probabilities={"3": 0.90}, confidence=0.90),
                    },
                    input_tokens=100,
                    latency_ms=10.0,
                )

        agent = HarmonyMobileJevAgent(
            driver=PersistentTabDriver(),
            jev_client=TwoStepTabJev(),
            llm_client=SwitchTabLLM(),
            brain="hybrid",
            auto_launch_app=False,
            max_steps=6,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开应用并查看第一个回答")
        self.assertTrue(res.success)
        # On Step 3+ ("seen_target_keys[2]"), "0" ("用户") is permanently excluded from target options!
        self.assertGreaterEqual(len(seen_target_keys), 3)
        self.assertNotIn("0", seen_target_keys[2])

    def test_navigate_subgoal_relay_ttl_and_rich_recent_actions_to_jev(self) -> None:
        class RelayDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.page = "results"
                self.scroll_n = 0

            def get_foreground_app(self):
                return ("com.demo.qa", "MainAbility")

            def dump_layout(self):
                if self.page == "ai":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {"attributes": {"type": "Text", "text": "AI总结中", "clickable": False, "bounds": "[60,300][600,400]"}, "children": []},
                            {"attributes": {"type": "Button", "text": "继续追问", "clickable": True, "bounds": "[60,900][400,1020]"}, "children": []},
                        ],
                    }
                if self.page == "detail":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {"attributes": {"type": "Text", "text": "回答正文：第一句话完成。", "clickable": False, "bounds": "[60,400][1180,700]"}, "children": []},
                        ],
                    }
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {"attributes": {"type": "Button", "text": "AI搜索", "clickable": True, "bounds": "[400,260][620,340]"}, "children": []},
                        {"attributes": {"type": "Column", "text": "如何看待华为手机问题卡片", "clickable": True, "bounds": "[60,520][1200,760]"}, "children": []},
                        {"attributes": {"type": "Column", "text": f"相关推荐_{self.scroll_n}", "clickable": True, "bounds": "[60,820][1200,1040]"}, "children": []},
                    ],
                }

            def tap(self, x: int, y: int) -> None:
                if self.page == "results" and y < 400:
                    self.page = "ai"
                elif self.page == "results" and y >= 450:
                    self.page = "detail"

            def press_back(self) -> None:
                if self.page == "ai":
                    self.page = "results"

            def swipe(self, x1: int, y1: int, x2: int, y2: int, speed: int = 1200) -> None:
                self.scroll_n += 1

        jev_calls: list[dict] = []
        events: list[dict] = []

        class RelayJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                jev_calls.append({"state": state, "questions": questions})
                idx_call = len(jev_calls)
                if idx_call == 1:
                    # Step 1: wrongly taps AI搜索 with high confidence -> navigates to ai page
                    return JevResponse(
                        model="mock-jev",
                        choices={
                            "action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.85}, confidence=0.85),
                            "target": JevChoiceResult(choice="0", probabilities={"0": 0.85}, confidence=0.85),
                        },
                        input_tokens=100,
                        latency_ms=10.0,
                    )
                if idx_call == 2:
                    # Step 2: blocked on ai page -> escalates cleanly to LLM without thresholds
                    return JevResponse(
                        model="m",
                        choices={"action": JevChoiceResult(choice="BLOCKED", probabilities={"BLOCKED": 0.9}, confidence=0.9)},
                        input_tokens=100,
                        latency_ms=10.0,
                    )
                if idx_call in {3, 4}:
                    # Steps 3 & 4 (TTL=2): observe relayed subgoal for 2 turns via SCROLL_DOWN
                    return JevResponse(
                        model="mock-jev",
                        choices={
                            "action": JevChoiceResult(choice="SCROLL_DOWN", probabilities={"SCROLL_DOWN": 0.80}, confidence=0.80),
                        },
                        input_tokens=100,
                        latency_ms=10.0,
                    )
                if idx_call == 5:
                    # Step 5 (TTL exhausted): should have reverted to original step intent; tap question card
                    return JevResponse(
                        model="mock-jev",
                        choices={
                            "action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.90}, confidence=0.90),
                            "target": JevChoiceResult(choice="1", probabilities={"1": 0.90}, confidence=0.90),
                        },
                        input_tokens=100,
                        latency_ms=10.0,
                    )
                return JevResponse(
                    model="mock-jev",
                    choices={"action": JevChoiceResult(choice="DONE", probabilities={"DONE": 0.90}, confidence=0.90)},
                    input_tokens=100,
                    latency_ms=10.0,
                )

        class RescueNavLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [
                        {"kind": "navigate", "intent": "查找问题并进入回答", "target_app": "com.demo.qa", "step_budget": 10},
                        {"kind": "extract", "intent": "读取回答第一句话", "target_app": "com.demo.qa"},
                    ],
                    100,
                    30,
                    10.0,
                )

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                if self.call_count == 1:
                    return LLMDecision(
                        action="BACK",
                        handoff="jev",
                        subgoal="点击华为手机问题卡片",
                        step_status="in_progress",
                        reasoning="误入AI搜索，先返回后点击目标问题",
                    )
                return LLMDecision(
                    action="DONE",
                    step_status="done",
                    step_result="第一句话完成。",
                    reasoning="已进入回答正文并提取",
                )

        agent = HarmonyMobileJevAgent(
            driver=RelayDriver(),
            jev_client=RelayJev(),
            llm_client=RescueNavLLM(),
            brain="hybrid",
            auto_launch_app=False,
            max_steps=8,
            step_delay_sec=0.0,
            on_event=events.append,
        )
        res = agent.run_goal("进入问题读取第一句话")
        self.assertTrue(res.success)
        # Step 3 & Step 4 Jev receive LLM's relayed subgoal; Step 5 TTL expired -> back to original intent
        self.assertEqual(jev_calls[2]["state"]["goal"], "点击华为手机问题卡片")
        self.assertIn("点击华为手机问题卡片", jev_calls[2]["questions"]["action"]["instructions"])
        self.assertEqual(jev_calls[3]["state"]["goal"], "点击华为手机问题卡片")
        self.assertEqual(jev_calls[4]["state"]["goal"], "查找问题并进入回答")
        self.assertTrue(any(e["type"] == "subgoal" and e.get("subgoal") == "点击华为手机问题卡片" for e in events))

        # Step 3 Jev recent_actions carries up to 2 entries with target label + screen transition effect
        ra_step3 = jev_calls[2]["state"].get("recent_actions", [])
        self.assertEqual(len(ra_step3), 2)
        self.assertEqual(ra_step3[0]["src"], "jev")
        self.assertEqual(ra_step3[0]["action"], "TAP")
        self.assertEqual(ra_step3[0]["target"], "AI搜索")
        self.assertEqual(ra_step3[0]["effect"], "changed")
        self.assertEqual(ra_step3[1]["src"], "llm")
        self.assertEqual(ra_step3[1]["action"], "BACK")
        self.assertEqual(ra_step3[1]["effect"], "changed")

    def test_app_criteria_ignores_generic_app_word_and_sanitizes_open_app(self) -> None:
        from harmony_mobile_jev.cognition.criteria import build_app_criteria, rank_installed_apps_for_llm
        from harmony_mobile_jev.core.intent import extract_target_app_names
        from harmony_mobile_jev.runtime.goal_runner import LoopState, _sanitize_open_app_action
        from harmony_mobile_jev.cognition.router import SystemTwoLease, WorkingMemory
        from harmony_mobile_jev.execution.guard import NavigationGuard

        # 1. Quoted app name and ignoring generic words like "桌面/应用"
        apps = extract_target_app_names('在桌面或应用列表中找到并打开"备忘录"应用')
        self.assertIn("备忘录", apps)
        self.assertNotIn("应用", apps)

        installed = [
            "com.htinns.application",
            "com.taobao.taobao4hmos",
            "com.zhihu.hmos",
            "com.huawei.hmos.settings",
            "com.huawei.hmos.notepad",
        ]
        # 2. build_app_criteria must rank notepad #1, never com.htinns.application because of "应用"->"app"
        crit = build_app_criteria(installed, '在桌面或应用列表中找到并打开"备忘录"应用', max_items=4)
        self.assertEqual(next(iter(crit)), "com.huawei.hmos.notepad")

        # 3. Multi-app LLM ranking must keep BOTH 2nd app (notepad) and 1st app (zhihu) ahead of third-party apps
        ranked = rank_installed_apps_for_llm(installed, "在知乎搜索复制后，打开备忘录写入保存", limit=3)
        self.assertIn("com.huawei.hmos.notepad", ranked)
        self.assertIn("com.zhihu.hmos", ranked)

        # 4. Hallucinated bundle (e.g. com.ohos.note) is deterministically corrected to installed bundle
        agent = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(scenario="compliant"),
            jev_client=MockJevClient(),
            llm_client=MockLLMClient(),
        )
        st = LoopState(
            goal="打开知乎复制后写入备忘录",
            installed_apps=installed,
            expected_app_bundles={"com.zhihu.hmos"},
            plan=PlanState(goal="打开知乎复制后写入备忘录", steps=[], planned_by_llm=False),
            desired_input_text=None,
            multi_phase_legacy=True,
            memory=WorkingMemory(),
            lease=SystemTwoLease(),
            nav_guard=NavigationGuard(),
        )
        act = AgentAction(action=ActionType.OPEN_APP, bundle_name="com.ohos.note", source="llm", note="打开备忘录")
        _sanitize_open_app_action(agent, st, act, current_bundle="com.zhihu.hmos")
        self.assertEqual(act.bundle_name, "com.huawei.hmos.notepad")

        # 5. If notepad is omitted from installed_apps, never rewrite com.huawei.hmos.notepad -> current_bundle (zhihu)
        partial_installed = ["com.zhihu.hmos", "com.ohos.UserFile.ExternalFileManager", "com.example.helloworld"]
        st_partial = LoopState(
            goal="打开知乎复制后写入备忘录",
            installed_apps=partial_installed,
            expected_app_bundles={"com.zhihu.hmos"},
            plan=PlanState(goal="打开知乎复制后写入备忘录", steps=[], planned_by_llm=False),
            desired_input_text=None,
            multi_phase_legacy=True,
            memory=WorkingMemory(),
            lease=SystemTwoLease(),
            nav_guard=NavigationGuard(),
        )
        act_np = AgentAction(
            action=ActionType.OPEN_APP,
            bundle_name="com.huawei.hmos.notepad",
            source="llm",
            note="剪贴板内容已就绪，下一步打开备忘录写入。",
        )
        _sanitize_open_app_action(agent, st_partial, act_np, current_bundle="com.zhihu.hmos")
        self.assertEqual(act_np.bundle_name, "com.huawei.hmos.notepad")

        # 6. With require_match=True, unmatched explicit target must return {} rather than random FileManager/helloworld
        self.assertEqual(
            build_app_criteria(partial_installed, "在备忘录中新建笔记，粘贴剪贴板内容并保存", max_items=4, require_match=True),
            {},
        )

    def test_guard_allows_back_on_first_screen_when_it_shows_a_back_affordance(self) -> None:
        from harmony_mobile_jev.execution.guard import NavigationGuard

        def _screen(elements: list[UIElement], fp: str) -> NormalizedScreen:
            return NormalizedScreen(
                elements=elements,
                fingerprint=fp,
                foreground_bundle="com.huawei.hmos.settings",
                screen_width=1260,
                screen_height=2720,
            )

        def _el(index: int, element_id: str, *, clickable: bool = True, left: int = 40, top: int = 200) -> UIElement:
            return UIElement(
                index=index, node_type="Image", text="", element_id=element_id, description="",
                bounds=Bounds(left, top, left + 120, top + 120),
                clickable=clickable, scrollable=False, editable=False,
            )

        back = AgentAction(action=ActionType.BACK)

        # App restored into a sub-page: first screen is anchored as "root" by observe(), but the
        # visible back chevron proves BACK is safe. Reproduces the T1 account-center deadlock.
        guard = NavigationGuard()
        account_center = _screen([_el(0, "img_hwid_accountcenter_back")], "fp_account_center")
        guard.observe(account_center)
        self.assertFalse(guard.is_at_app_root(account_center))
        self.assertFalse(
            guard.would_exit_expected_app(
                back, account_center, expected_app_bundles={"com.huawei.hmos.settings"}
            )
        )

        # Genuine root with no back affordance in the top-left region must still block BACK.
        guard_root = NavigationGuard()
        settings_home = _screen([_el(0, "settings_search_entry", top=200)], "fp_home")
        guard_root.observe(settings_home)
        self.assertTrue(guard_root.is_at_app_root(settings_home))
        self.assertTrue(
            guard_root.would_exit_expected_app(
                back, settings_home, expected_app_bundles={"com.huawei.hmos.settings"}
            )
        )

        # A back-looking element outside the top-left header region does not count.
        guard_low = NavigationGuard()
        low_back = _screen([_el(0, "btn_back", top=2000)], "fp_low")
        guard_low.observe(low_back)
        self.assertTrue(guard_low.is_at_app_root(low_back))

        # Non-clickable back element does not count.
        guard_static = NavigationGuard()
        static_back = _screen([_el(0, "img_back", clickable=False)], "fp_static")
        guard_static.observe(static_back)
        self.assertTrue(guard_static.is_at_app_root(static_back))

        # Words that merely contain "back" are not a back chevron; treating them as one would
        # let BACK through on a genuine root screen and pop the app off the task stack.
        for decoy in ("img_background", "feedback_btn", "callback_submit", "backdrop_layer"):
            guard_decoy = NavigationGuard()
            decoy_screen = _screen([_el(0, decoy)], f"fp_{decoy}")
            guard_decoy.observe(decoy_screen)
            self.assertTrue(guard_decoy.is_at_app_root(decoy_screen), decoy)

        # Separated and standalone forms still count.
        for real in ("img_back", "btn-back", "back", "ic_arrow_left"):
            guard_real = NavigationGuard()
            real_screen = _screen([_el(0, real)], f"fp_{real}")
            guard_real.observe(real_screen)
            self.assertFalse(guard_real.is_at_app_root(real_screen), real)

    def test_app_switch_subgoal_pre_escalates_instead_of_tapping_inside_old_app(self) -> None:
        class CrossAppLegacyDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.fg = "com.zhihu.hmos"

            def list_installed_apps(self):
                return ["com.ohos.sceneboard", "com.zhihu.hmos", "com.huawei.hmos.notepad"]

            def get_foreground_app(self):
                return (self.fg, "MainAbility")

            def start_app(self, bundle: str, ability: str = "EntryAbility") -> None:
                if bundle not in self.list_installed_apps():
                    raise RuntimeError("bm dump failed")
                self.fg = bundle

            def dump_layout(self):
                if self.fg == "com.huawei.hmos.notepad":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {"attributes": {"type": "Button", "text": "新建笔记", "clickable": True, "bounds": "[900,2400][1180,2560]"}, "children": []},
                        ],
                    }
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {"attributes": {"type": "Button", "text": "知乎某按钮", "clickable": True, "bounds": "[60,300][400,420]"}, "children": []},
                    ],
                }

        seen_hints: list[str] = []

        class LegacySwitchLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                raise RuntimeError("simulated transient plan failure")

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                seen_hints.append(kwargs.get("hybrid_hint", ""))
                if self.call_count == 1:
                    # Step 1 sets a cross-app switch subgoal while still in Zhihu
                    return LLMDecision(
                        action="WAIT",
                        handoff="jev",
                        subgoal="打开备忘录应用新建笔记",
                        reasoning="准备切换到备忘录",
                    )
                if self.call_count == 2:
                    # Also intentionally test hallucinated bundle correction -> com.ohos.note gets corrected!
                    return LLMDecision(
                        action="OPEN_APP",
                        bundle_name="com.ohos.note",
                        handoff="jev",
                        subgoal="点击新建笔记",
                        reasoning="打开备忘录",
                    )
                return LLMDecision(action="DONE", reasoning="已在备忘录")

        class AssertNotCalledInWrongAppJev(MockJevClient):
            def __init__(self) -> None:
                super().__init__()
                self.called_fg: list[str] = []

            def system_one(self, state, questions, **kwargs):
                self.called_fg.append(state.get("screen", ""))
                return JevResponse(
                    model="mock-jev",
                    choices={"action": JevChoiceResult(choice="DONE", probabilities={"DONE": 0.90}, confidence=0.90)},
                    input_tokens=100,
                    latency_ms=10.0,
                )

        jev = AssertNotCalledInWrongAppJev()
        llm = LegacySwitchLLM()
        agent = HarmonyMobileJevAgent(
            driver=CrossAppLegacyDriver(),
            jev_client=jev,
            llm_client=llm,
            brain="hybrid",
            auto_launch_app=False,
            max_steps=5,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开知乎查看然后打开备忘录写入")
        self.assertTrue(res.success)
        # Step 2 escalated directly via need_app_launch rather than letting Jev tap Zhihu buttons!
        self.assertGreaterEqual(len(seen_hints), 2)
        self.assertIn("need_app_launch(com.huawei.hmos.notepad)", seen_hints[1])
        self.assertTrue(all("com.zhihu.hmos" not in scr for scr in jev.called_fg))
        self.assertEqual(res.steps[1].action.bundle_name, "com.huawei.hmos.notepad")
        self.assertTrue(res.steps[1].executed)

    def test_deterministic_input_focus_unfocused_submit_pending_and_immediate_repeat_key_guard(self) -> None:
        from harmony_mobile_jev.execution.drivers.hmdriver2_driver import HmDriver2Adapter

        class SearchFlowDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.phase = "home_bar"

            def get_foreground_app(self):
                return ("com.demo.search", "MainAbility")

            def dump_layout(self):
                if self.phase == "home_bar":
                    # Non-editable top search bar showing previous query + extra unrelated buttons
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2844]"},
                        "children": [
                            {"attributes": {"type": "Row", "text": "华为手机性价比", "id": "top_search", "clickable": True, "editable": False, "bounds": "[80,140][1040,240]"}, "children": []},
                            {"attributes": {"type": "Button", "text": "推荐", "clickable": True, "bounds": "[60,400][300,500]"}, "children": []},
                        ],
                    }
                if self.phase == "focused":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2844]"},
                        "children": [
                            {"attributes": {"type": "TextInput", "text": "华为手机性价比", "clickable": True, "editable": True, "bounds": "[80,140][1000,240]"}, "children": []},
                            {"attributes": {"type": "Button", "text": "搜索", "clickable": True, "bounds": "[1020,140][1200,240]"}, "children": []},
                        ],
                    }
                # Typed & unfocused: top search bar is editable=False while showing typed query + top "搜索" submit button
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2844]"},
                    "children": [
                        {"attributes": {"type": "Row", "text": "如何看待华为手机", "id": "search_bar", "clickable": True, "editable": False, "bounds": "[80,140][1000,240]"}, "children": []},
                        {"attributes": {"type": "Button", "text": "搜索", "clickable": True, "bounds": "[1020,140][1200,240]"}, "children": []},
                        {"attributes": {"type": "Button", "text": "综合", "clickable": True, "bounds": "[60,280][200,360]"}, "children": []},
                        {"attributes": {"type": "Column", "text": "联想词1", "clickable": True, "bounds": "[60,420][1180,520]"}, "children": []},
                    ],
                }

            def tap(self, x: int, y: int) -> None:
                if self.phase == "home_bar" and y < 260:
                    self.phase = "focused"

            def input_text(self, x: int, y: int, text: str, *, clear: bool = False, submit: bool = False) -> None:
                if self.phase == "focused":
                    self.phase = "unfocused_filled"

        seen_targets: list[dict] = []

        class SearchFlowJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                t_crit = dict((questions.get("target") or {}).get("criteria") or {})
                seen_targets.append(t_crit)
                if len(seen_targets) == 1:
                    # Step 2 (focused): TYPE_TEXT
                    return JevResponse(
                        model="mock-jev",
                        choices={
                            "action": JevChoiceResult(choice="TYPE_TEXT", probabilities={"TYPE_TEXT": 0.90}, confidence=0.90),
                            "target": JevChoiceResult(choice="0", probabilities={"0": 0.90}, confidence=0.90),
                        },
                        input_tokens=100,
                        latency_ms=10.0,
                    )
                if len(seen_targets) == 2:
                    # Step 3 (unfocused_filled): tap "综合" first (to test immediate repeat-key guard on Step 4)
                    return JevResponse(
                        model="mock-jev",
                        choices={
                            "action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.85}, confidence=0.85),
                            "target": JevChoiceResult(choice="2", probabilities={"2": 0.85}, confidence=0.85),
                        },
                        input_tokens=100,
                        latency_ms=10.0,
                    )
                return JevResponse(
                    model="mock-jev",
                    choices={"action": JevChoiceResult(choice="DONE", probabilities={"DONE": 0.90}, confidence=0.90)},
                    input_tokens=100,
                    latency_ms=10.0,
                )

        class SearchFlowLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [
                        {"kind": "input", "intent": "搜索如何看待华为手机", "target_app": "com.demo.search", "input_text": "如何看待华为手机"},
                        {"kind": "navigate", "intent": "提交搜索并查看结果", "target_app": "com.demo.search"},
                    ],
                    100,
                    30,
                    10.0,
                )

        agent = HarmonyMobileJevAgent(
            driver=SearchFlowDriver(),
            jev_client=SearchFlowJev(),
            llm_client=SearchFlowLLM(),
            brain="hybrid",
            auto_launch_app=False,
            max_steps=6,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("搜索如何看待华为手机并读取结果")
        self.assertTrue(res.success)
        # Step 1 deterministically tapped top search bar (`source="planner"`, 0 tokens)
        self.assertEqual(res.steps[0].action.source, "planner")
        self.assertEqual(res.steps[0].action.action, ActionType.TAP)
        # Step 3 (unfocused_filled): submit_pending excluded the already-filled search_bar (`0`) even with editable=False
        self.assertNotIn("0", seen_targets[1])
        # Step 4: immediate repeat-key guard excluded "综合" (`2`) after Step 3 just tapped it on same screen!
        self.assertNotIn("2", seen_targets[2])

        # Also verify HmDriver2Adapter.observe_snapshot merges aa dump + dumpLayout in 1 shell call
        class FakeCombinedDriver:
            def __init__(self) -> None:
                self.shell_calls: list[str] = []
                self.current_app_calls = 0

            def shell(self, cmd: str) -> str:
                self.shell_calls.append(cmd)
                return (
                    "Mission ID #1\n  bundle name [com.demo.app]\n  main name [MainAbility]\n  state #FOREGROUND\n"
                    "__HMJEV_SPLIT__\nDumpLayout saved"
                )

            def current_app(self):
                self.current_app_calls += 1
                return ("com.demo.app", "MainAbility")

            def dump_hierarchy(self):
                return {"attributes": {"type": "RootNode"}, "children": []}

        class StubHdcHelper:
            REMOTE_LAYOUT_PATH = "/data/local/tmp/hmjev_layout.json"

            def __init__(self) -> None:
                self.recv_calls = 0

            def _recv_remote_layout(self):
                self.recv_calls += 1
                return {"attributes": {"type": "RootNode", "bounds": "[0,0][1260,2720]"}, "children": []}

        fake_drv = FakeCombinedDriver()
        stub_hdc = StubHdcHelper()
        adapter = HmDriver2Adapter(driver_instance=fake_drv, hdc_helper=stub_hdc)
        fg_b, fg_a, layout = adapter.observe_snapshot()
        self.assertEqual((fg_b, fg_a), ("com.demo.app", "MainAbility"))
        self.assertEqual(len(fake_drv.shell_calls), 1)
        self.assertEqual(fake_drv.current_app_calls, 0)
        self.assertEqual(stub_hdc.recv_calls, 1)

    def test_multi_app_init_and_steps_do_not_trigger_full_device_bm_dump_scan(self) -> None:
        from harmony_mobile_jev.core.intent import resolve_target_app_bundle

        find_calls: list[str] = []

        class CountingDriver(MockHarmonyDriver):
            def list_installed_apps(self):
                return ["com.ohos.sceneboard", "com.zhihu.hmos", "cn.samsclub.hm.app", "com.alipay.mobile.client"]

            def get_foreground_app(self):
                return ("com.zhihu.hmos", "MainAbility")

            def find_app_bundle(self, app_query: str, installed_apps=None):
                find_calls.append(app_query)
                return None

            def dump_layout(self):
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {"attributes": {"type": "Button", "text": "某按钮", "clickable": True, "bounds": "[60,300][300,420]"}, "children": []},
                    ],
                }

        class LegacyFallbackLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                # Also verify dotted target_app missing from installed_apps is kept without scanning device
                return (
                    [
                        {"kind": "launch", "intent": "打开知乎", "target_app": "com.zhihu.hmos"},
                        {"kind": "launch", "intent": "打开备忘录", "target_app": "com.huawei.hmos.notepad"},
                    ],
                    50,
                    20,
                    5.0,
                )

            def decide(self, **kwargs) -> LLMDecision:
                return LLMDecision(action="DONE", reasoning="done")

        drv = CountingDriver()
        self.assertIsNone(resolve_target_app_bundle(drv, "备忘录", drv.list_installed_apps(), allow_device_scan=False))
        self.assertEqual(find_calls, [])

        # Plan mode with missing dotted bundle keeps com.huawei.hmos.notepad and executes zero find_app_bundle scans
        agent = HarmonyMobileJevAgent(
            driver=drv,
            jev_client=MockJevClient(),
            llm_client=LegacyFallbackLLM(),
            brain="hybrid",
            auto_launch_app=True,
            max_steps=4,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开知乎复制后写入备忘录")
        self.assertTrue(res.success)
        self.assertEqual(find_calls, [])
        self.assertEqual(res.steps[0].action.action, ActionType.OPEN_APP)
        self.assertEqual(res.steps[0].action.bundle_name, "com.huawei.hmos.notepad")

    def test_nav_subgoal_no_subject_leak_header_demotion_and_failed_bundle_guard(self) -> None:
        from harmony_mobile_jev.cognition.criteria import build_interactive_criteria
        from harmony_mobile_jev.core.intent import probe_missing_system_bundles

        # 1. Header Custom bar echoing query_subject at top 7% must be demoted below answer cards
        els = [
            UIElement(0, "Custom", "如何看待华为手机", "", "", Bounds(260, 150, 880, 250), True, False, False),
        ] + [
            UIElement(k, "Column", f"无关选项_{k}", "", "", Bounds(40, 320 + k * 90, 1200, 390 + k * 90), True, False, False)
            for k in range(1, 20)
        ] + [
            UIElement(20, "Custom", "看待华为手机，最核心的结论是：偏科优等生。", "", "", Bounds(40, 2100, 1200, 2320), True, False, False),
        ]
        scr = NormalizedScreen(elements=els, fingerprint="fp_q", foreground_bundle="com.zhihu.hmos", screen_height=2844)
        crit = build_interactive_criteria(
            scr,
            max_items=6,
            goal="在问题页展开第1个回答并读取开头文字",
            query_subject="如何看待华为手机",
            boost_search_ui=False,
        )
        # Body answer card is kept; header query echo ("0") is demoted below top 6
        self.assertIn("20", crit)
        self.assertNotIn("0", crit)

        # 2. Targeted system bundle probe recovers missing notepad without full device scan
        class ProbeDriver:
            def __init__(self) -> None:
                self.probed: list[str] = []

            def _get_bundle_meta(self, bundle_name: str) -> str:
                self.probed.append(bundle_name)
                if bundle_name == "com.huawei.hmos.notepad":
                    return '{"name": "com.huawei.hmos.notepad", "mainElementName": "MainAbility"}'
                return "error: failed to get information"

        pdrv = ProbeDriver()
        probed_apps = probe_missing_system_bundles(pdrv, ["知乎", "备忘录"], ["com.zhihu.hmos"])
        self.assertIn("com.huawei.hmos.notepad", probed_apps)
        self.assertEqual(pdrv.probed, ["com.huawei.hmos.notepad"])

        # 3. End-to-end: nav_subgoal goal has NO （主题:...） contamination, unchanged TAP escalates to LLM,
        #    and failed OPEN_APP bundle is never retried a 2nd time!
        jev_goals: list[str] = []
        seen_hints: list[str] = []

        class QuestionPageDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.fg = "com.zhihu.hmos"

            def list_installed_apps(self):
                return ["com.ohos.sceneboard", "com.zhihu.hmos"]

            def get_foreground_app(self):
                return (self.fg, "MainAbility")

            def start_app(self, bundle: str, ability: str = "EntryAbility") -> None:
                if bundle == "com.huawei.hnotepad":
                    raise RuntimeError("bm dump failed")
                self.fg = bundle

            def press_home(self) -> None:
                self.fg = "com.ohos.sceneboard"

            def dump_layout(self):
                if self.fg == "com.ohos.sceneboard":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2844]"},
                        "children": [{"attributes": {"type": "Button", "text": "备忘录", "clickable": True, "bounds": "[100,400][300,600]"}, "children": []}],
                    }
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2844]"},
                    "children": [
                        {"attributes": {"type": "Custom", "text": "如何看待华为手机", "clickable": True, "bounds": "[260,150][880,250]"}, "children": []},
                        {"attributes": {"type": "Custom", "text": "看待华为手机，最核心的结论是：体验优先。", "clickable": True, "bounds": "[40,1500][1200,1900]"}, "children": []},
                    ],
                }

        class TraceJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                jev_goals.append(state.get("goal", ""))
                if len(jev_goals) == 1:
                    return JevResponse(model="m", choices={"action": JevChoiceResult("BLOCKED", {"BLOCKED": 0.9}, 0.9)}, input_tokens=80)
                if len(jev_goals) == 2:
                    # Step 2: Jev taps answer text (no fp change)
                    return JevResponse(
                        model="m",
                        choices={
                            "action": JevChoiceResult("TAP", {"TAP": 0.55}, 0.55),
                            "target": JevChoiceResult("1", {"1": 0.55}, 0.55),
                        },
                        input_tokens=80,
                    )
                return JevResponse(model="m", choices={"action": JevChoiceResult("DONE", {"DONE": 0.90}, 0.90)}, input_tokens=80)

        class TraceLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [
                        {"kind": "input", "intent": "输入关键词", "target_app": "com.zhihu.hmos", "input_text": "如何看待华为手机"},
                        {"kind": "navigate", "intent": "展开第1个回答", "target_app": "com.zhihu.hmos"},
                        {"kind": "extract", "intent": "读取回答", "target_app": "com.zhihu.hmos"},
                    ],
                    50,
                    20,
                    5.0,
                )

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                seen_hints.append(kwargs.get("hybrid_hint", ""))
                if self.call_count == 1:
                    return LLMDecision(action="TAP", target_index=1, handoff="jev", subgoal="在问题页展开第1个回答", reasoning="enter")
                if self.call_count == 2:
                    # Try bad bundle com.huawei.hnotepad (fails)
                    return LLMDecision(action="OPEN_APP", bundle_name="com.huawei.hnotepad", handoff="llm", reasoning="open1")
                if self.call_count == 3:
                    # LLM tries same bad bundle again -> guard converts to HOME instead of failing again!
                    return LLMDecision(action="OPEN_APP", bundle_name="com.huawei.hnotepad", handoff="llm", reasoning="open2")
                return LLMDecision(action="DONE", reasoning="done")

        # Mark input step done ahead of test or let navigate run cleanly
        llm = TraceLLM()
        drv = QuestionPageDriver()
        agent = HarmonyMobileJevAgent(
            driver=drv,
            jev_client=TraceJev(),
            llm_client=llm,
            brain="hybrid",
            auto_launch_app=False,
            max_steps=6,
            step_delay_sec=0.0,
        )
        # Override plan to start directly at NAVIGATE with input_text recorded from step 1
        class NavExtractLLM(TraceLLM):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [
                        {"kind": "navigate", "intent": "展开第1个回答", "target_app": "com.zhihu.hmos", "input_text": "如何看待华为手机"},
                        {"kind": "extract", "intent": "读取回答", "target_app": "com.zhihu.hmos"},
                    ],
                    50,
                    20,
                    5.0,
                )
        agent.llm = NavExtractLLM()
        res = agent.run_goal("搜索如何看待华为手机并读取第1个回答")
        self.assertTrue(res.success)
        # Jev received clean relayed subgoal WITHOUT "（主题:如何看待华为手机）"
        self.assertEqual(jev_goals[1], "在问题页展开第1个回答")
        # Step 2 catches dead-end/invalid_target immediately (or Step 3 catches nav_subgoal_unchanged)
        self.assertTrue(any(("nav_subgoal_unchanged" in h or "invalid_target" in h) for h in seen_hints))
        # Second attempt at failed com.huawei.hnotepad was converted cleanly to HOME
        self.assertTrue(any(s.action.action == ActionType.HOME and "failed_bundle_to_home:com.huawei.hnotepad" in s.action.note for s in res.steps))

    def test_write_step_uses_jev_for_pre_editor_nav_and_results_done_without_bounce(self) -> None:
        seen_done_flags: list[bool] = []
        seen_jev_goals: list[str] = []

        class SearchFlowDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.foreground_bundle = "com.huawei.hmos.notepad"
                self.stage = "note_detail"

            def list_installed_apps(self) -> list[str]:
                return ["com.huawei.hmos.notepad", "com.zhihu.hmos"]

            def get_foreground_app(self):
                return (self.foreground_bundle, "EntryAbility")

            def start_app(self, bundle_name: str, ability_name: str = "EntryAbility") -> None:
                self.foreground_bundle = bundle_name
                if bundle_name == "com.zhihu.hmos":
                    self.stage = "zhihu_home"

            def long_press(self, x: int, y: int) -> None:
                if self.stage == "note_detail":
                    self.stage = "copy_menu"

            def tap(self, x: int, y: int) -> None:
                if self.stage == "copy_menu":
                    self.stage = "copied"
                elif self.stage == "zhihu_home":
                    self.stage = "zhihu_input"

            def input_text(self, x: int, y: int, text: str, *, clear: bool = False, submit: bool = False) -> None:
                if self.stage == "zhihu_input":
                    self.stage = "zhihu_results"

            def dump_layout(self):
                if self.stage == "note_detail":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {"attributes": {"type": "Text", "text": "正文结论", "clickable": True, "bounds": "[60,400][1180,600]"}, "children": []},
                        ],
                    }
                if self.stage == "copy_menu":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {"attributes": {"type": "SelectMenuButton", "text": "复制", "clickable": True, "bounds": "[300,260][460,340]"}, "children": []},
                        ],
                    }
                if self.stage == "zhihu_home":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {"attributes": {"type": "Row", "text": "搜索入口", "clickable": True, "bounds": "[40,140][900,240]"}, "children": []},
                            {"attributes": {"type": "Row", "text": "大家都在搜", "clickable": True, "bounds": "[40,280][900,380]"}, "children": []},
                        ],
                    }
                if self.stage == "zhihu_input":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {"attributes": {"type": "TextInput", "text": "", "editable": True, "clickable": True, "bounds": "[40,140][980,240]"}, "children": []},
                            {"attributes": {"type": "Text", "text": "来自剪贴板", "clickable": True, "bounds": "[40,1800][900,1920]"}, "children": []},
                        ],
                    }
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {"attributes": {"type": "Text", "text": "正文结论 - 知乎搜索结果", "clickable": True, "bounds": "[60,400][1180,600]"}, "children": []},
                    ],
                }

        class SearchFlowJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                crit = (questions.get("action") or {}).get("criteria") or {}
                seen_done_flags.append("DONE" in crit)
                seen_jev_goals.append(state.get("goal", ""))
                if len(seen_done_flags) == 1:
                    return JevResponse(
                        model="m",
                        choices={
                            "action": JevChoiceResult("TAP", {"TAP": 0.85}, 0.85),
                            "target": JevChoiceResult("0", {"0": 0.90}, 0.90),
                        },
                        input_tokens=80,
                    )
                return JevResponse(
                    model="m",
                    choices={"action": JevChoiceResult("DONE", {"DONE": 0.92}, 0.92)},
                    input_tokens=80,
                )

        class SearchFlowLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [
                        {"kind": "extract", "intent": "读取正文并长按复制", "target_app": "com.huawei.hmos.notepad"},
                        {"kind": "launch", "intent": "打开知乎", "target_app": "com.zhihu.hmos"},
                        {"kind": "write", "intent": "在知乎搜索框粘贴备忘录内容并提交检索", "target_app": "com.zhihu.hmos"},
                    ],
                    60,
                    20,
                    5.0,
                )

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                if self.call_count == 1:
                    # Even if LLM sets step_status="done" on LONG_PRESS, lease must keep TAP 复制 before LAUNCH!
                    return LLMDecision(
                        action="LONG_PRESS",
                        target_index=0,
                        step_status="done",
                        step_result="正文结论",
                        memory=["正文结论"],
                        handoff="jev",
                        reasoning="长按正文",
                    )
                if self.call_count == 2:
                    return LLMDecision(action="TAP", target_index=0, handoff="jev", reasoning="点击复制")
                if self.call_count == 3:
                    # On zhihu_input, default handoff="jev" + TAP clipboard should NOT bounce to Jev!
                    return LLMDecision(action="TAP", target_index=1, handoff="jev", step_status="in_progress", reasoning="点击剪贴板")
                # On zhihu_input step 4, LLM submits TYPE_TEXT(submit=True)
                return LLMDecision(
                    action="TYPE_TEXT",
                    target_index=0,
                    text="正文结论",
                    submit=True,
                    handoff="jev",
                    step_status="in_progress",
                    reasoning="输入并提交",
                )

        drv = SearchFlowDriver()
        llm = SearchFlowLLM()
        agent = HarmonyMobileJevAgent(
            driver=drv,
            jev_client=SearchFlowJev(),
            llm_client=llm,
            brain="hybrid",
            auto_launch_app=False,
            max_steps=8,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("复制第一条备忘录，打开知乎搜索")
        self.assertTrue(res.success)
        self.assertEqual(drv.stage, "zhihu_results")
        # Step 1-2: LONG_PRESS + TAP 复制 (lease held before LAUNCH)
        # Step 3: planner OPEN_APP 知乎
        # Step 4: Jev navigates zhihu_home -> zhihu_input (DONE omitted on pre_write_nav!)
        # Step 5: LLM taps clipboard (no wasted Jev bounce despite handoff="jev")
        # Step 6: LLM TYPE_TEXT(submit=True)
        # Step 7: Jev confirms DONE on search results page!
        self.assertEqual([s.action.source for s in res.steps], ["llm", "llm", "planner", "jev", "llm", "llm", "jev"])
        self.assertEqual(seen_done_flags, [False, True])
        self.assertEqual(seen_jev_goals[0], "点击搜索栏进入搜索输入页")
        self.assertEqual(llm.call_count, 4)

        # Verify unique top search bar on WRITE still fires deterministic 0-token focus
        class UniqueBarDriver(SearchFlowDriver):
            def __init__(self) -> None:
                super().__init__()
                self.foreground_bundle = "com.zhihu.hmos"
                self.stage = "zhihu_home"

            def dump_layout(self):
                if self.stage == "zhihu_home":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {"attributes": {"type": "Row", "text": "搜索栏", "clickable": True, "bounds": "[40,140][900,240]"}, "children": []},
                        ],
                    }
                return super().dump_layout()

        class SingleWritePlanLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [{"kind": "write", "intent": "在知乎搜索框输入关键词并提交检索", "target_app": "com.zhihu.hmos"}],
                    40,
                    10,
                    5.0,
                )

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                return LLMDecision(action="TYPE_TEXT", target_index=0, text="正文结论", submit=True, step_status="in_progress", reasoning="submit")

        u_drv = UniqueBarDriver()
        u_llm = SingleWritePlanLLM()
        u_jev_calls: list[str] = []

        class DoneOnlyJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                u_jev_calls.append(state.get("goal", ""))
                return JevResponse(model="m", choices={"action": JevChoiceResult("DONE", {"DONE": 0.92}, 0.92)}, input_tokens=80)

        u_agent = HarmonyMobileJevAgent(
            driver=u_drv,
            jev_client=DoneOnlyJev(),
            llm_client=u_llm,
            brain="hybrid",
            auto_launch_app=False,
            max_steps=5,
            step_delay_sec=0.0,
        )
        u_res = u_agent.run_goal("复制备忘录内容再打开知乎搜索关键词")
        self.assertTrue(u_res.success)
        self.assertEqual([s.action.source for s in u_res.steps], ["planner", "llm", "jev"])
        self.assertEqual(u_llm.call_count, 1)
        self.assertEqual(len(u_jev_calls), 1)

    def test_repeat_editable_tap_guard_and_ab_oscillating_loop_pre_escalation(self) -> None:
        seen_target_keys: list[set[str]] = []

        class ToggleEditableDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.foreground_bundle = "com.taobao.taobao4hmos"
                self.expanded = False
                self.escaped = False

            def get_foreground_app(self):
                return (self.foreground_bundle, "EntryAbility")

            def tap(self, x: int, y: int) -> None:
                self.expanded = not self.expanded

            def press_back(self) -> None:
                self.escaped = True

            def dump_layout(self):
                if self.escaped:
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2844]"},
                        "children": [
                            {"attributes": {"type": "Text", "text": "商品详情页：生椰拿铁 ¥19.9", "clickable": False, "bounds": "[60,300][1200,500]"}, "children": []},
                        ],
                    }
                if not self.expanded:
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2844]"},
                        "children": [
                            {"attributes": {"type": "Button", "text": "取消", "clickable": True, "bounds": "[40,140][200,220]"}, "children": []},
                            {"attributes": {"type": "TextInput", "text": "瑞幸瑞幸咖啡", "editable": True, "clickable": True, "bounds": "[200,1650][906,1776]"}, "children": []},
                        ],
                    }
                # Simulated 4 extra upper nodes shift TextInput from index 1 -> index 5 (diff > 2)
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2844]"},
                    "children": [
                        {"attributes": {"type": "Button", "text": "帮写建议1", "clickable": True, "bounds": "[40,400][200,500]"}, "children": []},
                        {"attributes": {"type": "Button", "text": "帮写建议2", "clickable": True, "bounds": "[220,400][380,500]"}, "children": []},
                        {"attributes": {"type": "Button", "text": "帮写建议3", "clickable": True, "bounds": "[400,400][560,500]"}, "children": []},
                        {"attributes": {"type": "Button", "text": "帮写建议4", "clickable": True, "bounds": "[580,400][740,500]"}, "children": []},
                        {"attributes": {"type": "Button", "text": "取消", "clickable": True, "bounds": "[40,140][200,220]"}, "children": []},
                        {"attributes": {"type": "TextInput", "text": "瑞幸瑞幸咖啡", "editable": True, "clickable": True, "bounds": "[200,1650][906,1776]"}, "children": []},
                    ],
                }

        class ToggleJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                t_crit = questions.get("target", {}).get("criteria", {})
                seen_target_keys.append(set(t_crit.keys()))
                if len(seen_target_keys) == 1:
                    # Step 1 taps TextInput idx=1 at (553, 1713)
                    return JevResponse(
                        model="m",
                        choices={
                            "action": JevChoiceResult("TAP", {"TAP": 0.76}, 0.76),
                            "target": JevChoiceResult("1", {"1": 0.76}, 0.76),
                        },
                        input_tokens=80,
                    )
                if len(seen_target_keys) <= 3:
                    # Even after idx=5 ("瑞幸瑞幸咖啡") is blocked on Step 2, suppose Jev picks another toggle button
                    if not t_crit:
                        return JevResponse(
                            model="m",
                            choices={"action": JevChoiceResult("TAP", {"TAP": 0.70}, 0.70)},
                            input_tokens=80,
                        )
                    first_k = sorted(t_crit.keys())[0]
                    return JevResponse(
                        model="m",
                        choices={
                            "action": JevChoiceResult("TAP", {"TAP": 0.70}, 0.70),
                            "target": JevChoiceResult(first_k, {first_k: 0.70}, 0.70),
                        },
                        input_tokens=80,
                    )
                raise AssertionError("Step 4 should have pre-escalated via oscillating_loop before calling Jev")

        seen_hints: list[str] = []

        class ToggleLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [
                        {"kind": "navigate", "intent": "查看第一款瑞幸咖啡商品详情", "target_app": "com.taobao.taobao4hmos", "step_budget": 10},
                    ],
                    40,
                    10,
                    5.0,
                )

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                seen_hints.append(kwargs.get("hybrid_hint", ""))
                if self.call_count == 1:
                    return LLMDecision(action="BACK", reasoning="退出小艺面板")
                return LLMDecision(action="DONE", step_status="done", reasoning="done")

        drv = ToggleEditableDriver()
        llm = ToggleLLM()
        agent = HarmonyMobileJevAgent(
            driver=drv,
            jev_client=ToggleJev(),
            llm_client=llm,
            brain="hybrid",
            auto_launch_app=False,
            max_steps=6,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开淘宝查看瑞幸咖啡价格")
        self.assertTrue(res.success)
        # Step 2 (expanded, 6 elements) MUST already exclude idx=5 ("瑞幸瑞幸咖啡") despite count diff=4 & editable=True!
        self.assertNotIn("5", seen_target_keys[1])
        # Step 4 detected A->B->A->B ping-pong and pre-escalated via oscillating_loop BEFORE calling Jev!
        self.assertEqual(len(seen_target_keys), 3)
        self.assertTrue(any("oscillating_loop" in h for h in seen_hints))

        # Also verify already-filled TextInput is excluded even WITHOUT a top submit button (e.g. XComponent panel)
        filled_seen_targets: list[set[str]] = []

        class FilledNoTopBtnDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.foreground_bundle = "com.taobao.taobao4hmos"
                self.done = False

            def get_foreground_app(self):
                return (self.foreground_bundle, "EntryAbility")

            def tap(self, x: int, y: int) -> None:
                self.done = True

            def dump_layout(self):
                if self.done:
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2844]"},
                        "children": [
                            {"attributes": {"type": "Text", "text": "已选门店：瑞幸咖啡 ¥19.9", "clickable": False, "bounds": "[60,300][1200,500]"}, "children": []},
                            {"attributes": {"type": "Button", "text": "立即结算", "clickable": True, "bounds": "[60,2400][360,2520]"}, "children": []},
                        ],
                    }
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2844]"},
                    "children": [
                        {"attributes": {"type": "Button", "text": "去下单", "clickable": True, "bounds": "[60,600][360,700]"}, "children": []},
                        {"attributes": {"type": "Button", "text": "门店详情", "clickable": True, "bounds": "[420,600][720,700]"}, "children": []},
                        {"attributes": {"type": "TextInput", "text": "瑞幸瑞幸咖啡", "editable": True, "clickable": True, "bounds": "[200,1650][906,1776]"}, "children": []},
                    ],
                }

        class FilledNoTopBtnJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                t_crit = questions.get("target", {}).get("criteria", {})
                filled_seen_targets.append(set(t_crit.keys()))
                if len(filled_seen_targets) == 1:
                    first_k = sorted(t_crit.keys())[0]
                    return JevResponse(
                        model="m",
                        choices={
                            "action": JevChoiceResult("TAP", {"TAP": 0.85}, 0.85),
                            "target": JevChoiceResult(first_k, {first_k: 0.85}, 0.85),
                        },
                        input_tokens=80,
                    )
                return JevResponse(model="m", choices={"action": JevChoiceResult("DONE", {"DONE": 0.90}, 0.90)}, input_tokens=80)

        class FilledNoTopBtnLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                return (
                    [
                        {"kind": "navigate", "intent": "查看第一款瑞幸咖啡商品详情", "target_app": "com.taobao.taobao4hmos", "input_text": "瑞幸咖啡"},
                    ],
                    40,
                    10,
                    5.0,
                )

        f_agent = HarmonyMobileJevAgent(
            driver=FilledNoTopBtnDriver(),
            jev_client=FilledNoTopBtnJev(),
            llm_client=FilledNoTopBtnLLM(),
            brain="hybrid",
            auto_launch_app=False,
            max_steps=4,
            step_delay_sec=0.0,
        )
        f_res = f_agent.run_goal("打开淘宝搜索瑞幸咖啡，然后进入详情查看价格")
        self.assertTrue(f_res.success)
        # idx=2 ("瑞幸瑞幸咖啡" TextInput) MUST already be excluded on Step 1 despite no top submit button!
        self.assertEqual(filled_seen_targets[0], {"0", "1"})

    def test_probe_settings_ignores_settingsdata_and_init_survives_failed_launch(self) -> None:
        from harmony_mobile_jev.core.intent import probe_missing_system_bundles, resolve_target_app_bundle

        class ProbeDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.probed: list[str] = []

            def _get_bundle_meta(self, bundle_name: str) -> str:
                self.probed.append(bundle_name)
                if bundle_name in {"com.huawei.hmos.settings", "com.ohos.mms"}:
                    return f'"bundleName": "{bundle_name}", "mainAbility": "MainAbility"'
                return "error: failed to get information"

            def list_installed_apps(self) -> list[str]:
                return ["com.ohos.settingsdata"]

            def start_app(self, bundle_name: str, ability_name: str = "EntryAbility") -> None:
                if bundle_name == "com.ohos.settingsdata":
                    raise RuntimeError("Error Code:10104001 The specified ability does not exist")
                super().start_app(bundle_name, ability_name)

        drv = ProbeDriver()
        apps = probe_missing_system_bundles(drv, ["设置", "信息"], ["com.ohos.settingsdata"])
        self.assertIn("com.huawei.hmos.settings", apps)
        self.assertIn("com.ohos.mms", apps)
        self.assertEqual(
            resolve_target_app_bundle(drv, "设置", ["com.ohos.settingsdata", "com.huawei.hmos.settings"]),
            "com.huawei.hmos.settings",
        )
        self.assertIsNone(resolve_target_app_bundle(drv, "设置", ["com.ohos.settingsdata"], allow_device_scan=False))

        # Also ensure _init_loop_state does not crash if start_app fails for an initial start_bundle
        class FailPlanLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                raise RuntimeError("simulated plan failure")

        agent = HarmonyMobileJevAgent(
            driver=drv,
            jev_client=MockJevClient(),
            llm_client=FailPlanLLM(),
            brain="hybrid",
            auto_launch_app=True,
            max_steps=2,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开设置查看隐私", start_bundle="com.ohos.settingsdata")
        self.assertIsNotNone(res)

    def test_reactive_open_app_clears_stale_subgoal_and_blocks_false_need_app_launch(self) -> None:
        from harmony_mobile_jev.core.intent import (
            extract_explicit_launch_app_names,
            extract_input_text_from_goal,
            extract_target_app_names,
        )

        self.assertIsNone(extract_input_text_from_goal("打开知乎在搜索框粘贴或输入该内容进行检索"))
        self.assertEqual(extract_target_app_names("在知乎打开搜索框输入短信信息"), ["知乎"])
        self.assertEqual(
            extract_explicit_launch_app_names("在设置下滑查找权限，然后打开相机", first_clause_only=True),
            [],
        )
        self.assertEqual(
            extract_explicit_launch_app_names("打开搜索框输入信息", first_clause_only=True),
            [],
        )

        class LegacySwitchCleanDriver(MockHarmonyDriver):
            def __init__(self) -> None:
                super().__init__(scenario="compliant")
                self.fg = "com.ohos.mms"
                self.in_zhihu_search = False

            def list_installed_apps(self):
                return ["com.ohos.sceneboard", "com.ohos.mms", "com.zhihu.hmos"]

            def get_foreground_app(self):
                return (self.fg, "MainAbility")

            def start_app(self, bundle: str, ability_name: str = "EntryAbility") -> None:
                self.fg = bundle

            def tap(self, x: int, y: int) -> None:
                if self.fg == "com.zhihu.hmos":
                    self.in_zhihu_search = True

            def dump_layout(self):
                if self.fg == "com.zhihu.hmos":
                    return {
                        "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                        "children": [
                            {"attributes": {"type": "Button", "text": "搜索入口" if not self.in_zhihu_search else "结果列表", "clickable": True, "bounds": "[60,200][900,320]"}, "children": []},
                        ],
                    }
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {"attributes": {"type": "Button", "text": "短信正文", "clickable": True, "bounds": "[60,300][900,420]"}, "children": []},
                    ],
                }

        jev_calls: list[str] = []

        class CleanJev(MockJevClient):
            def system_one(self, state, questions, **kwargs):
                jev_calls.append(state.get("goal", ""))
                if len(jev_calls) == 1:
                    return JevResponse(
                        model="m",
                        choices={
                            "action": JevChoiceResult("TAP", {"TAP": 0.85}, 0.85),
                            "target": JevChoiceResult("0", {"0": 0.85}, 0.85),
                        },
                        input_tokens=80,
                    )
                return JevResponse(
                    model="m",
                    choices={"action": JevChoiceResult("DONE", {"DONE": 0.90}, 0.90)},
                    input_tokens=80,
                )

        class FailPlanLegacyLLM(MockLLMClient):
            def plan(self, *, goal, installed_apps=None):
                raise RuntimeError("plan failed")

            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                if self.call_count == 1:
                    # Step 1 manager launches Zhihu with empty subgoal="" -> old subgoal MUST NOT linger!
                    return LLMDecision(action="OPEN_APP", bundle_name="com.zhihu.hmos", subgoal="", handoff="jev", reasoning="switch to zhihu")
                return LLMDecision(action="DONE", reasoning="done")

        drv = LegacySwitchCleanDriver()
        llm = FailPlanLegacyLLM()
        agent = HarmonyMobileJevAgent(
            driver=drv,
            jev_client=CleanJev(),
            llm_client=llm,
            brain="hybrid",
            auto_launch_app=False,
            max_steps=5,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开信息查看短信然后打开知乎搜索信息")
        self.assertTrue(res.success)
        # Step 1 LLM launched Zhihu -> Step 2 Jev ran TAP inside Zhihu (NOT blocked by need_app_launch(com.ohos.mms)) -> Step 3 LLM/Jev finished!
        self.assertIn("jev", [s.action.source for s in res.steps])
        self.assertGreaterEqual(len(jev_calls), 1)


if __name__ == "__main__":
    unittest.main()
