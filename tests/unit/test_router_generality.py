"""Router, WorkingMemory, SystemTwoLease, Watchdog, TLS retry, and input/app extraction tests."""

from __future__ import annotations

import json as _json
import ssl
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from harmony_mobile_jev.cognition.jev_client import MockJevClient
from harmony_mobile_jev.cognition.llm_client import GenerativeLLMClient, LLMDecision, MockLLMClient
from harmony_mobile_jev.cognition.router import EscalationRouter, ProgressWatchdog, SystemTwoLease, WorkingMemory
from harmony_mobile_jev.core.intent import extract_input_text_from_goal
from harmony_mobile_jev.core.models import (
    ActionType,
    AgentAction,
    Bounds,
    JevChoiceResult,
    JevResponse,
    NormalizedScreen,
    StepTrace,
    UIElement,
)
from harmony_mobile_jev.execution.drivers import MockHarmonyDriver
from harmony_mobile_jev.reporting.console import describe_action, format_tool_output
from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent


class TestRouterAndGenerality(unittest.TestCase):
    def test_ondemand_vision_captures_screenshot_on_webview_blind_spot(self) -> None:
        captured_calls: list[tuple[Path | None, bool]] = []

        class WebViewScreenshotDriver(MockHarmonyDriver):
            def get_foreground_app(self):
                return ("com.demo.web", "EntryAbility")

            def dump_layout(self):
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {
                            "attributes": {"type": "Web", "bounds": "[0,120][1260,2700]"},
                            "children": [],
                        }
                    ],
                }

            def screenshot(self, save_path: Path) -> Path | None:
                save_path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (320, 640), (240, 240, 240)).save(save_path)
                return save_path

        class VisionSpyLLM(MockLLMClient):
            def decide(self, **kwargs) -> LLMDecision:
                self.call_count += 1
                captured_calls.append((kwargs.get("screenshot_path"), bool(kwargs.get("force_vision"))))
                return LLMDecision(action="DONE", reasoning="Handled visual page")

        with tempfile.TemporaryDirectory() as tmpdir:
            agent = HarmonyMobileJevAgent(
                driver=WebViewScreenshotDriver(),
                jev_client=MockJevClient(),
                llm_client=VisionSpyLLM(),
                brain="hybrid",
                capture_screenshots=False,
                max_steps=1,
                step_delay_sec=0.0,
                trace_dir=Path(tmpdir),
            )
            res = agent.run_goal("检查页面")
            self.assertTrue(res.success)
            self.assertEqual(len(captured_calls), 1)
            shot_p, forced = captured_calls[0]
            self.assertTrue(forced)
            self.assertIsNotNone(shot_p)
            assert shot_p is not None
            self.assertTrue(shot_p.is_file())

    def test_cross_app_and_english_goal_app_extraction(self) -> None:
        names_zh = HarmonyMobileJevAgent._extract_target_app_names("从拼多多分享商品到微信")
        self.assertIn("拼多多", names_zh)
        self.assertIn("微信", names_zh)

        names_en = HarmonyMobileJevAgent._extract_target_app_names("Open Settings and enable WLAN")
        self.assertEqual(names_en[0].lower(), "settings")

    def test_extract_input_text_ignores_quoted_ui_labels(self) -> None:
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
        self.assertIsNone(
            extract_input_text_from_goal("清空淘宝搜索输入框中的历史词「黑鼻头鸭肉猫粮」")
        )
        self.assertEqual(
            extract_input_text_from_goal("清空搜索框并输入「蓝牙耳机」"),
            "蓝牙耳机",
        )

    def test_write_run_artifacts_populates_summary_paths(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from harmony_mobile_jev.core.models import RunResult
        from harmony_mobile_jev.reporting.reporter import write_run_artifacts

        res = RunResult(mode="goal", brain="hybrid", goal="g", success=True, stop_reason="goal_completed")
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            write_run_artifacts(res, td)
            summary = json.loads((td / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["trace_jsonl_path"], str(td / "trace.jsonl"))
            self.assertEqual(summary["report_html_path"], str(td / "report.html"))

    def test_type_text_low_conf_escalates_only_on_missing_text(self) -> None:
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

    def test_multi_field_form_does_not_overwrite_llm_tap_with_single_regex_text(self) -> None:
        class LoginFormDriver(MockHarmonyDriver):
            def get_foreground_app(self):
                return ("com.demo.auth", "EntryAbility")

            def dump_layout(self):
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {"attributes": {"type": "TextInput", "id": "username", "text": "", "bounds": "[100,300][1000,400]"}, "children": []},
                        {"attributes": {"type": "TextInput", "id": "password", "text": "", "bounds": "[100,450][1000,550]"}, "children": []},
                    ],
                }

        class FormLLM(MockLLMClient):
            def decide(self, **kwargs) -> LLMDecision:
                return LLMDecision(action="TAP", target_index=1, reasoning="Focus password field first")

        agent = HarmonyMobileJevAgent(
            driver=LoginFormDriver(),
            jev_client=MockJevClient(),
            llm_client=FormLLM(),
            brain="hybrid",
            max_steps=1,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("输入账号 alice 并填写密码")
        self.assertEqual(res.steps[0].action.action, ActionType.TAP)
        self.assertEqual(res.steps[0].action.target_index, 1)

    def test_expanded_actions_execute_and_format_cleanly(self) -> None:
        driver = MockHarmonyDriver(scenario="compliant")
        agent = HarmonyMobileJevAgent(driver=driver, jev_client=MockJevClient(), step_delay_sec=0.0)
        screen, _ = agent._observe()

        for act in (
            AgentAction(action=ActionType.SWIPE_LEFT),
            AgentAction(action=ActionType.SWIPE_RIGHT),
            AgentAction(action=ActionType.LONG_PRESS, target_index=1),
            AgentAction(action=ActionType.TYPE_TEXT, target_index=1, text="hello", submit=True),
            AgentAction(action=ActionType.PRESS_ENTER),
        ):
            ok, _, err = agent._execute_action(act, screen)
            self.assertTrue(ok, f"{act} failed: {err}")
            desc = describe_action(act, screen.find_by_index(act.target_index) if act.target_index is not None else None)
            out = format_tool_output(act, screen, ok, err)
            self.assertTrue(desc)
            self.assertTrue(out)

        self.assertTrue(any(h.startswith("LONG_PRESS:") for h in driver.history))
        self.assertIn("TYPE:hello", driver.history)
        self.assertEqual(driver.history.count("ENTER"), 2)

    def test_router_working_memory_and_lease_bounds(self) -> None:
        mem = WorkingMemory(max_items=3)
        mem.update(["a", "b", "c", "d", "b"])
        self.assertEqual(mem.snapshot(), ["c", "d", "b"])

        lease = SystemTwoLease(max_lease_steps=2, max_consecutive_llm=3)
        lease.on_llm_decision("llm", reason="collect prices")
        self.assertTrue(lease.is_active())
        lease.consume()
        lease.consume()
        self.assertFalse(lease.is_active())
        lease.on_llm_decision("llm", reason="one more")
        self.assertEqual(lease.remaining_steps, 1)
        lease.consume()
        self.assertFalse(lease.is_active())

        default_lease = SystemTwoLease()
        default_lease.consecutive_llm_steps = 1
        default_lease.on_llm_decision("llm", reason="short follow-up")
        self.assertTrue(default_lease.is_active())
        default_lease.consume()
        self.assertFalse(default_lease.is_active())
        default_lease.on_llm_decision("llm", reason="cannot hog endlessly")
        self.assertFalse(default_lease.is_active())

        router = EscalationRouter()
        scr = NormalizedScreen(elements=[], fingerprint="fp_video_2", foreground_bundle="com.ss.hm.ugc.aweme")
        esc = router.evaluate(
            mode="goal",
            screen=scr,
            chosen_act=ActionType.SCROLL_DOWN,
            conf=0.54,
            hybrid_conf_threshold=0.35,
            unchanged_streak=0,
            scroll_streak=1,
        )
        self.assertFalse(esc.should_escalate)

        history_3x = [("SCROLL_DOWN", "jev"), ("WAIT", "jev")] * 3
        esc_cycle = router.evaluate(
            mode="goal",
            screen=scr,
            chosen_act=ActionType.SCROLL_DOWN,
            conf=0.48,
            hybrid_conf_threshold=0.35,
            unchanged_streak=0,
            scroll_streak=0,
            action_history=history_3x,
        )
        self.assertTrue(esc_cycle.should_escalate)
        self.assertTrue(any("repeat_cycle_check" in r for r in esc_cycle.reasons))

        esc_done = router.evaluate(
            mode="goal",
            screen=scr,
            chosen_act=ActionType.DONE,
            conf=0.60,
            hybrid_conf_threshold=0.35,
            action_history=history_3x,
        )
        self.assertFalse(esc_done.should_escalate)

        history_checked = [("SCROLL_DOWN", "jev"), ("WAIT", "llm")] + [("SCROLL_DOWN", "jev"), ("WAIT", "jev")] * 2
        esc_checked = router.evaluate(
            mode="goal",
            screen=scr,
            chosen_act=ActionType.SCROLL_DOWN,
            conf=0.52,
            hybrid_conf_threshold=0.35,
            action_history=history_checked,
        )
        self.assertFalse(esc_checked.should_escalate)

        history_same_target = [("TAP", "jev", "瑞幸瑞幸咖啡")] * 3
        esc_same_target = router.evaluate(
            mode="goal",
            screen=scr,
            chosen_act=ActionType.TAP,
            conf=0.70,
            hybrid_conf_threshold=0.35,
            action_history=history_same_target,
        )
        self.assertTrue(esc_same_target.should_escalate)
        self.assertTrue(any("repeat_cycle_check(3x[TAP:瑞幸瑞幸咖啡])" in r for r in esc_same_target.reasons))

        history_diff_targets = [("TAP", "jev", "btn1"), ("TAP", "jev", "btn2"), ("TAP", "jev", "btn3")]
        esc_diff_targets = router.evaluate(
            mode="goal",
            screen=scr,
            chosen_act=ActionType.TAP,
            conf=0.70,
            hybrid_conf_threshold=0.35,
            action_history=history_diff_targets,
        )
        self.assertFalse(esc_diff_targets.should_escalate)

    def test_threshold_free_pre_gate_and_post_gate_invariants(self) -> None:
        router = EscalationRouter()
        scr = NormalizedScreen(elements=[], fingerprint="fp_dense", foreground_bundle="com.demo.feed")

        pre_dense = router.evaluate_pre_gate(
            screen=scr,
            interactive_count=32,
            has_anchor_hit=False,
            has_strong_text_match=False,
        )
        self.assertTrue(pre_dense.should_escalate)
        self.assertIn("high_entropy_no_anchor(interactive=32)", pre_dense.reasons)

        pre_matched = router.evaluate_pre_gate(
            screen=scr,
            interactive_count=32,
            has_anchor_hit=False,
            has_strong_text_match=True,
        )
        self.assertFalse(pre_matched.should_escalate)

        pre_sub = router.evaluate_pre_gate(
            screen=scr,
            unchanged_streak=1,
            has_nav_subgoal=True,
            prev_was_jev_tap=True,
        )
        self.assertIn("nav_subgoal_unchanged", pre_sub.reasons)

        self.assertIn(
            "unverified_done",
            router.evaluate(mode="goal", screen=scr, chosen_act=ActionType.DONE, conf=0.99, unverified_done=True).reasons,
        )
        self.assertIn(
            "invalid_open_app",
            router.evaluate(mode="goal", screen=scr, chosen_act=ActionType.OPEN_APP, conf=0.99, open_app_invalid=True).reasons,
        )
        self.assertIn(
            "unsafe_escape",
            router.evaluate(mode="goal", screen=scr, chosen_act=ActionType.BACK, conf=0.99, allow_escape=False).reasons,
        )

    def test_ssl_eof_retry_tls12(self) -> None:
        client = GenerativeLLMClient(
            provider="anthropic",
            api_key="sk-test",
            model="MiniMax-M4",
            base_url="https://api.minimaxi.com/anthropic",
        )
        seen_tls12_flags: list[bool] = []

        class _FakeResp:
            headers: dict[str, str] = {}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self) -> bytes:
                return _json.dumps({"ok": True}).encode("utf-8")

        class _FakeOpener:
            def __init__(self, force_tls12: bool) -> None:
                self.force_tls12 = force_tls12

            def open(self, req, timeout=None):
                seen_tls12_flags.append(self.force_tls12)
                if len(seen_tls12_flags) == 1:
                    raise urllib.error.URLError(ssl.SSLEOFError("[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred"))
                return _FakeResp()

        def _fake_build_ssl(force_tls12: bool = False):
            ctx = ssl.create_default_context()
            ctx._test_force_tls12 = force_tls12  # type: ignore[attr-defined]
            return ctx

        def _fake_build_opener(handler):
            return _FakeOpener(bool(getattr(handler._context, "_test_force_tls12", False)))  # type: ignore[attr-defined]

        with (
            patch.object(client, "_build_ssl_context", side_effect=_fake_build_ssl),
            patch.object(urllib.request, "build_opener", side_effect=_fake_build_opener),
            patch("harmony_mobile_jev.cognition.llm_transport.time.sleep"),
        ):
            client._ssl_ctx = _fake_build_ssl(False)
            data, _ = client._post_json("https://api.minimaxi.com/anthropic/v1/messages", {"a": 1}, {})
        self.assertEqual(data, {"ok": True})
        self.assertEqual(seen_tls12_flags, [False, True])

    def test_short_window_pingpong_dedup_across_index_shift_and_synthetic_ids(self) -> None:
        s06 = StepTrace(
            step=6, timestamp="t6", screen_fingerprint="fp_a", foreground_bundle="com.demo.app",
            element_count=63, action=AgentAction(action=ActionType.TAP, target_index=10, source="jev"),
            executed=True, observe_ms=0.0, decide_ms=0.0, execute_ms=0.0,
        )
        s07 = StepTrace(
            step=7, timestamp="t7", screen_fingerprint="fp_b", foreground_bundle="com.demo.app",
            element_count=62, action=AgentAction(action=ActionType.TAP, target_index=25, source="jev"),
            executed=True, observe_ms=0.0, decide_ms=0.0, execute_ms=0.0,
        )
        recent_recs = [
            (6, "jev", "com.demo.app", 63, (322, 832), "目标条目", 10),
            (7, "jev", "com.demo.app", 62, (772, 1699), "无效选项", 25),
        ]
        s08_scr = NormalizedScreen(
            elements=[
                UIElement(9, "Custom", "目标条目", "View(200)@0xdef", "", Bounds(200, 800, 444, 864), True, False, False),
                UIElement(12, "Custom", "其他有效项", "View(201)@0xdef", "", Bounds(200, 920, 444, 984), True, False, False),
                UIElement(25, "Custom", "无效选项", "View(202)@0xdef", "", Bounds(650, 1660, 894, 1738), True, False, False),
            ],
            fingerprint="fp_b",
            foreground_bundle="com.demo.app",
        )
        res = ProgressWatchdog.compute_excluded_targets(
            s08_scr,
            steps=[s06, s07],
            base_excluded={25},
            recent_jev_taps=[(1, "com.demo.app", 10, "View(100)@0xabc", False), (1, "com.demo.app", 25, "View(101)@0xabc", False)],
            last_tapped_key="无效选项",
            last_tapped_coords=(772, 1699),
            need_input_raw=False,
            in_loop_step=False,
            recent_tap_records=recent_recs,
        )
        self.assertIn(9, res.excluded_idxs)
        self.assertIn(25, res.excluded_idxs)
        self.assertNotIn(12, res.excluded_idxs)

        s08_llm = StepTrace(
            step=8, timestamp="t8", screen_fingerprint="fp_b", foreground_bundle="com.demo.app",
            element_count=62, action=AgentAction(action=ActionType.TYPE_TEXT, target_index=0, text="新词", source="jev"),
            executed=True, observe_ms=0.0, decide_ms=0.0, execute_ms=0.0,
        )
        res_after_type = ProgressWatchdog.compute_excluded_targets(
            s08_scr,
            steps=[s06, s07, s08_llm],
            base_excluded=set(),
            recent_jev_taps=[],
            last_tapped_key="",
            last_tapped_coords=None,
            need_input_raw=False,
            in_loop_step=False,
            recent_tap_records=recent_recs,
        )
        self.assertNotIn(9, res_after_type.excluded_idxs)


if __name__ == "__main__":
    unittest.main()
