"""Tests for Mobilerun-aligned LLM context management, App Cards, Shared Memory, and chat compaction."""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harmony_mobile_jev.cli import build_parser, main as cli_main
from harmony_mobile_jev.cognition.context_manager import (
    DEFAULT_CONTEXT_WINDOW_TOKENS,
    MobileContextManager,
    resolve_context_char_budget,
)
from harmony_mobile_jev.cognition.jev_client import MockJevClient
from harmony_mobile_jev.cognition.llm_client import LLMDecision, MockLLMClient, _build_system_prompt, _build_user_prompt
from harmony_mobile_jev.core.models import Bounds, NormalizedScreen, UIElement
from harmony_mobile_jev.execution.drivers.mock_driver import MockHarmonyDriver
from harmony_mobile_jev.runtime import HarmonyChatSession, HarmonyMobileJevAgent, load_session_snapshot


class TestMobilerunContextManagement(unittest.TestCase):
    def test_app_card_and_persistent_memory_inject_only_for_matching_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cards_dir = Path(tmpdir) / "cards"
            cards_dir.mkdir()
            (cards_dir / "com.custom.bank.md").write_text("首页点右上角搜索入口可查账单", encoding="utf-8")
            mem_path = Path(tmpdir) / "app_memory.json"

            mgr = MobileContextManager(cards_dir=cards_dir, app_memory_path=mem_path)
            mgr.learn_from_step("com.custom.bank", "发现账单入口在底部Tab第二项")
            # Sensitive info must NEVER be persisted into cross-run memory
            mgr.learn_from_step("com.custom.bank", "密码=123456 验证码=9988")

            hints = mgr.get_bundle_hints("com.custom.bank")
            self.assertEqual(len(hints), 2)
            self.assertIn("AppCard", hints[0])
            self.assertIn("Learned", hints[1])
            self.assertFalse(any("123456" in h for h in hints))

            # Unrelated bundle gets zero custom/learned hints
            self.assertEqual(mgr.get_bundle_hints("com.unrelated.app"), [])
            # Built-in HarmonyOS Settings card loads automatically on settings
            settings_hints = mgr.get_bundle_hints("com.huawei.hmos.settings")
            self.assertTrue(any("searchMenuButton" in h for h in settings_hints))

    def test_context_budget_enforces_hard_cap_and_gates_installed_apps(self) -> None:
        elements = [
            UIElement(
                index=i,
                node_type="Row",
                text=f"设置选项_{i} | 设置选项_{i}",
                element_id=f"row_{i}",
                description="",
                bounds=Bounds(40, 140 + i * 60, 1200, 190 + i * 60),
                clickable=True,
                scrollable=False,
                editable=False,
            )
            for i in range(45)
        ]
        scr = NormalizedScreen(
            elements=elements,
            fingerprint="fp_settings",
            foreground_bundle="com.huawei.hmos.settings",
        )
        mgr = MobileContextManager(context_window=4096, enable_persistent_memory=False)
        state = mgr.prepare_llm_state(
            mode="goal",
            goal="打开电池查看电量",
            screen=scr,
            steps=[],
            installed_apps=[f"com.app.{i}" for i in range(25)],
            launcher_bundles=frozenset({"com.ohos.sceneboard"}),
            expected_app_bundles={"com.huawei.hmos.settings"},
            plan_steps=[
                {"id": 1, "kind": "launch", "intent": "打开设置", "status": "done", "result": "ok"},
                {"id": 2, "kind": "launch", "intent": "前一步", "status": "done", "result": "ok"},
                {"id": 3, "kind": "navigate", "intent": "找电池", "status": "in_progress"},
            ],
            role="executor",
        )
        # Already inside expected app -> installed_apps must be gated out (0 tokens)
        self.assertIsNone(state.installed_apps)
        # Pipe duplicates removed and non-visual bounds omitted for native ArkUI screen
        self.assertNotIn("bounds=", state.screen_state)
        self.assertNotIn("设置选项_0 | 设置选项_0", state.screen_state)
        # Executor role only receives active/pending plan steps
        self.assertIsNotNone(state.plan_steps)
        assert state.plan_steps is not None
        self.assertEqual(len(state.plan_steps), 1)
        self.assertEqual(state.plan_steps[0]["id"], 3)

        prompt = _build_user_prompt(
            mode="goal",
            goal="打开电池查看电量",
            screen_state=state.screen_state,
            recent_actions=state.action_history,
            installed_apps=state.installed_apps,
            hybrid_hint="",
            plan_steps=state.plan_steps,
            max_context_chars=1800,
        )
        self.assertLessEqual(len(prompt), 2100)

    def test_role_scoped_system_prompt_is_smaller_for_executor(self) -> None:
        mgr_prompt = _build_system_prompt("goal", role="manager", has_plan=True)
        exe_prompt = _build_system_prompt("goal", role="executor", has_plan=False)
        self.assertIn("PLAN-AND-EXECUTE", mgr_prompt)
        self.assertNotIn("PLAN-AND-EXECUTE", exe_prompt)
        self.assertLess(len(exe_prompt), len(mgr_prompt))

    def test_chat_session_bounds_context_across_many_turns_and_supports_compact(self) -> None:
        captured_summaries: list[str] = []

        class SessionSpyLLM(MockLLMClient):
            def decide(self, **kwargs) -> LLMDecision:
                captured_summaries.append(str(kwargs.get("session_summary", "")))
                return super().decide(
                    mode=kwargs["mode"],
                    goal=kwargs["goal"],
                    screen_state=kwargs["screen_state"],
                    recent_actions=kwargs["recent_actions"],
                    installed_apps=kwargs.get("installed_apps"),
                    screenshot_path=kwargs.get("screenshot_path"),
                    hybrid_hint=kwargs.get("hybrid_hint", ""),
                )

        agent = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(scenario="compliant"),
            jev_client=MockJevClient(),
            llm_client=SessionSpyLLM(),
            brain="llm",
            max_steps=4,
            step_delay_sec=0.0,
        )
        session = HarmonyChatSession(agent=agent, max_recent_turns=2, max_summary_chars=240)
        for i in range(6):
            res = session.run_turn(f"第{i + 1}次询问：打开设置并进入 WLAN 页面")
            self.assertTrue(res.success)

        # Rolling history stays strictly bounded to max_recent_turns=2 + <=240 char rolling summary
        self.assertEqual(len(session.recent_turns), 2)
        self.assertLessEqual(len(session.rolling_summary), 240)
        self.assertEqual(session.turns_executed, 6)
        self.assertTrue(captured_summaries[-1])
        self.assertLessEqual(len(captured_summaries[-1]), 480)

        msg = session.compact()
        self.assertIn("Compacted", msg)
        self.assertLessEqual(len(session.recent_turns), 1)

    def test_default_context_window_and_cross_run_cli_persistence(self) -> None:
        self.assertEqual(DEFAULT_CONTEXT_WINDOW_TOKENS, 8192)
        self.assertEqual(resolve_context_char_budget(None), 5464)

        # Ensure standalone interactive `chat` REPL subcommand is gone
        parser = build_parser()
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parser.parse_args(["chat"])

        with tempfile.TemporaryDirectory() as tmpdir:
            session_file = Path(tmpdir) / "session.json"
            trace_dir_1 = Path(tmpdir) / "t1"
            trace_dir_2 = Path(tmpdir) / "t2"
            trace_dir_3 = Path(tmpdir) / "t3"
            with patch.dict(os.environ, {"HMJEV_SESSION_PATH": str(session_file)}, clear=False):
                out1 = io.StringIO()
                with contextlib.redirect_stdout(out1):
                    rc1 = cli_main([
                        "run",
                        "打开设置并进入 WLAN 页面",
                        "--mock",
                        "--trace-dir",
                        str(trace_dir_1),
                    ])
                self.assertEqual(rc1, 0)
                snap1 = load_session_snapshot()
                self.assertIsNotNone(snap1)
                assert snap1 is not None
                self.assertEqual(snap1["turns_executed"], 1)

                # Second separate `hmjev run` automatically inherits prior session context
                out2 = io.StringIO()
                with contextlib.redirect_stdout(out2):
                    rc2 = cli_main([
                        "run",
                        "继续打开设置并进入 WLAN 页面",
                        "--mock",
                        "--trace-dir",
                        str(trace_dir_2),
                    ])
                self.assertEqual(rc2, 0)
                self.assertIn("继承跨次会话上下文", out2.getvalue())
                snap2 = load_session_snapshot()
                assert snap2 is not None
                self.assertEqual(snap2["turns_executed"], 2)

                # Re-running the exact same standalone goal does NOT inherit stale memory
                out_retry = io.StringIO()
                with contextlib.redirect_stdout(out_retry):
                    rc_retry = cli_main([
                        "run",
                        "继续打开设置并进入 WLAN 页面",
                        "--mock",
                        "--trace-dir",
                        str(trace_dir_2),
                    ])
                self.assertEqual(rc_retry, 0)
                self.assertNotIn("继承跨次会话上下文", out_retry.getvalue())

                # `--fresh` clears old session before starting a clean turn
                out3 = io.StringIO()
                with contextlib.redirect_stdout(out3):
                    rc3 = cli_main([
                        "run",
                        "打开设置并进入 WLAN 页面",
                        "--mock",
                        "--fresh",
                        "--trace-dir",
                        str(trace_dir_3),
                    ])
                self.assertEqual(rc3, 0)
                self.assertIn("已清空历史会话", out3.getvalue())
                snap3 = load_session_snapshot()
                assert snap3 is not None
                self.assertEqual(snap3["turns_executed"], 1)

    def test_app_memory_filters_stale_completion_notes_and_fresh_disables_learned(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as tmpdir:
            cards_dir = Path(tmpdir) / "cards"
            cards_dir.mkdir()
            mem_path = Path(tmpdir) / "app_memory.json"
            mem_path.write_text(
                json.dumps(
                    {
                        "com.huawei.hmos.notepad": [
                            "提示弹窗已消失（当前为编辑器界面），备忘录复制已完成",
                            "点击左上角返回图标可退回笔记列表",
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            mgr = MobileContextManager(cards_dir=cards_dir, app_memory_path=mem_path)
            mgr.learn_from_step("com.huawei.hmos.notepad", "直接打开淘宝已完成")
            notes = mgr.app_memory.get_notes("com.huawei.hmos.notepad")
            self.assertEqual(notes, ["点击左上角返回图标可退回笔记列表"])

            # `--fresh` disables persistent `[Learned]` hints while preserving built-in AppCard
            session_file = Path(tmpdir) / "session.json"
            trace_dir = Path(tmpdir) / "t_fresh"
            captured_agent_mem: list[bool] = []
            orig_run_turn = HarmonyChatSession.run_turn

            def _spy_run_turn(self_sess, user_goal: str, *, start_bundle=None):
                captured_agent_mem.append(bool(self_sess.agent.context_manager.enable_persistent_memory))
                return orig_run_turn(self_sess, user_goal, start_bundle=start_bundle)

            with patch.dict(
                os.environ,
                {"HMJEV_SESSION_PATH": str(session_file), "HMJEV_APP_MEMORY_PATH": str(mem_path)},
                clear=False,
            ), patch.object(HarmonyChatSession, "run_turn", _spy_run_turn):
                rc = cli_main([
                    "run",
                    "打开设置并进入 WLAN 页面",
                    "--mock",
                    "--fresh",
                    "--quiet",
                    "--trace-dir",
                    str(trace_dir),
                ])
                self.assertEqual(rc, 0)
            self.assertEqual(captured_agent_mem, [False])


if __name__ == "__main__":
    unittest.main()
