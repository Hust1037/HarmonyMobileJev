"""Tests for Mobilerun-style CLI ergonomics, streaming console, and config persistence."""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent
from harmony_mobile_jev.cli import _resolve_brain, build_parser, main
from harmony_mobile_jev.core.config import apply_runtime_config, load_user_config, mask_secret
from harmony_mobile_jev.execution.drivers import MockHarmonyDriver
from harmony_mobile_jev.cognition.jev_client import MockJevClient


class TestMobilerunCli(unittest.TestCase):
    def setUp(self) -> None:
        # Keep developer `.env.local` and `~/.hmjev/config.json` from leaking into the test process.
        self._old_env = os.environ.copy()
        self._tmp_cfg_dir = tempfile.TemporaryDirectory()
        os.environ["HMJEV_CONFIG_PATH"] = str(Path(self._tmp_cfg_dir.name) / "config.json")
        self._dotenv_patch = patch("harmony_mobile_jev.core.config.load_dotenv_into_env", return_value=[])
        self._dotenv_patch.start()

    def tearDown(self) -> None:
        self._dotenv_patch.stop()
        self._tmp_cfg_dir.cleanup()
        os.environ.clear()
        os.environ.update(self._old_env)

    def test_positional_goal_streams_mobilerun_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main([
                    "run",
                    "打开设置并进入 WLAN 页面",
                    "--mock",
                    "--trace-dir",
                    tmpdir,
                ])
            out = buf.getvalue()
            self.assertEqual(rc, 0)
            self.assertIn("Starting:", out)
            self.assertIn("Step 1/15", out)
            self.assertIn("Clicked on Text: '设置'", out)
            self.assertIn("Goal achieved:", out)

    def test_legacy_goal_flag_and_reasoning_debug_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main([
                    "run",
                    "--goal",
                    "打开设置并进入 WLAN 页面",
                    "--mock",
                    "--reasoning",
                    "--steps",
                    "8",
                    "--debug",
                    "--trace-dir",
                    tmpdir,
                ])
            out = buf.getvalue()
            self.assertEqual(rc, 0)
            self.assertIn("brain=hybrid", out)
            self.assertIn("Step 1/8", out)
            self.assertIn("<result>", out)
            self.assertIn("<name>tap</name>", out)

    def test_quiet_mode_suppresses_step_stream(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main([
                    "run",
                    "打开设置并进入 WLAN 页面",
                    "--mock",
                    "--quiet",
                    "--trace-dir",
                    tmpdir,
                ])
            out = buf.getvalue()
            self.assertEqual(rc, 0)
            self.assertNotIn("Step 1/", out)
            self.assertIn("Goal achieved:", out)

    def test_audit_accepts_positional_bundle_and_device_alias(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main([
                    "audit",
                    "com.demo.harmonyshop",
                    "-d",
                    "MOCK_SN",
                    "--mock",
                    "--mock-scenario",
                    "weakened_reject_crash",
                    "--steps",
                    "6",
                    "--trace-dir",
                    tmpdir,
                ])
            out = buf.getvalue()
            self.assertEqual(rc, 0)
            self.assertIn("PRIVACY_WEAKENED_REJECT_UI", out)
            self.assertIn("Audit completed:", out)
            # Ensure step 1 is emitted only once per step
            self.assertEqual(out.count("Step 1/6"), 1)

    def test_ping_mock(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["ping", "--mock"])
        out = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("Pong!", out)
        self.assertIn("ArkUI tree:", out)

    def test_provider_and_brain_resolution(self) -> None:
        parser = build_parser()
        args_llm = parser.parse_args(["run", "打开设置", "-p", "anthropic"])
        self.assertEqual(_resolve_brain(args_llm), "llm")

        args_hyb = parser.parse_args(["run", "打开设置", "-p", "openai", "--reasoning"])
        self.assertEqual(_resolve_brain(args_hyb), "hybrid")

        args_explicit = parser.parse_args(["run", "打开设置", "-p", "anthropic", "--brain", "grid_vlm"])
        self.assertEqual(_resolve_brain(args_explicit), "grid_vlm")

        with (
            patch.dict(
                os.environ,
                {"TYPESAFE_API_KEY": "sk-test-jev", "LLM_API_KEY": "sk-test-llm"},
                clear=False,
            ),
            patch("harmony_mobile_jev.cli.main._has_llm_credentials", return_value=True),
        ):
            args_auto = parser.parse_args(["run", "打开拼多多并搜索山地自行车"])
            self.assertEqual(_resolve_brain(args_auto), "hybrid")
            self.assertAlmostEqual(args_auto.hybrid_conf, 0.35)

            args_no_reason = parser.parse_args(["run", "打开设置", "--no-reasoning"])
            self.assertEqual(_resolve_brain(args_no_reason), "jev")

        from harmony_mobile_jev.cli import _resolve_vision_flags

        args_default_v = parser.parse_args(["run", "打开拼多多"])
        self.assertEqual(
            _resolve_vision_flags(args_default_v, brain="hybrid", is_mock=False),
            (False, False, False),
        )
        args_with_v = parser.parse_args(["run", "打开拼多多", "--vision"])
        self.assertEqual(
            _resolve_vision_flags(args_with_v, brain="hybrid", is_mock=False),
            (True, True, True),
        )

    def test_configure_and_status_with_isolated_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_file = Path(tmpdir) / "config.json"
            old_env = os.environ.copy()
            try:
                os.environ["HMJEV_CONFIG_PATH"] = str(cfg_file)
                os.environ.pop("HMJEV_BRAIN", None)
                os.environ.pop("TYPESAFE_API_KEY", None)

                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = main([
                        "configure",
                        "--brain",
                        "hybrid",
                        "--driver",
                        "hmdriver2",
                        "--steps",
                        "20",
                        "--vision",
                        "--typesafe-key",
                        "ts_secret_1234567890",
                    ])
                self.assertEqual(rc, 0)
                saved = load_user_config(cfg_file)
                self.assertEqual(saved["brain"], "hybrid")
                self.assertEqual(saved["max_steps"], 20)
                self.assertTrue(saved["vision"])

                apply_runtime_config(dotenv_files=(), config_path=cfg_file)
                self.assertEqual(os.environ.get("HMJEV_BRAIN"), "hybrid")
                self.assertEqual(os.environ.get("HMJEV_MAX_STEPS"), "20")

                show_buf = io.StringIO()
                with contextlib.redirect_stdout(show_buf):
                    rc_show = main(["configure", "--show"])
                self.assertEqual(rc_show, 0)
                self.assertNotIn("1234567890", show_buf.getvalue())
                self.assertIn(mask_secret("ts_secret_1234567890"), show_buf.getvalue())

                status_buf = io.StringIO()
                with (
                    patch("harmony_mobile_jev.cli.main.HdcUitestDriver.list_devices", return_value=["MOCK_SN_01"]),
                    contextlib.redirect_stdout(status_buf),
                ):
                    rc_status = main(["status"])
                self.assertEqual(rc_status, 0)
                self.assertIn("HarmonyMobileJev Status", status_buf.getvalue())
                self.assertIn("MOCK_SN_01", status_buf.getvalue())
            finally:
                os.environ.clear()
                os.environ.update(old_env)

    def test_agent_on_event_callback_order(self) -> None:
        events: list[str] = []
        agent = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(scenario="compliant"),
            jev_client=MockJevClient(),
            max_steps=5,
            step_delay_sec=0.0,
            on_event=lambda ev: events.append(str(ev["type"])),
        )
        res = agent.run_goal("打开设置并进入 WLAN 页面")
        self.assertTrue(res.success)
        self.assertEqual(events[:3], ["step_start", "decision", "tool_result"])
        self.assertEqual(events[-1], "tool_result")

    def test_cli_works_without_pillow_installed(self) -> None:
        import importlib
        import sys

        with patch.dict(sys.modules, {"PIL": None, "PIL.Image": None, "PIL.ImageDraw": None, "PIL.ImageFont": None}):
            import harmony_mobile_jev.perception.grid_overlay as grid_mod
            import harmony_mobile_jev.perception.ocr_extractor as ocr_mod

            importlib.reload(grid_mod)
            importlib.reload(ocr_mod)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main(["ping", "--mock"])
            self.assertEqual(rc, 0)
            self.assertIn("Pong!", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
