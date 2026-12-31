"""Integration tests for both the CLI Terminal Setup Wizard (`hmjev setup`) and Web Setup UI (`hmjev ui`)."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harmony_mobile_jev.cli import TerminalSetupWizard, build_parser
from harmony_mobile_jev.core.config import apply_runtime_config, load_user_config


class TestSetupInterfaces(unittest.TestCase):
    def test_terminal_setup_wizard_hybrid_mode_persists_all_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "config.json"
            # Answers sequence for Hybrid mode:
            # 1) mode=1 (hybrid)
            # 2) hybrid_conf=0.40
            # 3) jev preset=1 (Bocha Jev)
            # 4) jev url (accept default)
            # 5) jev model (accept default)
            # 6) typesafe key
            # 7) llm preset=4 (OpenAI)
            # 8) llm provider (accept default)
            # 9) llm url (accept default)
            # 10) llm model (accept default)
            # 11) llm key
            # 12) driver=hdc
            # 13) serial (blank)
            # 14) max_steps=18
            # 15) vision=n
            # 16) test connectivity=n
            answers = iter([
                "1",
                "0.40",
                "1",
                "",
                "",
                "sk-jev-secret-9999",
                "4",
                "",
                "",
                "",
                "sk-llm-secret-8888",
                "hdc",
                "",
                "18",
                "n",
                "n",
            ])
            buf = io.StringIO()
            with (
                patch("harmony_mobile_jev.cli.setup_tui.list_online_devices", return_value={"ok": True, "devices": ["SN01"]}),
                patch("harmony_mobile_jev.cli.setup_service.load_claude_settings_env", return_value={}),
            ):
                wizard = TerminalSetupWizard(
                    config_path=cfg_path,
                    input_fn=lambda _prompt: next(answers),
                    stream=buf,
                )
                rc = wizard.run()

            self.assertEqual(rc, 0)
            saved = load_user_config(cfg_path)
            self.assertEqual(saved["brain"], "hybrid")
            self.assertAlmostEqual(saved["hybrid_conf"], 0.4)
            self.assertEqual(saved["jev_base_url"], "https://jev.bocha.cn/v1/systemone")
            self.assertEqual(saved["jev_model"], "bocha-jev-v1")
            self.assertEqual(saved["typesafe_api_key"], "sk-jev-secret-9999")
            self.assertEqual(saved["llm_provider"], "openai")
            self.assertEqual(saved["llm_model"], "gpt-4o-mini")
            self.assertEqual(saved["llm_api_key"], "sk-llm-secret-8888")
            self.assertEqual(saved["max_steps"], 18)
            self.assertFalse(saved["vision"])
            # Output never echoes raw API keys
            out = buf.getvalue()
            self.assertNotIn("sk-jev-secret-9999", out)
            self.assertNotIn("sk-llm-secret-8888", out)
            self.assertIn("hmjev run", out)

    def test_terminal_setup_wizard_pure_llm_skips_jev_api(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "config.json"
            # 1) mode=3 (pure llm)
            # 2) pre-configure jev? -> n
            # 3) llm preset=5 (DeepSeek)
            # 4) provider (default openai)
            # 5) base_url (default)
            # 6) model (default)
            # 7) llm key
            # 8) driver, serial, steps, vision, test?
            answers = iter([
                "3",
                "n",
                "5",
                "",
                "",
                "",
                "sk-deepseek-7777",
                "hdc",
                "",
                "12",
                "n",
                "n",
            ])
            buf = io.StringIO()
            with (
                patch("harmony_mobile_jev.cli.setup_tui.list_online_devices", return_value={"ok": True, "devices": []}),
                patch("harmony_mobile_jev.cli.setup_service.load_claude_settings_env", return_value={}),
            ):
                rc = TerminalSetupWizard(
                    config_path=cfg_path,
                    input_fn=lambda _prompt: next(answers),
                    stream=buf,
                ).run()
            self.assertEqual(rc, 0)
            saved = load_user_config(cfg_path)
            self.assertEqual(saved["brain"], "llm")
            self.assertNotIn("typesafe_api_key", saved)
            self.assertEqual(saved["llm_base_url"], "https://api.deepseek.com/v1")
            self.assertEqual(saved["llm_model"], "deepseek-chat")
            self.assertEqual(saved["llm_api_key"], "sk-deepseek-7777")

    def test_web_setup_dashboard_endpoints_save_and_preserve_secrets(self) -> None:
        from harmony_mobile_jev.cli.setup_web import dispatch_setup_request

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "config.json"
            with (
                patch("harmony_mobile_jev.cli.setup_service.load_claude_settings_env", return_value={}),
                patch("harmony_mobile_jev.cli.setup_web.list_online_devices", return_value={"ok": True, "devices": ["DEV123"]}),
            ):
                # 1. GET / serves HTML UI
                status, ctype, raw_html = dispatch_setup_request("GET", "/", config_path=cfg_path)
                html = raw_html.decode("utf-8")
                self.assertEqual(status, 200)
                self.assertIn("text/html", ctype)
                self.assertIn("HarmonyMobileJev 配置中心", html)
                self.assertIn("Hybrid 混合模式", html)
                self.assertIn("纯 Jev 模式", html)
                self.assertIn("纯 LLM 模式", html)

                # 2. GET /api/devices returns detected devices
                st_dev, _, raw_dev = dispatch_setup_request("GET", "/api/devices", config_path=cfg_path)
                self.assertEqual(st_dev, 200)
                self.assertEqual(json.loads(raw_dev.decode("utf-8"))["devices"], ["DEV123"])

                # 3. POST /api/save persists Hybrid settings & keys without leaking raw keys
                payload1 = {
                    "brain": "hybrid",
                    "hybrid_conf": 0.42,
                    "jev_base_url": "https://jev.bocha.cn/v1/systemone",
                    "jev_model": "bocha-jev-v1",
                    "typesafe_api_key": "sk-jev-live-12345678",
                    "llm_provider": "anthropic",
                    "llm_base_url": "https://api.minimaxi.com/anthropic",
                    "llm_model": "MiniMax-M4",
                    "llm_api_key": "sk-llm-live-87654321",
                    "driver": "hdc",
                    "max_steps": 20,
                    "vision": False,
                }
                st1, _, raw1 = dispatch_setup_request("POST", "/api/save", payload1, config_path=cfg_path)
                self.assertEqual(st1, 200)
                data = json.loads(raw1.decode("utf-8"))
                self.assertTrue(data["ok"])
                raw_str = raw1.decode("utf-8")
                self.assertNotIn("sk-jev-live-12345678", raw_str)
                self.assertNotIn("sk-llm-live-87654321", raw_str)
                self.assertTrue(data["snapshot"]["settings"]["has_jev_key"])
                self.assertTrue(data["snapshot"]["settings"]["has_llm_key"])

                # 4. Second POST /api/save switching to pure `jev` with blank keys preserves saved secrets!
                st2, _, raw2 = dispatch_setup_request(
                    "POST",
                    "/api/save",
                    {"brain": "jev", "typesafe_api_key": "", "llm_api_key": ""},
                    config_path=cfg_path,
                )
                self.assertEqual(st2, 200)
                data2 = json.loads(raw2.decode("utf-8"))
                self.assertTrue(data2["ok"])
                self.assertEqual(data2["snapshot"]["settings"]["brain"], "jev")

                saved = load_user_config(cfg_path)
                self.assertEqual(saved["brain"], "jev")
                self.assertEqual(saved["typesafe_api_key"], "sk-jev-live-12345678")
                self.assertEqual(saved["llm_api_key"], "sk-llm-live-87654321")
                self.assertAlmostEqual(saved["hybrid_conf"], 0.42)

                # 5. Verify apply_runtime_config propagates HMJEV_HYBRID_CONF into CLI default
                old_env = os.environ.copy()
                try:
                    os.environ.pop("HMJEV_HYBRID_CONF", None)
                    apply_runtime_config(dotenv_files=(), config_path=cfg_path)
                    self.assertEqual(os.environ.get("HMJEV_HYBRID_CONF"), "0.42")
                    parser = build_parser()
                    args = parser.parse_args(["run", "打开设置"])
                    self.assertAlmostEqual(args.hybrid_conf, 0.42)
                finally:
                    os.environ.clear()
                    os.environ.update(old_env)

    def test_web_setup_custom_audit_scenario_prompts_roundtrip(self) -> None:
        from harmony_mobile_jev.cli.setup_web import dispatch_setup_request
        from harmony_mobile_jev.runtime.audit_scenarios import (
            get_default_scenario_focus_map,
            resolve_scenario_focus,
        )

        defaults = get_default_scenario_focus_map()
        custom_enforce = "遇到权限单选弹窗若不允许已选中则直接点击确定；其余广告弹窗点击关闭"

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "config.json"
            with patch("harmony_mobile_jev.cli.setup_service.load_claude_settings_env", return_value={}):
                # 1. GET / exposes Section 5 prompt editor controls
                st_html, _, raw_html = dispatch_setup_request("GET", "/", config_path=cfg_path)
                self.assertEqual(st_html, 200)
                html = raw_html.decode("utf-8")
                self.assertIn("安全审计提示词配置", html)
                self.assertIn("scenario-tabs", html)
                self.assertIn("scenario_prompt_input", html)

                # 2. GET /api/state returns all 6 scenario templates
                st_state, _, raw_state = dispatch_setup_request("GET", "/api/state", config_path=cfg_path)
                self.assertEqual(st_state, 200)
                state = json.loads(raw_state.decode("utf-8"))
                self.assertEqual(len(state["presets"]["audit_scenarios"]), 6)
                self.assertEqual(state["settings"]["audit_scenario_prompts"], {})

                # 3. POST /api/save stores only customized non-empty prompts differing from default
                st_save, _, raw_save = dispatch_setup_request(
                    "POST",
                    "/api/save",
                    {
                        "brain": "hybrid",
                        "audit_focus": "隐私弹窗",
                        "audit_scenario_prompts": {
                            "enforce-grant": custom_enforce,
                            "clipboard-leak": defaults["clipboard-leak"],  # matches default -> ignored
                            "contact-leak": "   ",  # empty -> ignored
                            "unknown_scenario": "should be dropped",
                        },
                    },
                    config_path=cfg_path,
                )
                self.assertEqual(st_save, 200)
                save_data = json.loads(raw_save.decode("utf-8"))
                self.assertTrue(save_data["ok"])
                self.assertEqual(
                    save_data["snapshot"]["settings"]["audit_scenario_prompts"],
                    {"enforce-grant": custom_enforce},
                )
                self.assertEqual(save_data["snapshot"]["settings"]["audit_focus"], "隐私弹窗")

                # 4. Subsequent save omitting audit_scenario_prompts preserves existing overrides
                st_save2, _, _ = dispatch_setup_request(
                    "POST",
                    "/api/save",
                    {"brain": "jev"},
                    config_path=cfg_path,
                )
                self.assertEqual(st_save2, 200)
                saved = load_user_config(cfg_path)
                self.assertEqual(saved["audit_scenario_prompts"], {"enforce-grant": custom_enforce})

                # 5. apply_runtime_config propagates overrides to HMJEV_AUDIT_SCENARIO_PROMPTS
                old_env = os.environ.copy()
                try:
                    os.environ.pop("HMJEV_AUDIT_SCENARIO_PROMPTS", None)
                    os.environ.pop("HMJEV_AUDIT_FOCUS", None)
                    apply_runtime_config(dotenv_files=(), config_path=cfg_path)
                    self.assertEqual(os.environ.get("HMJEV_AUDIT_FOCUS"), "隐私弹窗")
                    self.assertEqual(
                        json.loads(os.environ["HMJEV_AUDIT_SCENARIO_PROMPTS"]),
                        {"enforce-grant": custom_enforce},
                    )
                    self.assertEqual(resolve_scenario_focus("enforce-grant", None), custom_enforce)
                    self.assertEqual(
                        resolve_scenario_focus("clipboard-leak", None),
                        defaults["clipboard-leak"],
                    )
                finally:
                    os.environ.clear()
                    os.environ.update(old_env)


if __name__ == "__main__":
    unittest.main()
