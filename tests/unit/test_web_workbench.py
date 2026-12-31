"""Unit tests for the `hmjev web` Live Inspector & Interactive SoM Workbench."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from harmony_mobile_jev.cli.main import build_parser
from harmony_mobile_jev.cognition.jev_mock import MockJevClient
from harmony_mobile_jev.cognition.llm_client import LLMDecision
from harmony_mobile_jev.core.models import Bounds, NormalizedScreen, UIElement
from harmony_mobile_jev.execution.drivers.mock_driver import MockHarmonyDriver
from harmony_mobile_jev.perception.som_overlay import select_som_elements
from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent
from harmony_mobile_jev.web import WorkbenchSessionManager, dispatch_workbench_request
from harmony_mobile_jev.web.som_data import serialize_som_boxes


class _InspectorMockLLM:
    def __init__(self) -> None:
        self._last_prompt_debug: dict[str, Any] = {}

    def decide(self, **kwargs: Any) -> LLMDecision:
        self._last_prompt_debug = {
            "role": kwargs.get("role", "executor"),
            "mode": kwargs.get("mode", "audit"),
            "system_prompt": "SYS_PROMPT_TEST",
            "user_prompt": f"USER_GOAL={kwargs.get('goal')}\n{kwargs.get('screen_state')}",
            "used_vision": bool(kwargs.get("force_vision")),
            "screenshot_path": str(kwargs.get("screenshot_path")) if kwargs.get("screenshot_path") else None,
        }
        return LLMDecision(
            action="SCROLL_DOWN",
            reasoning="测试 LLM 思考过程：下滑查看新控件",
            input_tokens=120,
            output_tokens=25,
            latency_ms=42.0,
            model="mock-llm-v1",
            raw_text='{"action":"SCROLL_DOWN"}',
        )


def _make_sample_screen() -> NormalizedScreen:
    return NormalizedScreen(
        foreground_bundle="com.example.shop",
        screen_width=1260,
        screen_height=2720,
        fingerprint="fp_som",
        elements=[
            UIElement(
                index=0, element_id="e0", node_type="TextInput", text="", hint="搜索商品",
                description="", clickable=True, scrollable=False, editable=True,
                bounds=Bounds(80, 200, 1180, 320),
            ),
            UIElement(
                index=1, element_id="e1", node_type="Button", text="领券中心",
                description="", clickable=True, scrollable=False, editable=False,
                bounds=Bounds(100, 420, 600, 560),
            ),
            UIElement(
                index=2, element_id="e2", node_type="Text", text="今日福利",
                description="", clickable=False, scrollable=False, editable=False,
                bounds=Bounds(100, 620, 400, 680),
            ),
        ],
    )


class TestWebWorkbench(unittest.TestCase):
    def test_serialize_som_boxes_matches_som_overlay(self) -> None:
        scr = _make_sample_screen()
        expected_ids = [el.index for el in select_som_elements(scr)]
        boxes = serialize_som_boxes(scr)
        self.assertEqual([b["index"] for b in boxes], expected_ids)
        by_idx = {b["index"]: b for b in boxes}
        self.assertEqual(by_idx[0]["cat"], "editable")
        self.assertEqual(by_idx[0]["color"], "#16a34a")
        self.assertEqual(by_idx[1]["cat"], "clickable")
        self.assertEqual(by_idx[1]["color"], "#dc2626")
        self.assertEqual(by_idx[2]["cat"], "text")
        self.assertEqual(by_idx[2]["color"], "#2563eb")

    def test_agent_captures_inspector_prompts_and_som_in_trace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace_dir = Path(tmp) / "audit_test"
            driver = MockHarmonyDriver(scenario="compliant")
            agent = HarmonyMobileJevAgent(
                driver=driver,
                jev_client=MockJevClient(),
                llm_client=_InspectorMockLLM(),
                brain="hybrid",
                max_steps=4,
                step_delay_sec=0.0,
                capture_screenshots=False,
                capture_inspector=True,
                trace_dir=trace_dir,
            )
            res = agent.run_security_audit(bundle_name="com.demo.harmonyshop", scenario="general")
            self.assertGreaterEqual(len(res.steps), 1)
            lines = [json.loads(ln) for ln in (trace_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertTrue(any("inspector" in ln and "som_boxes" in ln["inspector"] for ln in lines))
            jev_steps = [ln for ln in lines if ln.get("inspector", {}).get("jev")]
            self.assertTrue(jev_steps, "Expected at least one step with captured Jev prompt debug")
            jdbg = jev_steps[0]["inspector"]["jev"]
            self.assertIn("state", jdbg)
            self.assertIn("questions", jdbg)
            self.assertIn("choices", jdbg)

    def test_dispatch_routes_and_path_traversal_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tdir = root / "audit_20261231_000001"
            (tdir / "screenshots").mkdir(parents=True)
            img_path = tdir / "screenshots" / "step_01.png"
            img_bytes = b"\x89PNG\r\n\x1a\nfake"
            img_path.write_bytes(img_bytes)
            step = {
                "step": 1,
                "owner": "jev",
                "foreground_bundle": "com.gaosheng.mall",
                "screenshot_path": str(img_path),
                "action": {"action": "TAP", "target_index": 0, "source": "jev"},
                "executed": True,
                "inspector": {"screen_size": [1260, 2720], "som_boxes": []},
            }
            (tdir / "trace.jsonl").write_text(json.dumps(step) + "\n", encoding="utf-8")
            (tdir / "summary.json").write_text(
                json.dumps({"mode": "audit", "brain": "hybrid", "goal": "test", "total_steps": 1, "steps": [step]}),
                encoding="utf-8",
            )
            mgr = WorkbenchSessionManager(traces_root=root)

            st, ct, body = dispatch_workbench_request("GET", "/", manager=mgr)
            self.assertEqual(st, 200)
            self.assertIn("text/html", ct)
            self.assertIn(b"somSvg", body)
            self.assertIn(b"Jev ", body)

            st, _, body = dispatch_workbench_request("GET", "/api/session", manager=mgr)
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(body)["status"], "idle")

            st, _, body = dispatch_workbench_request("GET", "/api/traces", manager=mgr)
            self.assertEqual(st, 200)
            traces = json.loads(body)["traces"]
            self.assertEqual(len(traces), 1)
            self.assertEqual(traces[0]["name"], "audit_20261231_000001")

            st, _, body = dispatch_workbench_request("GET", "/api/traces/audit_20261231_000001", manager=mgr)
            self.assertEqual(st, 200)
            detail = json.loads(body)
            self.assertEqual(detail["steps"][0]["screenshot_url"], "/api/traces/audit_20261231_000001/file/screenshots/step_01.png")

            st, ct, body = dispatch_workbench_request(
                "GET", "/api/traces/audit_20261231_000001/file/screenshots/step_01.png", manager=mgr
            )
            self.assertEqual(st, 200)
            self.assertEqual(ct, "image/png")
            self.assertEqual(body, img_bytes)

            # Strict path traversal rejection
            st_bad1, _, _ = dispatch_workbench_request("GET", "/api/traces/../etc/passwd", manager=mgr)
            self.assertEqual(st_bad1, 404)
            st_bad2, _, _ = dispatch_workbench_request(
                "GET", "/api/traces/audit_20261231_000001/file/../../secret.png", manager=mgr
            )
            self.assertEqual(st_bad2, 404)

    def test_start_run_mock_and_cooperative_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = WorkbenchSessionManager(traces_root=Path(tmp))
            st, _, body = dispatch_workbench_request(
                "POST",
                "/api/run/start",
                {
                    "mode": "audit",
                    "driver": "mock",
                    "mock_scenario": "compliant",
                    "brain": "hybrid",
                    "bundle": "com.demo.harmonyshop",
                    "scenario": "enforce-grant",
                    "steps": 4,
                },
                manager=mgr,
            )
            self.assertEqual(st, 200)
            res = json.loads(body)
            self.assertTrue(res["ok"])
            # Wait briefly for mock worker to finish
            deadline = time.monotonic() + 8.0
            while mgr.status != "idle" and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertEqual(mgr.status, "idle")
            snap = mgr.get_snapshot()
            self.assertGreaterEqual(len(snap["active_run"]["steps"]), 1)

            # Direct stop check on a fresh event works cleanly
            stop_ev = threading.Event()
            stop_ev.set()
            agent = HarmonyMobileJevAgent(
                driver=MockHarmonyDriver(scenario="compliant"),
                jev_client=MockJevClient(),
                brain="jev",
                max_steps=10,
                step_delay_sec=0.0,
                stop_event=stop_ev,
            )
            stopped = agent.run_security_audit(bundle_name="com.demo.harmonyshop")
            self.assertEqual(stopped.stop_reason, "stopped_by_user")
            self.assertEqual(len(stopped.steps), 0)

    def test_cli_parser_accepts_web_subcommand(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["web", "--port", "8799", "--no-browser", "--traces-dir", "my_traces"])
        self.assertEqual(args.command, "web")
        self.assertEqual(args.port, 8799)
        self.assertTrue(args.no_browser)
        self.assertEqual(args.traces_dir, "my_traces")

    def test_prompts_api_and_per_run_scenario_prompt_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_path = tmp_path / "config.json"
            mgr = WorkbenchSessionManager(traces_root=tmp_path / "traces", config_path=cfg_path)

            # 1. HTML exposes the inline prompt editor bar controls
            st_html, _, raw_html = dispatch_workbench_request("GET", "/", manager=mgr)
            self.assertEqual(st_html, 200)
            html = raw_html.decode("utf-8")
            for token in ("promptBar", "scenarioPromptInput", "savePromptBtn", "resetPromptBtn"):
                self.assertIn(token, html)

            # 2. GET /api/prompts returns all 6 scenarios with defaults
            st_get, _, raw_get = dispatch_workbench_request("GET", "/api/prompts", manager=mgr)
            self.assertEqual(st_get, 200)
            data_get = json.loads(raw_get.decode("utf-8"))
            self.assertTrue(data_get["ok"])
            self.assertEqual(len(data_get["scenarios"]), 6)
            by_id = {s["id"]: s for s in data_get["scenarios"]}
            self.assertFalse(by_id["enforce-grant"]["customized"])
            self.assertEqual(
                by_id["enforce-grant"]["effective_prompt"],
                by_id["enforce-grant"]["default_prompt"],
            )

            # 3. POST /api/prompts saves custom prompt to config.json and resets when empty
            custom_text = "自定义工作台拒权提示词：若不允许已选中直接点确定"
            st_save, _, raw_save = dispatch_workbench_request(
                "POST",
                "/api/prompts",
                {"scenario": "enforce-grant", "prompt": custom_text},
                manager=mgr,
            )
            self.assertEqual(st_save, 200)
            saved_data = json.loads(raw_save.decode("utf-8"))
            saved_enforce = {s["id"]: s for s in saved_data["scenarios"]}["enforce-grant"]
            self.assertTrue(saved_enforce["customized"])
            self.assertEqual(saved_enforce["effective_prompt"], custom_text)

            st_reset, _, raw_reset = dispatch_workbench_request(
                "POST",
                "/api/prompts",
                {"scenario": "enforce-grant", "prompt": ""},
                manager=mgr,
            )
            self.assertEqual(st_reset, 200)
            reset_enforce = {s["id"]: s for s in json.loads(raw_reset.decode("utf-8"))["scenarios"]}["enforce-grant"]
            self.assertFalse(reset_enforce["customized"])

            # 4. POST /api/run/start with per-run scenario_prompt overrides goal focus immediately
            override_prompt = "自定义单次测试提示词"
            st_run, _, raw_run = dispatch_workbench_request(
                "POST",
                "/api/run/start",
                {
                    "mode": "audit",
                    "driver": "mock",
                    "mock_scenario": "compliant",
                    "brain": "jev",
                    "bundle": "com.demo.harmonyshop",
                    "scenario": "enforce-grant",
                    "scenario_prompt": override_prompt,
                    "steps": 2,
                },
                manager=mgr,
            )
            self.assertEqual(st_run, 200)
            self.assertTrue(json.loads(raw_run.decode("utf-8"))["ok"])
            deadline = time.monotonic() + 8.0
            while mgr.status != "idle" and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertEqual(mgr.status, "idle")
            snap = mgr.get_snapshot()
            self.assertIn(override_prompt, snap["active_run"]["summary"]["goal"])


if __name__ == "__main__":
    unittest.main()
