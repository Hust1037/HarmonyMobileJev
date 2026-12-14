"""Unit tests for server-side inference latency tracking (excluding network RTT)."""

import json
import unittest
from pathlib import Path

from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent
from harmony_mobile_jev.execution.drivers import MockHarmonyDriver
from harmony_mobile_jev.cognition.jev_client import parse_jev_response
from harmony_mobile_jev.cognition.llm_client import LLMDecision, MockLLMClient, _extract_server_latency
from harmony_mobile_jev.perception.ui_normalizer import normalize_harmony_layout


class ServerTimedMockLLM(MockLLMClient):
    """Simulates a remote Colab 9B VLM where client RTT=2400ms but server GPU=380ms."""

    def decide(self, *, mode, goal, screen_state, recent_actions, installed_apps=None,
               screenshot_path=None, hybrid_hint="", grid_mode=False) -> LLMDecision:
        dec = super().decide(
            mode=mode, goal=goal, screen_state=screen_state,
            recent_actions=recent_actions, installed_apps=installed_apps,
            screenshot_path=screenshot_path, hybrid_hint=hybrid_hint, grid_mode=grid_mode,
        )
        dec.latency_ms = 2400.0
        dec.server_latency_ms = 380.0
        return dec


class TestServerLatencyTracking(unittest.TestCase):
    def test_extract_server_latency_from_header_and_body(self) -> None:
        self.assertAlmostEqual(
            _extract_server_latency({"server_latency_ms": 512.4}, {"x-inference-latency-ms": "498.2"}) or 0.0,
            498.2,
        )
        self.assertAlmostEqual(
            _extract_server_latency({"server_latency_ms": 512.4}, {}) or 0.0,
            512.4,
        )
        self.assertIsNone(_extract_server_latency({}, {}))

    def test_jev_response_extracts_server_latency(self) -> None:
        resp = parse_jev_response(
            {"model": ".", "latency_ms": 613.37, "answers": {}},
            latency_ms=681.0,
        )
        self.assertAlmostEqual(resp.latency_ms, 681.0)
        self.assertAlmostEqual(resp.server_latency_ms or 0.0, 613.37)

    def test_agent_computes_avg_server_decide_ms(self) -> None:
        driver = MockHarmonyDriver(scenario="compliant")
        llm = ServerTimedMockLLM()
        agent = HarmonyMobileJevAgent(
            driver=driver,
            llm_client=llm,
            brain="llm",
            max_steps=6,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开设置并进入 WLAN 页面")
        self.assertTrue(res.success)
        self.assertAlmostEqual(res.avg_decide_ms, 2400.0)
        self.assertAlmostEqual(res.avg_server_decide_ms or 0.0, 380.0)

    def test_xcomponent_with_rich_semantics_skips_visual_fallback(self) -> None:
        tree = {
            "attributes": {"type": "RootNode", "bounds": "[0,0][1260,2844]"},
            "children": [
                {"attributes": {"type": "XComponent", "bounds": "[0,0][1260,2800]"}, "children": []},
                {"attributes": {"type": "Button", "text": "A", "clickable": True, "bounds": "[10,100][200,200]"}, "children": []},
                {"attributes": {"type": "Button", "text": "B", "clickable": True, "bounds": "[10,220][200,320]"}, "children": []},
                {"attributes": {"type": "Button", "text": "C", "clickable": True, "bounds": "[10,340][200,440]"}, "children": []},
                {"attributes": {"type": "Button", "text": "D", "clickable": True, "bounds": "[10,460][200,560]"}, "children": []},
            ],
        }
        scr = normalize_harmony_layout(tree)
        self.assertFalse(scr.needs_visual_fallback)

    def test_colab_notebook_is_valid_json(self) -> None:
        nb_path = Path(__file__).resolve().parents[2] / "colab" / "colab_vlm_server.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 4)


if __name__ == "__main__":
    unittest.main()
