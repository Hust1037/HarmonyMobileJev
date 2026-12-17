"""Tests for the Manager–Jev single-action tight feedback loop."""

import unittest

from harmony_mobile_jev.cognition.jev_client import JevClientError
from harmony_mobile_jev.cognition.llm_client import LLMDecision, MockLLMClient
from harmony_mobile_jev.cognition.jev_client import MockJevClient
from harmony_mobile_jev.cognition.output_schema import (
    build_manager_tool,
    validate_and_sanitize_manager_response,
)
from harmony_mobile_jev.core.models import JevChoiceResult, JevResponse
from harmony_mobile_jev.execution.drivers import MockHarmonyDriver
from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent
from harmony_mobile_jev.runtime.run_state import RunState


class ManagerProtocolMock(MockLLMClient):
    """Manager mock emitting plan/subgoal + completion for the new loop."""

    def __init__(self) -> None:
        super().__init__()
        self.manager_calls = 0
        self.executor_calls = 0
        self.seen_subgoals: list[str] = []

    def decide(self, **kwargs) -> LLMDecision:
        from harmony_mobile_jev.cognition.llm_client import LLMDecision as D

        role = kwargs.get("role", "manager")
        screen_state = kwargs.get("screen_state", "")
        low = screen_state.lower()
        if role == "executor":
            self.executor_calls += 1
            import re

            for kw in ("wlan", "设置"):
                for line in screen_state.splitlines():
                    m = re.match(r"^\s*\[(\d+)\]", line)
                    if m and kw in line.lower():
                        return D(
                            action="TAP",
                            target_index=int(m.group(1)),
                            reasoning="llm fallback tap",
                            input_tokens=40,
                            output_tokens=8,
                            latency_ms=25.0,
                        )
            return D(action="BACK", reasoning="fallback back", input_tokens=20, output_tokens=5)

        self.manager_calls += 1
        self.seen_subgoals.append(str(kwargs.get("current_subgoal") or ""))
        if "wlan 设置" in low:
            return D(
                action="",
                reasoning="WLAN page visible",
                plan="已完成",
                request_accomplished=True,
                answer="已进入 WLAN 页面",
                input_tokens=60,
                output_tokens=12,
                latency_ms=40.0,
            )
        if "wlan" in low:
            return D(
                action="",
                reasoning="tap WLAN entry",
                plan="点击 WLAN\n确认页面已打开",
                subgoal="点击 WLAN",
                input_tokens=60,
                output_tokens=12,
                latency_ms=40.0,
            )
        return D(
            action="",
            reasoning="tap Settings entry",
            plan="点击 设置\n点击 WLAN",
            subgoal="点击 设置",
            input_tokens=60,
            output_tokens=12,
            latency_ms=40.0,
        )


class TestManagerSchema(unittest.TestCase):
    def test_manager_tool_and_first_line_subgoal(self) -> None:
        tool = build_manager_tool()
        props = tool["input_schema"]["properties"]
        self.assertIn("plan", props)
        self.assertIn("request_accomplished", props)
        self.assertNotIn("replan", props)
        sanitized = validate_and_sanitize_manager_response(
            {
                "reasoning": "next",
                "plan": "点击顶部搜索框\n输入关键词",
                "memory": ["setting=on"],
                "request_accomplished": False,
            }
        )
        self.assertEqual(sanitized["subgoal"], "点击顶部搜索框")
        self.assertEqual(sanitized["memory"], ["setting=on"])

    def test_manager_completion_and_empty_decision_rejected(self) -> None:
        done = validate_and_sanitize_manager_response(
            {"reasoning": "done", "request_accomplished": True, "answer": "ok"}
        )
        self.assertTrue(done["request_accomplished"])
        with self.assertRaises(Exception):
            validate_and_sanitize_manager_response({"reasoning": "nothing"})


class TestManagerJevLoop(unittest.TestCase):
    def test_manager_jev_single_action_loop_emits_typed_events(self) -> None:
        jev = MockJevClient()
        llm = ManagerProtocolMock()
        events: list[dict] = []
        agent = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(scenario="compliant"),
            jev_client=jev,
            llm_client=llm,
            brain="hybrid",
            max_steps=8,
            step_delay_sec=0.0,
            execution_arch="manager",
            on_event=events.append,
        )
        res = agent.run_goal("打开设置并进入 WLAN 页面")
        self.assertTrue(res.success)
        self.assertEqual(res.stop_reason, "goal_completed")
        self.assertGreater(jev.call_count, 0)
        self.assertTrue(all(s.action.source == "jev" for s in res.steps))
        event_types = [e["type"] for e in events]
        for required in (
            "start",
            "manager_input",
            "manager_context",
            "manager_response",
            "manager_plan_details",
            "manager_plan",
            "executor_input",
            "jev_request",
            "jev_response",
            "executor_action",
            "tool_execution",
            "executor_result",
            "finalize",
            "result",
        ):
            self.assertIn(required, event_types)

    def test_jev_error_retries_then_falls_back_to_llm_executor(self) -> None:
        class FailingJev:
            def __init__(self) -> None:
                self.calls = 0

            def system_one(self, *args, **kwargs):
                self.calls += 1
                raise JevClientError("jev endpoint timeout")

        jev = FailingJev()
        llm = ManagerProtocolMock()
        events: list[dict] = []
        agent = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(scenario="compliant"),
            jev_client=jev,
            llm_client=llm,
            brain="hybrid",
            max_steps=8,
            step_delay_sec=0.0,
            execution_arch="manager",
            on_event=events.append,
        )
        res = agent.run_goal("打开设置并进入 WLAN 页面")
        self.assertTrue(res.success)
        self.assertGreater(llm.executor_calls, 0)
        self.assertTrue(any(s.action.source == "llm" for s in res.steps))
        event_types = [e["type"] for e in events]
        self.assertIn("retry", event_types)
        self.assertIn("error", event_types)
        self.assertIn("backend_fallback", event_types)

    def test_jev_abstain_does_not_execute_and_trips_circuit_breaker(self) -> None:
        class AbstainJev:
            def __init__(self) -> None:
                self.calls = 0

            def system_one(self, state, questions, **kwargs):
                self.calls += 1
                return JevResponse(
                    model="mock",
                    choices={
                        "action": JevChoiceResult(
                            choice="BLOCKED",
                            probabilities={"BLOCKED": 0.95},
                            confidence=0.95,
                        )
                    },
                    input_tokens=30,
                    latency_ms=12.0,
                )

        jev = AbstainJev()
        llm = ManagerProtocolMock()
        events: list[dict] = []
        agent = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(scenario="compliant"),
            jev_client=jev,
            llm_client=llm,
            brain="hybrid",
            max_steps=8,
            step_delay_sec=0.0,
            execution_arch="manager",
            on_event=events.append,
        )
        res = agent.run_goal("打开设置并进入 WLAN 页面")
        self.assertTrue(res.success)
        # Abstain steps are recorded as failed synthetic traces (no device action)
        abstains = [s for s in res.steps if s.error and s.error.startswith("abstain:")]
        self.assertGreaterEqual(len(abstains), 2)
        # After repeated abstains the executor backend locks to LLM and succeeds
        self.assertTrue(any(s.action.source == "llm" for s in res.steps))
        self.assertTrue(any(e["type"] == "backend_fallback" for e in events))

    def test_llm_brain_uses_direct_manager_action(self) -> None:
        llm = MockLLMClient()
        agent = HarmonyMobileJevAgent(
            driver=MockHarmonyDriver(scenario="compliant"),
            llm_client=llm,
            brain="llm",
            max_steps=8,
            step_delay_sec=0.0,
        )
        res = agent.run_goal("打开设置并进入 WLAN 页面")
        self.assertTrue(res.success)
        self.assertEqual(res.total_input_tokens, 0)
        self.assertGreater(res.total_llm_tokens, 0)
        self.assertTrue(all(s.action.source == "llm" for s in res.steps))


class TestTraceDirReset(unittest.TestCase):
    def test_reset_drops_previous_run_artifacts(self) -> None:
        import tempfile
        from pathlib import Path

        from harmony_mobile_jev.reporting.reporter import reset_run_artifacts

        with tempfile.TemporaryDirectory() as tmp:
            trace_dir = Path(tmp) / "run"
            (trace_dir / "screenshots").mkdir(parents=True)
            for name in ("trace.jsonl", "summary.json", "report.html", "jev_records.jsonl"):
                (trace_dir / name).write_text("stale", encoding="utf-8")
            (trace_dir / "screenshots" / "step_20_fallback.png").write_bytes(b"stale")
            (trace_dir / "notes.txt").write_text("keep me", encoding="utf-8")

            reset_run_artifacts(trace_dir)

            for name in ("trace.jsonl", "summary.json", "report.html", "jev_records.jsonl"):
                self.assertFalse((trace_dir / name).exists(), name)
            self.assertFalse((trace_dir / "screenshots").exists())
            self.assertTrue((trace_dir / "notes.txt").exists())

    def test_reset_creates_missing_dir(self) -> None:
        import tempfile
        from pathlib import Path

        from harmony_mobile_jev.reporting.reporter import reset_run_artifacts

        with tempfile.TemporaryDirectory() as tmp:
            trace_dir = Path(tmp) / "never" / "used"
            reset_run_artifacts(trace_dir)
            self.assertTrue(trace_dir.is_dir())


if __name__ == "__main__":
    unittest.main()
