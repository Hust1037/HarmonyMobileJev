"""Unit & timing tests for Design 1 (Checklist) + Design 2 (Async Speculative Lookahead)."""

from __future__ import annotations

import os
import threading
import time
import unittest
from typing import Any
from unittest import mock

from harmony_mobile_jev.cognition.llm_client import LLMClientError, LLMDecision
from harmony_mobile_jev.core.models import JevChoiceResult, JevResponse
from harmony_mobile_jev.execution.drivers.mock_driver import MockHarmonyDriver, _node
from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent


class ThreeHopSettingsDriver(MockHarmonyDriver):
    """Settings app with 3 read-only levels plus an off-path Display subpage & edit/danger controls."""

    def __init__(self, *, tap_delay_sec: float = 0.0) -> None:
        super().__init__(scenario="compliant")
        self.state = "settings_home"
        self.foreground_bundle = "com.huawei.hmos.settings"
        self.foreground_ability = "MainAbility"
        self.tap_delay_sec = tap_delay_sec
        self.more_taps = 0

    def start_app(self, bundle_name: str, ability_name: str = "EntryAbility") -> None:
        self.history.append(f"START:{bundle_name}")
        self.foreground_bundle = bundle_name
        self.foreground_ability = ability_name
        if bundle_name == "com.huawei.hmos.settings":
            self.state = "settings_home"

    def dump_layout(self) -> dict[str, Any]:
        b, a = self.foreground_bundle, self.foreground_ability
        if self.state == "settings_home":
            return _node(
                "RootNode",
                "[0,0][1260,2720]",
                bundle=b,
                ability=a,
                children=[
                    _node("Text", "[60,120][400,220]", text="设置"),
                    _node(
                        "ListItem",
                        "[60,360][1200,520]",
                        el_id="item_more",
                        clickable=True,
                        children=[_node("Text", "[100,400][900,480]", text="更多连接")],
                    ),
                    _node(
                        "ListItem",
                        "[60,560][1200,720]",
                        el_id="item_display",
                        clickable=True,
                        children=[_node("Text", "[100,600][900,680]", text="显示设置")],
                    ),
                    _node(
                        "ListItem",
                        "[60,760][1200,920]",
                        el_id="item_privacy",
                        clickable=True,
                        children=[_node("Text", "[100,800][900,880]", text="隐私安全")],
                    ),
                    _node(
                        "TextInput",
                        "[60,960][1200,1080]",
                        el_id="search_box",
                        text="搜索设置",
                        clickable=True,
                    ),
                    _node(
                        "Button",
                        "[60,1120][1200,1240]",
                        el_id="btn_pay",
                        text="支付订单",
                        clickable=True,
                    ),
                ],
            )
        if self.state == "more_connections":
            return _node(
                "RootNode",
                "[0,0][1260,2720]",
                bundle=b,
                ability=a,
                children=[
                    _node("Text", "[180,130][600,220]", text="更多连接详情"),
                    _node(
                        "ListItem",
                        "[60,360][1200,520]",
                        el_id="item_bt",
                        clickable=True,
                        children=[_node("Text", "[100,400][900,480]", text="蓝牙")],
                    ),
                    _node(
                        "TextInput",
                        "[60,560][1200,680]",
                        el_id="bt_search",
                        text="搜索设备",
                        clickable=True,
                    ),
                ],
            )
        if self.state == "bluetooth_page":
            return _node(
                "RootNode",
                "[0,0][1260,2720]",
                bundle=b,
                ability=a,
                children=[
                    _node("Text", "[180,130][600,220]", text="蓝牙设置"),
                    _node(
                        "Toggle",
                        "[980,320][1180,420]",
                        el_id="toggle_bt",
                        text="蓝牙 开关",
                        clickable=True,
                    ),
                ],
            )
        if self.state == "display_page":
            return _node(
                "RootNode",
                "[0,0][1260,2720]",
                bundle=b,
                ability=a,
                children=[
                    _node("Text", "[180,130][600,220]", text="亮度与护眼"),
                    _node("Button", "[60,400][500,500]", el_id="btn_bright", text="深色模式", clickable=True),
                ],
            )
        if self.state == "privacy_page":
            return _node(
                "RootNode",
                "[0,0][1260,2720]",
                bundle=b,
                ability=a,
                children=[
                    _node("Text", "[180,130][600,220]", text="隐私中心"),
                    _node("Text", "[180,320][700,400]", text="隐私保护已开启"),
                ],
            )
        return _node("RootNode", "[0,0][1260,2720]", bundle=b, ability=a)

    def tap(self, x: int, y: int) -> None:
        if self.tap_delay_sec > 0:
            time.sleep(self.tap_delay_sec)
        self.history.append(f"TAP:{x},{y}")
        if self.state == "settings_home":
            if 360 <= y <= 520:
                self.more_taps += 1
                self.state = "more_connections"
            elif 560 <= y <= 720:
                self.state = "display_page"
            elif 760 <= y <= 920:
                self.state = "privacy_page"
        elif self.state == "more_connections":
            if 360 <= y <= 520:
                self.state = "bluetooth_page"

    def press_back(self) -> None:
        if self.tap_delay_sec > 0:
            time.sleep(self.tap_delay_sec)
        self.history.append("BACK")
        if self.state in {"more_connections", "display_page", "privacy_page"}:
            self.state = "settings_home"
        elif self.state == "bluetooth_page":
            self.state = "more_connections"


class CueJev:
    """Fast Jev double matching literal cues or returning predetermined clicks."""

    def __init__(self, *, override_picks: list[str] | None = None, delay_sec: float = 0.0) -> None:
        self.override_picks = list(override_picks or [])
        self.delay_sec = delay_sec
        self.calls: list[dict[str, Any]] = []

    def system_one(self, state: Any, questions: dict[str, Any], **kwargs: Any) -> JevResponse:
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        goal = str((state or {}).get("goal") or "")
        self.calls.append({"goal": goal, "questions": questions})
        criteria: dict[str, str] = (questions.get("target") or {}).get("criteria") or {}

        picked: str | None = None
        if self.override_picks:
            wanted = self.override_picks.pop(0)
            for k, desc in criteria.items():
                if wanted in desc:
                    picked = k
                    break
        if picked is None:
            for k, desc in criteria.items():
                # Pick criterion whose visible label appears in current subgoal/goal
                clean = desc.split(":")[-1].strip().strip('"')
                if clean and clean in goal:
                    picked = k
                    break
        if picked is None and criteria:
            picked = next(iter(criteria))

        choices: dict[str, JevChoiceResult] = {
            "action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.94}, confidence=0.94)
        }
        if picked is not None:
            choices["target"] = JevChoiceResult(
                choice=picked, probabilities={picked: 0.94}, confidence=0.94
            )
        return JevResponse(
            model="cue-jev",
            choices=choices,
            input_tokens=20,
            latency_ms=max(1.0, self.delay_sec * 1000.0),
        )


class TimedManager:
    """LLM double recording calling threads and simulating LLM API latency."""

    def __init__(self, handler: Any, *, delay_sec: float = 0.0) -> None:
        self.handler = handler
        self.delay_sec = delay_sec
        self.calls: list[dict[str, Any]] = []
        self.thread_ids: list[int] = []

    def decide(self, **kwargs: Any) -> LLMDecision:
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        self.calls.append(kwargs)
        self.thread_ids.append(threading.get_ident())
        return self.handler(len(self.calls), kwargs)


def _index_of(screen_state: str, needle: str) -> int:
    import re

    for line in screen_state.splitlines():
        if needle in line:
            m = re.match(r"^\s*\[(\d+)\]", line)
            if m:
                return int(m.group(1))
    raise AssertionError(f"{needle!r} not found in:\n{screen_state}")


def _agent(
    driver: ThreeHopSettingsDriver,
    jev: Any,
    llm: Any,
    *,
    brain: str = "hybrid",
    checklist_mode: bool = True,
    speculative_mode: bool = True,
    max_steps: int = 10,
    events: list[dict[str, Any]] | None = None,
) -> HarmonyMobileJevAgent:
    return HarmonyMobileJevAgent(
        driver=driver,
        jev_client=jev,
        llm_client=llm,
        brain=brain,
        max_steps=max_steps,
        step_delay_sec=0.0,
        auto_launch_app=True,
        allow_ondemand_screenshots=False,
        checklist_mode=checklist_mode,
        speculative_mode=speculative_mode,
        on_event=(events.append if events is not None else None),
    )


class TestSpeculativeExecution(unittest.TestCase):
    def test_speculative_default_off(self) -> None:
        with mock.patch.dict(os.environ, {"HMJEV_SPECULATIVE": ""}, clear=False):
            agent = HarmonyMobileJevAgent(
                ThreeHopSettingsDriver(),
                CueJev(),
                llm_client=TimedManager(lambda n, kw: LLMDecision(action="DONE", request_accomplished=True)),
                brain="hybrid",
                checklist_mode=True,
            )
            self.assertFalse(agent.speculative_mode)

    def test_speculative_overlaps_llm_init_and_beats_sync_and_llm_wall_time(self) -> None:
        llm_delay = 0.22
        jev_delay = 0.015
        tap_delay = 0.06
        goal = "打开设置，进入更多连接，然后打开蓝牙"

        def hybrid_handler(turn: int, kw: dict[str, Any]) -> LLMDecision:
            if turn == 1:
                return LLMDecision(
                    action="",
                    reasoning="compile 2-hop checklist",
                    memory=["app=settings"],
                    text_bindings={"连接入口": "更多连接"},
                    checklist=[
                        {"intent": "点击更多连接", "tick_rule": {"type": "left_screen"}},
                        {"intent": "进入蓝牙页面", "tick_rule": {"type": "text_visible", "text": "蓝牙 开关"}},
                    ],
                    input_tokens=40,
                    output_tokens=20,
                    latency_ms=llm_delay * 1000.0,
                )
            return LLMDecision(
                action="",
                reasoning="verified done",
                request_accomplished=True,
                answer="ok",
                input_tokens=20,
                output_tokens=5,
                latency_ms=llm_delay * 1000.0,
            )

        def pure_llm_handler(turn: int, kw: dict[str, Any]) -> LLMDecision:
            scr = str(kw.get("screen_state") or "")
            if "蓝牙 开关" in scr:
                return LLMDecision(action="DONE", request_accomplished=True, reasoning="on bt")
            if "蓝牙" in scr and "更多连接详情" in scr:
                return LLMDecision(action="TAP", target_index=_index_of(scr, "蓝牙"), reasoning="tap bt")
            return LLMDecision(action="TAP", target_index=_index_of(scr, "更多连接"), reasoning="tap more")

        # 1. Pure LLM baseline (~3 * llm_delay + 2 * tap_delay)
        drv_llm = ThreeHopSettingsDriver(tap_delay_sec=tap_delay)
        res_llm = _agent(
            drv_llm,
            None,
            TimedManager(pure_llm_handler, delay_sec=llm_delay),
            brain="llm",
            checklist_mode=False,
            speculative_mode=False,
        ).run_goal(goal, start_bundle="com.huawei.hmos.settings")
        self.assertTrue(res_llm.success)

        # 2. Sync Checklist baseline (HMJEV_SPECULATIVE=0)
        drv_sync = ThreeHopSettingsDriver(tap_delay_sec=tap_delay)
        res_sync = _agent(
            drv_sync,
            CueJev(delay_sec=jev_delay),
            TimedManager(hybrid_handler, delay_sec=llm_delay),
            brain="hybrid",
            checklist_mode=True,
            speculative_mode=False,
        ).run_goal(goal, start_bundle="com.huawei.hmos.settings")
        self.assertTrue(res_sync.success)

        # 3. Design 1 + Design 2 (Checklist + Async Speculative Pipeline)
        events: list[dict[str, Any]] = []
        drv_spec = ThreeHopSettingsDriver(tap_delay_sec=tap_delay)
        mgr_spec = TimedManager(hybrid_handler, delay_sec=llm_delay)
        main_tid = threading.get_ident()
        t0 = time.perf_counter()
        res_spec = _agent(
            drv_spec,
            CueJev(delay_sec=jev_delay),
            mgr_spec,
            brain="hybrid",
            checklist_mode=True,
            speculative_mode=True,
            events=events,
        ).run_goal(goal, start_bundle="com.huawei.hmos.settings")
        spec_wall = time.perf_counter() - t0

        self.assertTrue(res_spec.success)
        self.assertEqual(res_spec.stop_reason, "goal_completed")
        self.assertEqual(drv_spec.state, "bluetooth_page")
        # Worker ran off the main thread while Jev + driver executed concurrently
        self.assertNotEqual(mgr_spec.thread_ids[0], main_tid)
        # Memory merged safely back on main thread
        self.assertIn("app=settings", res_spec.memory_snapshot)

        m = res_spec.metrics
        self.assertGreaterEqual(m["speculative_steps"], 2)
        self.assertEqual(m["speculative_hits"], 1)
        self.assertEqual(m["speculative_rollbacks"], 0)
        self.assertEqual(m["speculative_replayed_ticks"], 2)
        self.assertGreater(m["speculative_overlap_ms"], 80.0)
        self.assertEqual(m["llm_manager_calls"], 1)

        wall_sync = res_sync.metrics["wall_ms"] / 1000.0
        self.assertLess(spec_wall, wall_sync)
        self.assertLess(spec_wall, 0.50)  # vs ~0.78s pure LLM (3 LLM calls)

        types = [e["type"] for e in events]
        self.assertIn("speculative_started", types)
        self.assertIn("speculative_step", types)
        self.assertIn("speculative_joined", types)

    def test_speculative_commit_barrier_blocks_danger_and_editable_targets(self) -> None:
        events: list[dict[str, Any]] = []
        driver = ThreeHopSettingsDriver()
        # Speculative Jev tries to click "支付订单" (danger keyword) right away!
        jev = CueJev(override_picks=["支付订单", "更多连接"])

        def handler(turn: int, kw: dict[str, Any]) -> LLMDecision:
            if turn == 1:
                return LLMDecision(
                    action="",
                    reasoning="open more connections safely",
                    checklist=[{"intent": "点击更多连接", "tick_rule": {"type": "left_screen"}}],
                )
            return LLMDecision(action="", request_accomplished=True, reasoning="done", answer="ok")

        mgr = TimedManager(handler, delay_sec=0.05)
        res = _agent(
            driver,
            jev,
            mgr,
            speculative_mode=True,
            events=events,
        ).run_goal("打开设置，浏览全部列表，并完成", start_bundle="com.huawei.hmos.settings")

        self.assertTrue(res.success)
        # Never tapped y=1180 ("支付订单")!
        self.assertNotIn("TAP:630,1180", driver.history)
        barriers = [e for e in events if e["type"] == "speculative_barrier"]
        self.assertTrue(any("danger_barrier:支付" in e.get("reason", "") for e in barriers))

        # Also test editable input barrier stops TAP on TextInput during speculation
        events2: list[dict[str, Any]] = []
        driver2 = ThreeHopSettingsDriver()
        jev2 = CueJev(override_picks=["搜索设置", "更多连接"])
        res2 = _agent(
            driver2,
            jev2,
            TimedManager(handler, delay_sec=0.05),
            speculative_mode=True,
            events=events2,
        ).run_goal("打开设置，浏览全部列表，并完成", start_bundle="com.huawei.hmos.settings")
        self.assertTrue(res2.success)
        self.assertTrue(
            any("editable_target_barrier" in e.get("reason", "") for e in events2 if e["type"] == "speculative_barrier")
        )

    def test_speculative_misprediction_triggers_back_rollback_and_recovers(self) -> None:
        events: list[dict[str, Any]] = []
        driver = ThreeHopSettingsDriver()
        # Speculative Jev mistakenly picks "显示设置" instead of "隐私安全", then after rollback picks "隐私安全".
        jev = CueJev(override_picks=["显示设置", "隐私安全"])

        def handler(turn: int, kw: dict[str, Any]) -> LLMDecision:
            if turn == 1:
                return LLMDecision(
                    action="",
                    reasoning="need privacy page",
                    checklist=[{"intent": "进入隐私安全", "tick_rule": {"type": "text_visible", "text": "隐私中心"}}],
                )
            return LLMDecision(action="", request_accomplished=True, reasoning="privacy verified")

        res = _agent(
            driver,
            jev,
            TimedManager(handler, delay_sec=0.12),
            speculative_mode=True,
            events=events,
        ).run_goal("打开设置，进入隐私中心，然后查看状态", start_bundle="com.huawei.hmos.settings")

        self.assertTrue(res.success)
        self.assertEqual(driver.state, "privacy_page")
        self.assertEqual(res.metrics["speculative_rollbacks"], 1)
        self.assertEqual(res.metrics["speculative_rollback_steps"], 1)
        self.assertIn("BACK", driver.history)
        rollbacks = [e for e in events if e["type"] == "speculative_rollback"]
        self.assertEqual(len(rollbacks), 1)
        joined = [e for e in events if e["type"] == "speculative_joined"]
        self.assertEqual(joined[0]["outcome"], "miss")

    def test_speculative_dedups_already_executed_direct_action(self) -> None:
        driver = ThreeHopSettingsDriver()
        jev = CueJev()

        def handler(turn: int, kw: dict[str, Any]) -> LLMDecision:
            if turn == 1:
                return LLMDecision(
                    action="TAP",
                    target_index=1,  # index 1 on settings_home is 更多连接
                    reasoning="tap 更多连接 directly",
                    checklist=[{"intent": "进入蓝牙页面", "tick_rule": {"type": "text_visible", "text": "蓝牙 开关"}}],
                )
            return LLMDecision(action="", request_accomplished=True, reasoning="done")

        res = _agent(
            driver,
            jev,
            TimedManager(handler, delay_sec=0.08),
            speculative_mode=True,
        ).run_goal("打开设置，进入更多连接，然后打开蓝牙", start_bundle="com.huawei.hmos.settings")

        self.assertTrue(res.success)
        self.assertEqual(driver.state, "bluetooth_page")
        # Speculation already tapped 更多连接 once; direct_action was NOT double-fired!
        self.assertEqual(driver.more_taps, 1)

    def test_speculative_worker_error_terminates_cleanly(self) -> None:
        driver = ThreeHopSettingsDriver()

        def failing_handler(turn: int, kw: dict[str, Any]) -> LLMDecision:
            raise LLMClientError("simulated llm outage")

        res = _agent(
            driver,
            CueJev(),
            TimedManager(failing_handler, delay_sec=0.04),
            speculative_mode=True,
        ).run_goal("打开设置，进入更多连接，然后打开蓝牙", start_bundle="com.huawei.hmos.settings")

        self.assertFalse(res.success)
        self.assertEqual(res.stop_reason, "manager_error")

    def test_cli_speculative_flag_and_env_resolution(self) -> None:
        from harmony_mobile_jev.cli.main import build_parser

        parser = build_parser()
        args_on = parser.parse_args(["run", "打开设置", "--speculative", "--checklist"])
        self.assertTrue(args_on.speculative)
        self.assertTrue(args_on.checklist)

        args_off = parser.parse_args(["run", "打开设置", "--no-speculative"])
        self.assertFalse(args_off.speculative)

        with mock.patch.dict(
            os.environ,
            {"HMJEV_SPECULATIVE": "1", "HMJEV_SPECULATIVE_MAX_STEPS": "4"},
            clear=False,
        ):
            agent = HarmonyMobileJevAgent(
                ThreeHopSettingsDriver(),
                CueJev(),
                llm_client=TimedManager(lambda n, kw: LLMDecision(action="DONE")),
                brain="hybrid",
                checklist_mode=True,
            )
            self.assertTrue(agent.speculative_mode)
            self.assertEqual(agent.speculative_max_steps, 4)


if __name__ == "__main__":
    unittest.main()
