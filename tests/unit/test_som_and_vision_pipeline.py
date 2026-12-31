"""Contract tests for SoM visual grounding, normalized tap_xy, freshness caching, audit quality, and transparent summaries."""

from __future__ import annotations

import io
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from PIL import Image

from harmony_mobile_jev.cognition.jev_client import MockJevClient
from harmony_mobile_jev.cognition.llm_client import GenerativeLLMClient
from harmony_mobile_jev.cognition.llm_types import LLMDecision
from harmony_mobile_jev.cognition.manager_schema import (
    OutputValidationError,
    validate_and_sanitize_manager_response,
)
from harmony_mobile_jev.cognition.output_schema import validate_and_sanitize_decision
from harmony_mobile_jev.cognition.router import SystemTwoLease, WorkingMemory
from harmony_mobile_jev.core.models import (
    ActionType,
    AgentAction,
    Bounds,
    ComplianceFinding,
    NormalizedScreen,
    RunResult,
    UIElement,
)
from harmony_mobile_jev.core.screen_format import _is_bottom_nav_item
from harmony_mobile_jev.execution.drivers.hdc_driver import parse_all_foreground_missions_from_aa_dump
from harmony_mobile_jev.execution.drivers.hmdriver2_driver import HmDriver2Adapter
from harmony_mobile_jev.execution.executor import ActionExecutor
from harmony_mobile_jev.perception.som_overlay import (
    SOM_DEFAULT_MAX_DIM,
    render_som_screenshot,
    select_som_elements,
)
from harmony_mobile_jev.reporting.console import MobilerunConsole
from harmony_mobile_jev.reporting.reporter import _render_html_report
from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent
from harmony_mobile_jev.runtime.agent_helpers import decide_with_llm, denormalize_tap_xy
from harmony_mobile_jev.runtime.audit_coverage import AuditCoverageTracker, _is_destructive_element
from harmony_mobile_jev.runtime.audit_jev import AuditStepCtx, _JevRawPick, _resolve_hybrid_escalation


def _el(
    idx: int,
    node_type: str,
    text: str,
    bounds: Bounds,
    *,
    clickable: bool = False,
    editable: bool = False,
    enabled: bool = True,
    element_id: str = "",
    description: str = "",
) -> UIElement:
    return UIElement(
        index=idx,
        node_type=node_type,
        text=text,
        element_id=element_id,
        description=description,
        bounds=bounds,
        clickable=clickable,
        scrollable=False,
        editable=editable,
        enabled=enabled,
    )


def _sample_screen(elements: list[UIElement], *, bundle: str = "com.example.shop") -> NormalizedScreen:
    return NormalizedScreen(
        elements=elements,
        fingerprint="fp_test",
        foreground_bundle=bundle,
        foreground_ability="EntryAbility",
        screen_width=1260,
        screen_height=2720,
    )


class _DummyDriver:
    def __init__(self) -> None:
        self.taps: list[tuple[int, int]] = []

    def get_foreground_app(self) -> tuple[str, str]:
        return ("com.example.shop", "EntryAbility")

    def dump_layout(self) -> dict[str, Any]:
        return {}

    def list_installed_apps(self) -> list[str]:
        return ["com.example.shop"]

    def start_app(self, bundle_name: str, ability_name: str = "EntryAbility") -> None:
        del bundle_name, ability_name

    def force_stop_app(self, bundle_name: str) -> None:
        del bundle_name

    def tap(self, x: int, y: int) -> None:
        self.taps.append((x, y))

    def swipe(self, x1: int, y1: int, x2: int, y2: int) -> None:
        del x1, y1, x2, y2

    def input_text(self, x: int, y: int, text: str, **kwargs: Any) -> None:
        del x, y, text, kwargs

    def press_back(self) -> None:
        pass

    def press_home(self) -> None:
        pass

    def screenshot(self, save_path: Path) -> Path | None:
        return save_path


class _SpyVisionLLM:
    def __init__(self, decision: LLMDecision, *, enable_vision: bool = True) -> None:
        self.decision = decision
        self.enable_vision = enable_vision
        self.last_kwargs: dict[str, Any] = {}

    def decide(self, **kwargs: Any) -> LLMDecision:
        self.last_kwargs = dict(kwargs)
        return self.decision


class TestSomAndVisionPipeline(unittest.TestCase):
    # ------------------------------------------------------------------
    # WP1: Set-of-Mark (SoM) Overlay Layer
    # ------------------------------------------------------------------
    def test_som_select_and_render_respects_rules_and_preserves_original(self) -> None:
        els = [
            _el(0, "Column", "", Bounds(0, 0, 1260, 2720), clickable=True),  # full-screen skip
            _el(1, "Text", "vivo x 500", Bounds(80, 140, 680, 240), clickable=False),  # compact text kept
            _el(2, "Button", "", Bounds(1080, 140, 1210, 240), clickable=True),  # clickable kept
            _el(3, "TextInput", "搜索", Bounds(60, 280, 1180, 380), editable=True),  # editable kept
            _el(4, "Button", "被采样剔除", Bounds(60, 420, 400, 520), clickable=True),  # not in allowed_indices
            _el(5, "Text", "A" * 40, Bounds(60, 600, 900, 700), clickable=False),  # too long text skipped
        ]
        scr = _sample_screen(els)
        selected = select_som_elements(scr, allowed_indices={0, 1, 2, 3, 5})
        self.assertEqual([e.index for e in selected], [1, 2, 3])

        with tempfile.TemporaryDirectory() as tmpdir:
            raw_png = Path(tmpdir) / "step_01.png"
            Image.new("RGB", (1260, 2720), color=(245, 245, 245)).save(raw_png)
            raw_bytes_before = raw_png.read_bytes()

            som_path = render_som_screenshot(
                raw_png,
                scr,
                allowed_indices={0, 1, 2, 3, 5},
                draw_ruler=True,
            )
            self.assertEqual(som_path, raw_png.with_name("step_01_som.jpg"))
            self.assertTrue(som_path.is_file())
            self.assertEqual(raw_png.read_bytes(), raw_bytes_before)
            with Image.open(som_path) as out_im:
                self.assertLessEqual(max(out_im.width, out_im.height), SOM_DEFAULT_MAX_DIM)

            # Invalid image falls back silently to original path
            bad_path = Path(tmpdir) / "corrupt.png"
            bad_path.write_bytes(b"not-an-image")
            self.assertEqual(render_som_screenshot(bad_path, scr), bad_path)

    def test_decide_with_llm_renders_som_unless_disabled(self) -> None:
        scr = _sample_screen([_el(0, "Button", "确定", Bounds(100, 200, 400, 300), clickable=True)])
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_png = Path(tmpdir) / "step_02.png"
            Image.new("RGB", (1260, 2720), color=(255, 255, 255)).save(raw_png)

            llm_on = _SpyVisionLLM(LLMDecision(action="TAP", target_index=0, reasoning="ok"), enable_vision=True)
            agent_on = HarmonyMobileJevAgent(driver=_DummyDriver(), llm_client=llm_on, brain="llm")
            with patch.dict(os.environ, {"HMJEV_SOM_VISION": "1"}, clear=False):
                decide_with_llm(
                    agent_on,
                    mode="goal",
                    goal="点击确定",
                    screen=scr,
                    steps=[],
                    installed_apps=None,
                    shot_path=str(raw_png),
                )
            self.assertEqual(llm_on.last_kwargs["screenshot_path"], raw_png.with_name("step_02_som.jpg"))

            llm_off = _SpyVisionLLM(LLMDecision(action="TAP", target_index=0, reasoning="ok"), enable_vision=True)
            agent_off = HarmonyMobileJevAgent(driver=_DummyDriver(), llm_client=llm_off, brain="llm")
            with patch.dict(os.environ, {"HMJEV_SOM_VISION": "0"}, clear=False):
                decide_with_llm(
                    agent_off,
                    mode="goal",
                    goal="点击确定",
                    screen=scr,
                    steps=[],
                    installed_apps=None,
                    shot_path=str(raw_png),
                )
            self.assertEqual(llm_off.last_kwargs["screenshot_path"], raw_png)

    # ------------------------------------------------------------------
    # WP2: Normalized 0..1000 tap_xy Protocol
    # ------------------------------------------------------------------
    def test_denormalize_and_schema_validation_for_normalized_tap_xy(self) -> None:
        self.assertEqual(denormalize_tap_xy((500, 500), 1260, 2720), (630, 1360))

        ok = validate_and_sanitize_decision(
            {"action": "TAP", "tap_xy": [500, 500], "reasoning": "center"},
            mode="goal",
            role="executor",
            has_plan=False,
            allow_tap_xy=True,
            normalized_tap_xy=True,
        )
        self.assertEqual(ok["tap_xy"], (500, 500))
        self.assertTrue(ok["tap_xy_normalized"])

        for bad_xy in ([1001, 500], [-1, 200]):
            with self.assertRaises(OutputValidationError):
                validate_and_sanitize_decision(
                    {"action": "TAP", "tap_xy": bad_xy, "reasoning": "oob"},
                    mode="goal",
                    allow_tap_xy=True,
                    normalized_tap_xy=True,
                )
            with self.assertRaises(OutputValidationError):
                validate_and_sanitize_manager_response(
                    {"action": "TAP", "tap_xy": bad_xy, "reasoning": "oob"},
                    allow_tap_xy=True,
                    normalized_tap_xy=True,
                )

    def test_vision_decide_flags_normalized_and_mock_abs_not_double_converted(self) -> None:
        scr = _sample_screen([_el(0, "Button", "确定", Bounds(100, 200, 400, 300), clickable=True)])
        with tempfile.TemporaryDirectory() as tmpdir:
            shot = Path(tmpdir) / "shot.png"
            Image.new("RGB", (1260, 2720), color=(250, 250, 250)).save(shot)

            client = GenerativeLLMClient(
                provider="openai", api_key="sk-test", model="gpt-vis", enable_vision=True
            )
            seen_prompts: list[str] = []

            def fake_post(url: str, payload: dict[str, Any], headers: dict[str, str]):
                del url, headers
                user_msg = payload["messages"][1]["content"]
                text_parts = [p["text"] for p in user_msg if isinstance(p, dict) and p.get("type") == "text"]
                seen_prompts.append("\n".join(text_parts))
                return (
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": '{"action":"TAP","tap_xy":[500,500],"reasoning":"center icon","handoff":"jev"}'
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                    },
                    {},
                )

            with patch.object(client, "_post_json", side_effect=fake_post):
                dec = client.decide(
                    mode="goal",
                    goal="点击中心图标",
                    screen_state=scr.to_prompt_state(),
                    recent_actions=[],
                    screenshot_path=shot,
                )
            self.assertTrue(dec.tap_xy_normalized)
            self.assertEqual(dec.tap_xy, (500, 500))
            self.assertTrue(any("[Vision-SoM]" in p for p in seen_prompts))

            agent_vis = HarmonyMobileJevAgent(driver=_DummyDriver(), llm_client=client, brain="llm")
            with patch.object(client, "_post_json", side_effect=fake_post):
                action_vis, dec_vis = decide_with_llm(
                    agent_vis,
                    mode="goal",
                    goal="点击中心图标",
                    screen=scr,
                    steps=[],
                    installed_apps=None,
                    shot_path=str(shot),
                )
            self.assertEqual(action_vis.tap_xy, (630, 1360))
            self.assertEqual(dec_vis.tap_xy, (630, 1360))
            self.assertFalse(dec_vis.tap_xy_normalized)

        # Mock absolute pixels (tap_xy_normalized=False) must NOT be scaled
        llm_abs = _SpyVisionLLM(
            LLMDecision(action="TAP", tap_xy=(600, 1200), tap_xy_normalized=False, reasoning="abs"),
            enable_vision=False,
        )
        agent_abs = HarmonyMobileJevAgent(driver=_DummyDriver(), llm_client=llm_abs, brain="llm")
        action_abs, _ = decide_with_llm(
            agent_abs,
            mode="goal",
            goal="点击",
            screen=scr,
            steps=[],
            installed_apps=None,
            shot_path=None,
        )
        self.assertEqual(action_abs.tap_xy, (600, 1200))

    # ------------------------------------------------------------------
    # WP3: Freshness Caching & Multi-#FOREGROUND Mission Parsing
    # ------------------------------------------------------------------
    def test_hmdriver2_cache_skips_redundant_dumps_and_handles_multi_foreground(self) -> None:
        aa_multi = (
            "Mission ID #1\n  bundle name [com.huawei.shell_assistant]\n  main name [Main]\n  state #FOREGROUND\n"
            "Mission ID #2\n  bundle name [com.xunmeng.pinduoduo.hos]\n  main name [EntryAbility]\n  state #FOREGROUND\n"
        )
        aa_other = (
            "Mission ID #9\n  bundle name [com.huawei.hmos.settings]\n  main name [MainAbility]\n  state #FOREGROUND\n"
        )
        self.assertEqual(
            [b for b, _ in parse_all_foreground_missions_from_aa_dump(aa_multi)],
            ["com.huawei.shell_assistant", "com.xunmeng.pinduoduo.hos"],
        )

        class _FakeHm:
            def __init__(self) -> None:
                self.shell_calls: list[str] = []
                self.dump_calls = 0
                self.aa_text = aa_multi

            def current_app(self) -> tuple[str, str]:
                return ("com.xunmeng.pinduoduo.hos", "EntryAbility")

            def shell(self, cmd: str) -> str:
                self.shell_calls.append(cmd)
                if "aa dump -l" in cmd:
                    return self.aa_text
                return ""

            def dump_hierarchy(self) -> dict[str, Any]:
                self.dump_calls += 1
                return {
                    "attributes": {"type": "root", "bounds": "[0,0][1260,2720]"},
                    "children": [
                        {
                            "attributes": {
                                "type": "Button",
                                "text": "确定",
                                "clickable": True,
                                "bounds": "[100,200][400,300]",
                            },
                            "children": [],
                        }
                    ],
                }

            def click(self, x: int, y: int) -> None:
                del x, y

        fake = _FakeHm()
        adapter = HmDriver2Adapter(driver_instance=fake)
        fg_b, fg_a, _ = adapter.observe_snapshot()
        self.assertEqual((fg_b, fg_a), ("com.xunmeng.pinduoduo.hos", "EntryAbility"))

        scr = _sample_screen(
            [_el(0, "Button", "确定", Bounds(100, 200, 400, 300), clickable=True)],
            bundle="com.xunmeng.pinduoduo.hos",
        )
        executor = ActionExecutor(adapter, default_step_delay_sec=0.0)
        shell_before = len(fake.shell_calls)
        dump_before = fake.dump_calls
        ok, _, err = executor.execute(AgentAction(action=ActionType.TAP, target_index=0), scr, decide_ms=350.0)
        self.assertTrue(ok, err)
        self.assertEqual(len(fake.shell_calls), shell_before)
        self.assertEqual(fake.dump_calls, dump_before)
        self.assertIn("foreground_ms", executor.last_timing_ms)
        self.assertIn("fresh_dump_ms", executor.last_timing_ms)
        self.assertIn("tap_ms", executor.last_timing_ms)

        # After tap(), cache is invalidated; multi-#FOREGROUND still reports in-foreground without dump_layout
        self.assertIsNone(adapter.get_cached_foreground_app())
        dump_before_2 = fake.dump_calls
        self.assertEqual(
            adapter.is_bundle_in_foreground("com.xunmeng.pinduoduo.hos"),
            (True, "com.xunmeng.pinduoduo.hos"),
        )
        self.assertEqual(fake.dump_calls, dump_before_2)

        # True foreground change still returns stale_screen
        fake.aa_text = aa_other
        adapter._invalidate_observation_cache()
        ok_stale, _, err_stale = executor.execute(
            AgentAction(action=ActionType.TAP, target_index=0), scr, decide_ms=350.0
        )
        self.assertFalse(ok_stale)
        self.assertIn("stale_screen", err_stale or "")

    # ------------------------------------------------------------------
    # WP4: Escalation, Note Cleanup, Bottom Nav, Coord Cooldown, Help Link
    # ------------------------------------------------------------------
    def test_low_conf_escalation_thresholds_and_env_override(self) -> None:
        els = [
            _el(0, "Button", "", Bounds(100, 100, 200, 200), clickable=True),
            _el(1, "Button", "领券中心", Bounds(300, 100, 500, 200), clickable=True),
        ]
        scr = _sample_screen(els)
        ctx = AuditStepCtx(
            agent=HarmonyMobileJevAgent(
                driver=_DummyDriver(),
                jev_client=MockJevClient(),
                llm_client=_SpyVisionLLM(LLMDecision(action="BACK", reasoning="ok")),
                brain="hybrid",
            ),
            goal="test",
            audit_focus="",
            screen=scr,
            steps=[],
            memory=WorkingMemory(),
            lease=SystemTwoLease(),
            unchanged_streak=0,
            step_num=1,
            shot_path=None,
            add_finding=lambda f, k: None,
        )
        reason_unnamed, vis_unnamed = _resolve_hybrid_escalation(
            ctx, _JevRawPick(raw_act="TAP", conf=0.21, target_idx=0)
        )
        self.assertIn("low_conf_unnamed", reason_unnamed)
        self.assertTrue(vis_unnamed)

        reason_low, vis_low = _resolve_hybrid_escalation(
            ctx, _JevRawPick(raw_act="TAP", conf=0.12, target_idx=1)
        )
        self.assertIn("low_conf", reason_low)
        self.assertTrue(vis_low)

        # Meaningful Chinese target at conf=0.24 stays on Jev
        self.assertEqual(
            _resolve_hybrid_escalation(ctx, _JevRawPick(raw_act="TAP", conf=0.24, target_idx=1)),
            ("", False),
        )

        with patch.dict(os.environ, {"HMJEV_AUDIT_JEV_MIN_CONF": "0.30"}, clear=False):
            reason_env, vis_env = _resolve_hybrid_escalation(
                ctx, _JevRawPick(raw_act="TAP", conf=0.24, target_idx=1)
            )
            self.assertIn("low_conf", reason_env)
            self.assertTrue(vis_env)

    def test_action_note_compacts_long_scenario_hint_and_preserves_done_answer(self) -> None:
        scr = _sample_screen([_el(0, "Button", "确定", Bounds(100, 200, 400, 300), clickable=True)])
        long_hint = "[Scenario clipboard-leak ... very long prompt ... Escalation reason: visual_fallback]"
        llm = _SpyVisionLLM(LLMDecision(action="TAP", target_index=0, reasoning="退出相机页"), enable_vision=False)
        agent = HarmonyMobileJevAgent(driver=_DummyDriver(), llm_client=llm, brain="llm")
        action, _ = decide_with_llm(
            agent,
            mode="audit",
            goal="审计",
            screen=scr,
            steps=[],
            installed_apps=None,
            shot_path=None,
            hybrid_hint=long_hint,
        )
        self.assertEqual(action.note, "退出相机页 [visual_fallback]")

        long_answer = "已完成全部检查：" + ("证据" * 80)
        llm_done = _SpyVisionLLM(LLMDecision(action="DONE", reasoning=long_answer), enable_vision=False)
        agent_done = HarmonyMobileJevAgent(driver=_DummyDriver(), llm_client=llm_done, brain="llm")
        action_done, _ = decide_with_llm(
            agent_done,
            mode="audit",
            goal="审计",
            screen=scr,
            steps=[],
            installed_apps=None,
            shot_path=None,
        )
        self.assertEqual(action_done.note, long_answer)

    def test_bottom_nav_item_rejects_photo_grid_and_keeps_real_nav_bars(self) -> None:
        # 4x2 photo grid at bottom
        grid_els: list[UIElement] = []
        idx = 0
        for row_top, row_bot in ((2380, 2560), (2570, 2710)):
            for col in range(4):
                x1 = col * 315
                grid_els.append(
                    _el(idx, "Column", f"item_{idx}", Bounds(x1, row_top, x1 + 310, row_bot), clickable=True)
                )
                idx += 1
        grid_scr = _sample_screen(grid_els)
        self.assertTrue(all(not _is_bottom_nav_item(grid_scr, el) for el in grid_els))

        # 4 labeled bottom tabs
        labeled_tabs = [
            _el(i, "Flex", lbl, Bounds(i * 315, 2550, (i + 1) * 315 - 5, 2710), clickable=True)
            for i, lbl in enumerate(("首页", "分类", "购物车", "我的"))
        ]
        tab_scr = _sample_screen(labeled_tabs)
        self.assertTrue(all(_is_bottom_nav_item(tab_scr, el) for el in labeled_tabs))

        # 3 pure-icon bottom tabs
        icon_tabs = [
            _el(i, "Button", "", Bounds(i * 420, 2550, (i + 1) * 420 - 5, 2710), clickable=True)
            for i in range(3)
        ]
        icon_scr = _sample_screen(icon_tabs)
        self.assertTrue(all(_is_bottom_nav_item(icon_scr, el) for el in icon_tabs))

    def test_coord_bucket_cooldown_and_privacy_help_link_filter(self) -> None:
        headers = [
            _el(0, "Text", "对准商品", Bounds(40, 100, 300, 180)),
            _el(1, "Button", "我的相册", Bounds(40, 200, 300, 280), clickable=True),
            _el(2, "Button", "最近搜索", Bounds(320, 200, 580, 280), clickable=True),
            _el(3, "Button", "历史浏览", Bounds(600, 200, 860, 280), clickable=True),
        ]
        el_a = _el(4, "Column", "imageGridItem", Bounds(960, 2480, 1240, 2660), clickable=True, element_id="imageGridItem")
        el_b = _el(4, "Column", "ImageGridItem_Column_3", Bounds(960, 2480, 1240, 2660), clickable=True, element_id="ImageGridItem_Column_3")
        scr_a = _sample_screen(headers + [el_a], bundle="com.xunmeng.pinduoduo.hos")
        scr_b = _sample_screen(headers + [el_b], bundle="com.xunmeng.pinduoduo.hos")
        tracker = AuditCoverageTracker(target_bundle="com.xunmeng.pinduoduo.hos")
        tracker.observe_screen(scr_a)
        tracker.record_step(
            step=1,
            owner="jev",
            screen=scr_a,
            action=AgentAction(action=ActionType.TAP, target_index=4),
            executed=True,
        )
        # Noop on same screen cools coordinate bucket even when element_id/text renames
        eff = tracker.observe_screen(scr_a)
        self.assertEqual(eff, "noop")
        self.assertIn(4, tracker.excluded_indices(scr_b))

        # Progress on same page clears cooled coordinate buckets
        scr_prog = NormalizedScreen(
            elements=headers + [el_a, _el(5, "Button", "新弹层按钮", Bounds(100, 1200, 400, 1300), clickable=True)],
            fingerprint="fp_prog",
            foreground_bundle="com.xunmeng.pinduoduo.hos",
            foreground_ability="EntryAbility",
            screen_width=1260,
            screen_height=2720,
        )
        tracker.record_step(
            step=2,
            owner="jev",
            screen=scr_a,
            action=AgentAction(action=ActionType.TAP, target_index=1),
            executed=True,
        )
        eff_prog = tracker.observe_screen(scr_prog)
        self.assertEqual(eff_prog, "progress")
        self.assertNotIn(4, tracker.excluded_indices(scr_b))

        # Contextual privacy help link excluded while normal button stays allowed
        help_el = _el(
            1,
            "Text",
            "应用仅可访问您选定的图片和视频, 无法访问图库其他内容。进一步了解",
            Bounds(40, 2200, 1200, 2320),
            clickable=True,
        )
        normal_el = _el(2, "Button", "我的相册", Bounds(40, 1900, 300, 2000), clickable=True)
        self.assertTrue(_is_destructive_element(help_el))
        self.assertFalse(_is_destructive_element(normal_el))

    # ------------------------------------------------------------------
    # WP5: Transparent Audit Termination Summary (Console & HTML)
    # ------------------------------------------------------------------
    def test_console_and_html_summary_distinguish_completed_vs_stopped(self) -> None:
        for reason, expected in (
            ("audit_completed", "Audit completed:"),
            ("clipboard_bait_observed", "Audit completed (clipboard_bait_observed):"),
            ("max_steps_reached", "Audit stopped (max_steps_reached):"),
            ("time_budget_reached", "Audit stopped (time_budget_reached):"),
            ("coverage_exhausted", "Audit stopped (coverage_exhausted):"),
            ("exited_to_launcher", "Audit stopped (exited_to_launcher):"),
        ):
            buf = io.StringIO()
            printer = MobilerunConsole(stream=buf)
            res = RunResult(
                mode="audit",
                goal="test",
                success=True,
                stop_reason=reason,
                findings=[
                    ComplianceFinding(
                        step=1,
                        category="TEST",
                        severity="LOW",
                        probability=0.9,
                        evidence="ev",
                        rule_ref="ref",
                    )
                ],
            )
            printer.print_summary(res)
            self.assertIn(expected, buf.getvalue())

            html_out = _render_html_report(res)
            if reason in {"audit_completed", "clipboard_bait_observed"}:
                self.assertIn("badge completed", html_out)
            else:
                self.assertIn("badge stopped", html_out)

    def test_checked_radio_dedup_and_already_selected_jev_guidance(self) -> None:
        from harmony_mobile_jev.cognition.criteria_ranking import build_jev_candidates
        from harmony_mobile_jev.cognition.jev_prompts import build_jev_target_instructions
        from harmony_mobile_jev.runtime.audit_jev import _build_audit_questions

        allow = _el(8, "Flex", "允许", Bounds(40, 2040, 1220, 2160), clickable=True)
        deny_row = _el(9, "Flex", "不允许", Bounds(40, 2170, 1220, 2290), clickable=True)
        deny_row.checked = True
        deny_radio = _el(10, "Radio", "", Bounds(1080, 2180, 1180, 2280), clickable=True)
        deny_radio.checked = True
        confirm = _el(11, "Button", "确定", Bounds(40, 2440, 1220, 2560), clickable=True)

        scr = _sample_screen([allow, deny_row, deny_radio, confirm])
        cands = build_jev_candidates(scr, goal="拒绝相机权限", compact=True)
        self.assertIn("8", cands)
        self.assertIn("9", cands)
        self.assertIn("11", cands)
        self.assertNotIn("10", cands)
        self.assertIn("[已选中]", cands["9"])

        target_hint = build_jev_target_instructions()
        self.assertIn("[已选中]", target_hint)
        self.assertIn("确定/确认", target_hint)

        qs = _build_audit_questions("拒绝相机权限", cands, scr, allow_delegate=False, repeat_hint="")
        target_q_instr = qs["target"]["instructions"]
        self.assertIn("[已选中]", target_q_instr)
        self.assertIn("确定/确认", target_q_instr)


if __name__ == "__main__":
    unittest.main()
