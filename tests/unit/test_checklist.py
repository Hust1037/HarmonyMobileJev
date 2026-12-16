"""Unit tests for the closed checklist rule engine and Manager checklist merging."""

from __future__ import annotations

import unittest

from harmony_mobile_jev.cognition.checklist import (
    append_observed_texts,
    apply_manager_checklist_update,
    checklist_items_payload,
    format_checklist_for_prompt,
    should_block_mismatch,
    tick_due_items,
    try_build_simple_checklist,
    validate_tick_rule,
)
from harmony_mobile_jev.cognition.llm_client import LLMDecision
from harmony_mobile_jev.cognition.output_schema import (
    OutputValidationError,
    build_manager_tool,
    validate_and_sanitize_manager_response,
)
from harmony_mobile_jev.cognition.planner import PlanStep, StepKind
from harmony_mobile_jev.core.models import (
    ActionType,
    AgentAction,
    Bounds,
    NormalizedScreen,
    StepTrace,
    UIElement,
    compute_page_signature,
)
from harmony_mobile_jev.runtime.run_state import RunState


def _el(
    index: int,
    text: str = "",
    *,
    editable: bool = False,
    clickable: bool = True,
    checked: bool = False,
    selected: bool = False,
    el_id: str = "",
    top: int = 800,
) -> UIElement:
    return UIElement(
        index=index,
        node_type="TextInput" if editable else "Text",
        text=text,
        element_id=el_id,
        description="",
        bounds=Bounds(10, top, 900, top + 80),
        clickable=clickable,
        scrollable=False,
        editable=editable,
        checked=checked,
        selected=selected,
    )


def _screen(
    elements: list[UIElement],
    *,
    bundle: str = "com.huawei.hmos.settings",
    fp: str = "fp1",
    ime: bool = False,
) -> NormalizedScreen:
    return NormalizedScreen(
        elements=elements,
        fingerprint=fp,
        foreground_bundle=bundle,
        foreground_ability="MainAbility",
        screen_width=1260,
        screen_height=2720,
        ime_window_visible=ime,
    )


def _state(
    goal: str,
    *,
    installed_apps: list[str] | None = None,
    initial_bundle: str = "com.huawei.hmos.settings",
) -> RunState:
    return RunState(
        goal=goal,
        installed_apps=list(installed_apps or ["com.huawei.hmos.settings", "com.ohos.sceneboard"]),
        initial_bundle=initial_bundle,
    )


def _item(
    item_id: int,
    intent: str,
    rule: dict | None = None,
    *,
    status: str = "in_progress",
    attempts: int = 0,
    budget: int = 4,
) -> PlanStep:
    return PlanStep(
        id=item_id,
        kind=StepKind.NAVIGATE,
        intent=intent,
        tick_rule=rule,
        status=status,
        attempts=attempts,
        step_budget=budget,
    )


class TestTextVisibleRule(unittest.TestCase):
    def test_valid_rule_ticks_only_on_non_editable_text(self) -> None:
        state = _state("打开设置进入 WLAN 页面")
        home = _screen([_el(0, "设置", clickable=False), _el(1, "更多连接")])
        rule, reason = validate_tick_rule(
            {"type": "text_visible", "text": "WLAN"},
            goal=state.goal,
            screen=home,
            state=state,
            installed_apps=state.installed_apps,
        )
        self.assertIsNone(reason)
        self.assertEqual(rule, {"type": "text_visible", "text": "WLAN"})

        state.steps_plan = [_item(1, "进入 WLAN 页面", rule)]
        editable_only = _screen([_el(0, "WLAN", editable=True)], fp="fp2")
        self.assertEqual(tick_due_items(state, editable_only), [])
        self.assertEqual(state.steps_plan[0].status, "in_progress")

        wlan_page = _screen([_el(0, "WLAN 设置", clickable=False)], fp="fp3")
        state.step_number = 2
        ticked = tick_due_items(state, wlan_page)
        self.assertEqual(len(ticked), 1)
        self.assertEqual(ticked[0]["item_id"], 1)
        self.assertEqual(state.steps_plan[0].status, "done")
        self.assertEqual(state.steps_plan[0].ticked_at_step, 2)
        self.assertEqual(state.steps_plan[0].ticked_at_step, 2)

    def test_rule_validation_rejects_ungrounded_and_already_visible(self) -> None:
        state = _state("打开设置进入 WLAN 页面")
        home = _screen([_el(0, "设置", clickable=False)])
        rule, reason = validate_tick_rule(
            {"type": "text_visible", "text": "随便猜的词"},
            goal=state.goal,
            screen=home,
            state=state,
            installed_apps=state.installed_apps,
        )
        self.assertIsNone(rule)
        self.assertEqual(reason, "text_not_grounded")

        visible_home = _screen([_el(0, "WLAN", clickable=False)])
        rule, reason = validate_tick_rule(
            {"type": "text_visible", "text": "WLAN"},
            goal=state.goal,
            screen=visible_home,
            state=state,
            installed_apps=state.installed_apps,
        )
        self.assertIsNone(rule)
        self.assertEqual(reason, "already_visible_on_current_screen")

    def test_history_and_memory_are_valid_sources(self) -> None:
        state = _state("打开设置进入 WLAN 页面")
        home = _screen([_el(0, "设置", clickable=False)])
        state.observed_texts = ["历史页标题"]
        rule, reason = validate_tick_rule(
            {"type": "text_visible", "text": "历史页标题"},
            goal=state.goal,
            screen=home,
            state=state,
            installed_apps=state.installed_apps,
        )
        self.assertEqual(rule, {"type": "text_visible", "text": "历史页标题"})
        self.assertIsNone(reason)

        state.memory.update(["来自记忆的按钮"])
        rule, reason = validate_tick_rule(
            {"type": "text_visible", "text": "来自记忆的按钮"},
            goal=state.goal,
            screen=home,
            state=state,
            installed_apps=state.installed_apps,
        )
        self.assertEqual(rule, {"type": "text_visible", "text": "来自记忆的按钮"})

    def test_observed_texts_appended_after_evaluation(self) -> None:
        state = _state("打开设置进入 WLAN 页面")
        screen = _screen([_el(0, "仅当前屏有")])
        self.assertEqual(state.observed_texts, [])
        append_observed_texts(state, screen)
        self.assertIn("仅当前屏有", state.observed_texts)


class TestStateFlagAndInputRules(unittest.TestCase):
    def test_state_flag_current_screen_source_and_already_true_rejection(self) -> None:
        state = _state("打开设置并开启个性化推荐")
        off_screen = _screen([_el(0, "个性化推荐", checked=False)])
        rule, reason = validate_tick_rule(
            {"type": "state_flag", "text": "个性化推荐", "flag": "checked"},
            goal=state.goal,
            screen=off_screen,
            state=state,
            installed_apps=state.installed_apps,
        )
        self.assertEqual(rule, {"type": "state_flag", "text": "个性化推荐", "flag": "checked"})
        self.assertIsNone(reason)

        on_screen = _screen([_el(0, "个性化推荐", checked=True)], fp="fp2")
        rule2, reason2 = validate_tick_rule(
            {"type": "state_flag", "text": "个性化推荐", "flag": "checked"},
            goal=state.goal,
            screen=on_screen,
            state=state,
            installed_apps=state.installed_apps,
        )
        self.assertIsNone(rule2)
        self.assertEqual(reason2, "flag_already_true")

        # Not present on current screen yet -> allowed
        other = _screen([_el(0, "设置", clickable=False)], fp="fp3")
        rule3, reason3 = validate_tick_rule(
            {"type": "state_flag", "text": "个性化推荐", "flag": "checked"},
            goal=state.goal,
            screen=other,
            state=state,
            installed_apps=state.installed_apps,
        )
        self.assertEqual(rule3, {"type": "state_flag", "text": "个性化推荐", "flag": "checked"})

        state.steps_plan = [_item(1, "打开个性化推荐", rule3)]
        state.step_number = 2
        ticked = tick_due_items(state, on_screen)
        self.assertEqual(len(ticked), 1)
        self.assertEqual(ticked[0]["rule_type"], "state_flag")

    def test_state_flag_selected_and_invalid_flag(self) -> None:
        state = _state("勾选协议")
        screen = _screen([_el(0, "已选标签", selected=False)])
        rule, reason = validate_tick_rule(
            {"type": "state_flag", "text": "已选标签", "flag": "selected"},
            goal=state.goal,
            screen=screen,
            state=state,
            installed_apps=state.installed_apps,
        )
        self.assertIsNone(reason)
        self.assertEqual(rule, {"type": "state_flag", "text": "已选标签", "flag": "selected"})
        bad, bad_reason = validate_tick_rule(
            {"type": "state_flag", "text": "已选标签", "flag": "checked"},
            goal=state.goal,
            screen=_screen([_el(0, "已选标签", selected=False)]),
            state=state,
            installed_apps=state.installed_apps,
        )
        self.assertEqual(bad, {"type": "state_flag", "text": "已选标签", "flag": "checked"})
        self.assertIsNone(bad_reason)
        invalid, invalid_reason = validate_tick_rule(
            {"type": "state_flag", "text": "已选标签", "flag": "weird"},
            goal=state.goal,
            screen=screen,
            state=state,
            installed_apps=state.installed_apps,
        )
        self.assertIsNone(invalid)
        self.assertEqual(invalid_reason, "invalid_flag")

    def test_input_filled_ticks_from_typing_only_after_activation(self) -> None:
        state = _state("搜索瑞幸咖啡")
        home = _screen([_el(0, "搜索", editable=True)])
        rule, reason = validate_tick_rule(
            {"type": "input_filled", "text": "瑞幸咖啡"},
            goal=state.goal,
            screen=home,
            state=state,
            installed_apps=state.installed_apps,
        )
        self.assertEqual(rule, {"type": "input_filled", "text": "瑞幸咖啡"})
        self.assertIsNone(reason)

        item = _item(1, "输入瑞幸咖啡", rule)
        item.activated_at_step = 2
        state.steps_plan = [item]
        # Typed before activation -> must NOT tick
        state.steps.append(
            StepTrace(
                step=1,
                timestamp="t",
                screen_fingerprint="fp1",
                foreground_bundle="com.a",
                element_count=1,
                action=AgentAction(action=ActionType.TYPE_TEXT, text="瑞幸咖啡"),
                executed=True,
                observe_ms=1.0,
                decide_ms=1.0,
                execute_ms=1.0,
            )
        )
        empty_field = _screen([_el(0, "搜索", editable=True)], fp="fp2")
        self.assertEqual(tick_due_items(state, empty_field), [])

        # Typed after activation -> ticks
        state.steps.append(
            StepTrace(
                step=3,
                timestamp="t",
                screen_fingerprint="fp2",
                foreground_bundle="com.a",
                element_count=1,
                action=AgentAction(action=ActionType.TYPE_TEXT, text="瑞幸咖啡"),
                executed=True,
                observe_ms=1.0,
                decide_ms=1.0,
                execute_ms=1.0,
            )
        )
        ticked = tick_due_items(state, empty_field)
        self.assertEqual(len(ticked), 1)
        self.assertEqual(ticked[0]["rule_type"], "input_filled")

        # Or the editable field itself contains the literal
        state.steps_plan = [_item(2, "输入瑞幸咖啡", rule)]
        state.steps_plan[0].activated_at_step = 4
        filled = _screen([_el(0, "瑞幸咖啡", editable=True)], fp="fp3")
        self.assertEqual(len(tick_due_items(state, filled)), 1)


class TestAppVisitedAndLeftScreen(unittest.TestCase):
    def test_app_visited_validation_and_tick(self) -> None:
        state = _state("打开备忘录", initial_bundle="com.huawei.hmos.settings")
        screen = _screen([_el(0, "设置", clickable=False)])
        rule, reason = validate_tick_rule(
            {"type": "app_visited", "bundle": "com.huawei.hmos.notepad"},
            goal=state.goal,
            screen=screen,
            state=state,
            installed_apps=state.installed_apps + ["com.huawei.hmos.notepad"],
        )
        self.assertEqual(rule, {"type": "app_visited", "bundle": "com.huawei.hmos.notepad"})
        self.assertIsNone(reason)

        bad, bad_reason = validate_tick_rule(
            {"type": "app_visited", "bundle": "com.unknown.app"},
            goal=state.goal,
            screen=screen,
            state=state,
            installed_apps=state.installed_apps,
        )
        self.assertIsNone(bad)
        self.assertEqual(bad_reason, "bundle_not_installed")

        initial, initial_reason = validate_tick_rule(
            {"type": "app_visited", "bundle": "com.huawei.hmos.settings"},
            goal=state.goal,
            screen=screen,
            state=state,
            installed_apps=state.installed_apps,
        )
        self.assertIsNone(initial)
        self.assertEqual(initial_reason, "initial_bundle")

        state.steps_plan = [_item(1, "打开备忘录", rule)]
        notepad = _screen([], bundle="com.huawei.hmos.notepad", fp="fp9")
        ticked = tick_due_items(state, notepad)
        self.assertEqual(len(ticked), 1)

    def test_left_screen_ignores_ime_and_unactivated_items(self) -> None:
        state = _state("关闭弹窗")
        page_a = _screen([_el(0, "弹窗标题", clickable=False), _el(1, "确认")], fp="fpA")
        rule, reason = validate_tick_rule(
            {"type": "left_screen"},
            goal=state.goal,
            screen=page_a,
            state=state,
            installed_apps=state.installed_apps,
        )
        self.assertEqual(rule, {"type": "left_screen"})
        self.assertIsNone(reason)

        pending = _item(1, "关闭弹窗", rule, status="pending")
        state.steps_plan = [pending]
        self.assertEqual(tick_due_items(state, _screen([_el(0, "别的页")], fp="fpB")), [])

        active = _item(2, "关闭弹窗", rule, status="in_progress")
        active.tick_baseline_fp = page_a.fingerprint
        active.tick_baseline_sig = compute_page_signature(page_a)
        state.steps_plan = [active]

        # Same structure + keyboard visible -> not left
        same_with_ime = _screen(
            [_el(0, "弹窗标题", clickable=False), _el(1, "确认")], fp="fpA", ime=True
        )
        self.assertEqual(tick_due_items(state, same_with_ime), [])
        # Keyboard only (same page signature computed on elements) -> not left even if fp changes
        keyboard_screen = _screen(
            [
                _el(0, "弹窗标题", clickable=False),
                _el(1, "确认"),
                _el(2, "keyboard_key", editable=False, clickable=True, top=1600),
            ],
            fp="fpA_ime",
            ime=True,
        )
        self.assertEqual(tick_due_items(state, keyboard_screen), [])
        # Actually left the page (different structure)
        page_b = _screen([_el(0, "列表项一"), _el(1, "列表项二")], fp="fpB")
        ticked = tick_due_items(state, page_b)
        self.assertEqual(len(ticked), 1)
        self.assertEqual(ticked[0]["rule_type"], "left_screen")


class TestSimpleChecklistBuilder(unittest.TestCase):
    def test_builds_single_item_for_pure_navigation_goal(self) -> None:
        screen = _screen([_el(0, "设置", clickable=False), _el(1, "更多连接")])
        built = try_build_simple_checklist(
            "打开设置进入 蓝牙 页面",
            screen=screen,
            installed_apps=["com.huawei.hmos.settings"],
            initial_bundle="com.huawei.hmos.settings",
            target_bundle="com.huawei.hmos.settings",
        )
        self.assertIsNotNone(built)
        assert built is not None
        self.assertEqual(len(built), 1)
        self.assertEqual(built[0].tick_rule, {"type": "text_visible", "text": "蓝牙"})
        self.assertEqual(built[0].step_budget, 4)

    def test_declines_operation_verbs_search_and_visible_literal(self) -> None:
        screen = _screen([_el(0, "设置", clickable=False), _el(1, "更多连接")])
        for goal in (
            "打开美团搜索",
            "打开设置进入 WLAN 并打开开关",
            "打开设置进入 蓝牙 页面并查看开关",
            "打开设置进入 WLAN 页面，然后输入名称",
        ):
            built = try_build_simple_checklist(
                goal,
                screen=screen,
                installed_apps=["com.huawei.hmos.settings"],
                initial_bundle="com.huawei.hmos.settings",
                target_bundle="com.huawei.hmos.settings",
            )
            self.assertIsNone(built, f"goal should be declined: {goal}")

        # Literal already visible on the initial screen -> declined
        visible_screen = _screen([_el(0, "设置", clickable=False), _el(1, "蓝牙")])
        self.assertIsNone(
            try_build_simple_checklist(
                "打开设置进入 蓝牙 页面",
                screen=visible_screen,
                installed_apps=["com.huawei.hmos.settings"],
                initial_bundle="com.huawei.hmos.settings",
                target_bundle="com.huawei.hmos.settings",
            )
        )
        # Not in target app yet or unknown bundle -> declined
        self.assertIsNone(
            try_build_simple_checklist(
                "打开设置进入 蓝牙 页面",
                screen=screen,
                installed_apps=["com.huawei.hmos.settings"],
                initial_bundle="com.ohos.sceneboard",
                target_bundle="com.huawei.hmos.settings",
            )
        )


class TestChecklistUpdate(unittest.TestCase):
    def _screen(self) -> NormalizedScreen:
        return _screen([_el(0, "设置", clickable=False), _el(1, "隐私", clickable=False)])

    def test_replace_then_reopen_clears_rule_and_counts_false_tick(self) -> None:
        state = _state("打开设置进入 WLAN 页面")
        done = _item(1, "进入 WLAN", {"type": "text_visible", "text": "WLAN"}, status="done")
        done.ticked_at_step = 2
        waiting = _item(2, "查看隐私", {"type": "text_visible", "text": "隐私"}, status="pending")
        state.steps_plan = [done, waiting]
        dec = LLMDecision(action="", checklist=[{"id": 2, "intent": "查看隐私", "tick_rule": None}], reopen_ids=[1])
        info = apply_manager_checklist_update(state, dec, screen=self._screen())
        self.assertEqual(info["reopened_ids"], [1])
        self.assertEqual(info["false_ticks"], 1)
        self.assertEqual(info["kept_ids"], [2])
        self.assertEqual(info["dropped_ids"], [])
        by_id = {it.id: it for it in state.steps_plan}
        self.assertEqual(set(by_id), {1, 2})
        self.assertEqual(by_id[1].status, "pending")
        self.assertIsNone(by_id[1].tick_rule)
        self.assertEqual(by_id[1].step_budget, 2)

    def test_missing_checklist_only_reopens_and_keeps_unfinished(self) -> None:
        state = _state("打开设置进入 WLAN 页面")
        done = _item(1, "进入 WLAN", {"type": "text_visible", "text": "WLAN"}, status="done")
        done.ticked_at_step = 1
        waiting = _item(2, "查看隐私", {"type": "text_visible", "text": "隐私"}, status="in_progress")
        state.steps_plan = [done, waiting]
        dec = LLMDecision(action="", reopen_ids=[1])
        info = apply_manager_checklist_update(state, dec, screen=self._screen())
        self.assertEqual(info["reopened_ids"], [1])
        self.assertEqual(info["false_ticks"], 1)
        self.assertEqual(info["dropped_ids"], [])
        statuses = {it.id: it.status for it in state.steps_plan}
        self.assertEqual(statuses[1], "pending")
        self.assertEqual(statuses[2], "in_progress")
        by_id = {it.id: it for it in state.steps_plan}
        self.assertIsNone(by_id[1].tick_rule)
        # unfinished item keeps its rule
        self.assertEqual(by_id[2].tick_rule, {"type": "text_visible", "text": "隐私"})

    def test_empty_checklist_with_reopen_does_not_wipe_unfinished(self) -> None:
        state = _state("打开设置进入 WLAN 页面")
        done = _item(1, "进入 WLAN", {"type": "text_visible", "text": "WLAN"}, status="done")
        waiting = _item(2, "查看隐私", None, status="in_progress")
        state.steps_plan = [done, waiting]
        dec = LLMDecision(action="", checklist=[], reopen_ids=[1])
        info = apply_manager_checklist_update(state, dec, screen=self._screen())
        self.assertEqual(info["dropped_ids"], [])
        self.assertEqual(info["reopened_ids"], [1])
        ids = [it.id for it in state.steps_plan]
        self.assertIn(2, ids)
        self.assertIn(1, ids)

    def test_empty_checklist_without_reopen_drops_unfinished(self) -> None:
        state = _state("打开设置进入 WLAN 页面")
        waiting = _item(2, "查看隐私", None, status="in_progress")
        state.steps_plan = [waiting]
        dec = LLMDecision(action="", checklist=[])
        info = apply_manager_checklist_update(state, dec, screen=self._screen())
        self.assertEqual(info["dropped_ids"], [2])
        self.assertIn(2, state.item_dropped_ids)
        self.assertEqual(state.steps_plan[0].status, "skipped")

    def test_reopen_via_checklist_entry_with_new_rule(self) -> None:
        state = _state("打开设置进入 WLAN 页面")
        done = _item(1, "进入 WLAN", {"type": "text_visible", "text": "WLAN"}, status="done")
        done.ticked_at_step = 1
        state.steps_plan = [done]
        dec = LLMDecision(
            action="",
            checklist=[{"id": 1, "intent": "进入 WLAN 页面", "tick_rule": {"type": "text_visible", "text": "WLAN"}}],
        )
        info = apply_manager_checklist_update(state, dec, screen=self._screen())
        self.assertEqual(info["reopened_ids"], [1])
        self.assertEqual(info["false_ticks"], 1)
        self.assertEqual(info["added_ids"], [])
        item = state.steps_plan[0]
        self.assertEqual(item.status, "pending")
        self.assertEqual(item.intent, "进入 WLAN 页面")
        self.assertEqual(item.tick_rule, {"type": "text_visible", "text": "WLAN"})

    def test_kept_item_preserves_attempts_and_changed_intent_resets(self) -> None:
        state = _state("打开设置进入 WLAN 页面")
        kept = _item(1, "进入 WLAN", {"type": "text_visible", "text": "WLAN"}, status="in_progress", attempts=3)
        state.steps_plan = [kept]
        dec_same = LLMDecision(
            action="",
            checklist=[{"id": 1, "intent": "进入 WLAN", "tick_rule": {"type": "text_visible", "text": "WLAN"}}],
        )
        info = apply_manager_checklist_update(state, dec_same, screen=self._screen())
        self.assertEqual(info["kept_ids"], [1])
        self.assertEqual(state.steps_plan[0].attempts, 3)

        state.item_llm_owned.add(1)
        dec_changed = LLMDecision(
            action="",
            checklist=[{"id": 1, "intent": "点击隐私入口", "tick_rule": {"type": "text_visible", "text": "隐私"}}],
        )
        apply_manager_checklist_update(state, dec_changed, screen=self._screen())
        self.assertEqual(state.steps_plan[0].attempts, 0)
        self.assertNotIn(1, state.item_llm_owned)

    def test_invalid_rule_rejected_but_item_kept_and_new_id_assigned(self) -> None:
        state = _state("打开设置进入 WLAN 页面")
        dec = LLMDecision(action="", checklist=[{"intent": "进入未知页", "tick_rule": {"type": "text_visible", "text": "不存在词"}}])
        info = apply_manager_checklist_update(state, dec, screen=self._screen())
        self.assertEqual(len(state.steps_plan), 1)
        self.assertIsNone(state.steps_plan[0].tick_rule)
        self.assertEqual(state.steps_plan[0].step_budget, 2)
        self.assertEqual(info["rejected"][0][1], "text_not_grounded")

    def test_prompt_format_and_payload_skip_skipped(self) -> None:
        items = [
            _item(1, "已完成的里程碑", {"type": "text_visible", "text": "WLAN"}, status="done"),
            _item(2, "当前条目", {"type": "state_flag", "text": "个性化推荐", "flag": "checked"}, status="in_progress"),
            _item(3, "被删条目", None, status="skipped"),
        ]
        text = format_checklist_for_prompt(items)
        self.assertIn("[x] #1 已完成的里程碑", text)
        self.assertIn('[ ] #2 当前条目 (rule: state_flag("个性化推荐", checked)) <active>', text)
        self.assertNotIn("#3", text)
        payload = checklist_items_payload(items)
        self.assertEqual([p["id"] for p in payload], [1, 2])


class TestMismatchGuard(unittest.TestCase):
    def test_blocks_unrelated_choice_when_matching_candidate_exists(self) -> None:
        item = _item(1, "进入搜索结果", {"type": "text_visible", "text": "瑞幸咖啡"})
        screen = _screen(
            [
                _el(0, "瑞幸咖啡 门店", clickable=True),
                _el(1, "我的", clickable=True),
            ]
        )
        dec_ok = LLMDecision(action="TAP", target_index=0)
        self.assertIsNone(should_block_mismatch(item, dec_ok, screen))
        dec_bad = LLMDecision(action="TAP", target_index=1)
        reason = should_block_mismatch(item, dec_bad, screen)
        self.assertIsNotNone(reason)
        assert reason is not None
        self.assertIn("mismatch_blocked(chosen=#1", reason)
        self.assertIn("mismatch_blocked", reason)

    def test_exemptions_and_fallback_wordset(self) -> None:
        item = _item(1, '点击 "全季酒店" 项', {"type": "app_visited", "bundle": "com.ohos.sceneboard"})
        screen = _screen(
            [
                _el(0, "全季酒店", clickable=True),
                _el(1, "确定", clickable=True),
                _el(2, "我的", clickable=True),
                _el(3, "全季酒店", editable=True),
            ]
        )
        # chose a progress button -> allowed
        self.assertIsNone(should_block_mismatch(item, LLMDecision(action="TAP", target_index=1), screen))
        # chose an editable element -> allowed
        self.assertIsNone(should_block_mismatch(item, LLMDecision(action="TAP", target_index=3), screen))
        # unrelated choice -> blocked via quoted entity wordset
        self.assertIsNotNone(should_block_mismatch(item, LLMDecision(action="TAP", target_index=2), screen))
        # no matching candidate at all -> allowed
        no_match = _screen([_el(5, "我的", clickable=True), _el(6, "设置", clickable=True)])
        self.assertIsNone(should_block_mismatch(item, LLMDecision(action="TAP", target_index=5), no_match))
        # non-TAP action never checked
        self.assertIsNone(should_block_mismatch(item, LLMDecision(action="SCROLL_DOWN"), screen))


class TestManagerChecklistSchema(unittest.TestCase):
    def test_tool_exposes_checklist_fields_only_in_checklist_mode(self) -> None:
        base_props = build_manager_tool()["input_schema"]["properties"]
        self.assertNotIn("checklist", base_props)
        self.assertNotIn("reopen_ids", base_props)
        cl_props = build_manager_tool(checklist_mode=True)["input_schema"]["properties"]
        self.assertIn("checklist", cl_props)
        self.assertIn("reopen_ids", cl_props)
        item_props = cl_props["checklist"]["items"]["properties"]
        self.assertIn("tick_rule", item_props)
        rule_types = item_props["tick_rule"]["properties"]["type"]["enum"]
        self.assertEqual(
            rule_types,
            ["text_visible", "state_flag", "input_filled", "app_visited", "left_screen"],
        )

    def test_checklist_only_response_valid_and_preserves_missing_vs_empty(self) -> None:
        with self.assertRaises(OutputValidationError):
            validate_and_sanitize_manager_response({"reasoning": "nothing"}, checklist_mode=True)

        only_checklist = validate_and_sanitize_manager_response(
            {
                "reasoning": "plan checklist",
                "checklist": [
                    {"intent": "点击搜索框", "tick_rule": None},
                    {"intent": "进入结果页", "tick_rule": {"type": "text_visible", "text": "结果"}},
                ],
            },
            checklist_mode=True,
        )
        self.assertEqual(len(only_checklist["checklist"] or []), 2)
        self.assertEqual(only_checklist["reopen_ids"], [])
        self.assertIsNone(only_checklist["checklist"][0]["id"])

        missing = validate_and_sanitize_manager_response(
            {"reasoning": "no change", "plan": "点击设置"}, checklist_mode=True
        )
        self.assertIsNone(missing["checklist"])
        empty_with_reopen = validate_and_sanitize_manager_response(
            {"reasoning": "reopen", "checklist": [], "reopen_ids": [1]}, checklist_mode=True
        )
        self.assertEqual(empty_with_reopen["checklist"], [])
        self.assertEqual(empty_with_reopen["reopen_ids"], [1])
        reopen_only = validate_and_sanitize_manager_response(
            {"reasoning": "reopen only", "reopen_ids": [1]}, checklist_mode=True
        )
        self.assertIsNone(reopen_only["checklist"])
        self.assertEqual(reopen_only["reopen_ids"], [1])

        # Mode off ignores checklist fields and keeps the old required-field check.
        off = validate_and_sanitize_manager_response(
            {"reasoning": "x", "plan": "点击设置"}, checklist_mode=False
        )
        self.assertIsNone(off["checklist"])
        self.assertEqual(off["reopen_ids"], [])
        with self.assertRaises(OutputValidationError):
            validate_and_sanitize_manager_response(
                {"reasoning": "only checklist", "checklist": [{"intent": "a"}]},
                checklist_mode=False,
            )


if __name__ == "__main__":
    unittest.main()
