"""Validated action execution bridge between cognitive decisions and HarmonyDriver."""

from __future__ import annotations

import re
import time

from ..core.models import ActionType, AgentAction, NormalizedScreen, UIElement
from .drivers.base import HarmonyDriver


def find_tap_conflict(
    screen: NormalizedScreen,
    target: UIElement,
    x: int,
    y: int,
) -> UIElement | None:
    """Return a smaller semantic actionable element covering (x, y), if any.

    Guards against tapping a large/composite target whose center actually lands on
    an overlaid or nested control (sticky bar, modal sheet, inner button).
    """
    target_area = max(1, target.bounds.area)
    conflict: UIElement | None = None
    for other in screen.elements:
        if other.index == target.index or not other.enabled:
            continue
        if not (other.clickable or other.editable):
            continue
        cross_upper_window = bool(
            other.window_id
            and target.window_id
            and other.window_id != target.window_id
            and other.index > target.index
        )
        if not cross_upper_window and other.bounds.area >= int(target_area * 0.75):
            continue
        if not (
            other.bounds.left <= x <= other.bounds.right
            and other.bounds.top <= y <= other.bounds.bottom
        ):
            continue
        if not (str(other.text or "").strip() or str(other.description or "").strip() or other.editable):
            continue
        if conflict is None or other.bounds.area < conflict.bounds.area:
            conflict = other
    return conflict


class ActionExecutor:
    """Validates element freshness and dispatches typed GUI actions to a HarmonyDriver."""

    def __init__(self, driver: HarmonyDriver, default_step_delay_sec: float = 0.25) -> None:
        self.driver = driver
        self.default_step_delay_sec = default_step_delay_sec

    def execute(
        self,
        action: AgentAction,
        screen: NormalizedScreen,
        *,
        active_goal_wait_sec: float | None = None,
    ) -> tuple[bool, float, str | None]:
        """Validate target freshness and execute action on the HarmonyOS device."""
        t0 = time.perf_counter()
        try:
            if action.action == ActionType.DONE:
                return True, (time.perf_counter() - t0) * 1000.0, None

            if action.action == ActionType.WAIT:
                wait_s = active_goal_wait_sec if active_goal_wait_sec is not None else self.default_step_delay_sec
                if action.text:
                    m_sec = re.search(r"(\d+(?:\.\d+)?)", str(action.text))
                    if m_sec:
                        wait_s = min(max(float(m_sec.group(1)), 0.5), 15.0)
                time.sleep(wait_s)
                return True, (time.perf_counter() - t0) * 1000.0, None

            if action.action == ActionType.OPEN_APP:
                if not action.bundle_name:
                    return False, 0.0, "OPEN_APP missing bundle_name"
                self.driver.start_app(
                    action.bundle_name, action.ability_name or "EntryAbility"
                )
                return True, (time.perf_counter() - t0) * 1000.0, None

            if action.action == ActionType.BACK:
                self.driver.press_back()
                return True, (time.perf_counter() - t0) * 1000.0, None

            if action.action == ActionType.HOME:
                self.driver.press_home()
                return True, (time.perf_counter() - t0) * 1000.0, None

            if action.action == ActionType.SCROLL_DOWN:
                cx = screen.screen_width // 2
                self.driver.swipe(
                    cx,
                    int(screen.screen_height * 0.75),
                    cx,
                    int(screen.screen_height * 0.25),
                )
                return True, (time.perf_counter() - t0) * 1000.0, None

            if action.action == ActionType.SCROLL_UP:
                cx = screen.screen_width // 2
                self.driver.swipe(
                    cx,
                    int(screen.screen_height * 0.25),
                    cx,
                    int(screen.screen_height * 0.75),
                )
                return True, (time.perf_counter() - t0) * 1000.0, None

            if action.action == ActionType.SWIPE_LEFT:
                cy = screen.screen_height // 2
                self.driver.swipe(
                    int(screen.screen_width * 0.82),
                    cy,
                    int(screen.screen_width * 0.18),
                    cy,
                )
                return True, (time.perf_counter() - t0) * 1000.0, None

            if action.action == ActionType.SWIPE_RIGHT:
                cy = screen.screen_height // 2
                self.driver.swipe(
                    int(screen.screen_width * 0.18),
                    cy,
                    int(screen.screen_width * 0.82),
                    cy,
                )
                return True, (time.perf_counter() - t0) * 1000.0, None

            if action.action == ActionType.PRESS_ENTER:
                enter_fn = getattr(self.driver, "press_enter", None)
                if not callable(enter_fn):
                    return (
                        False,
                        (time.perf_counter() - t0) * 1000.0,
                        "Driver does not implement press_enter",
                    )
                enter_fn()
                return True, (time.perf_counter() - t0) * 1000.0, None

            if action.action in {ActionType.TAP, ActionType.LONG_PRESS, ActionType.TYPE_TEXT}:
                el = None
                if action.target_index is not None:
                    el = screen.find_by_index(action.target_index)
                    if el is None:
                        return (
                            False,
                            (time.perf_counter() - t0) * 1000.0,
                            f"Stale/invalid target_index={action.target_index}",
                        )
                    if not el.enabled:
                        return (
                            False,
                            (time.perf_counter() - t0) * 1000.0,
                            f"Disabled target_index={action.target_index}",
                        )
                    cx, cy = el.bounds.center
                    conflict = find_tap_conflict(screen, el, cx, cy)
                    if conflict is not None:
                        other_label = (conflict.text or conflict.description or conflict.node_type)[:30]
                        return (
                            False,
                            (time.perf_counter() - t0) * 1000.0,
                            f"hit_test_conflict: target_index={action.target_index} center=({cx},{cy}) "
                            f"lands on [{conflict.index}] {other_label}",
                        )
                elif action.tap_xy is not None:
                    cx, cy = action.tap_xy
                    if (
                        cx < 0
                        or cy < 0
                        or cx > screen.screen_width
                        or cy > screen.screen_height
                    ):
                        return (
                            False,
                            (time.perf_counter() - t0) * 1000.0,
                            f"Out-of-bounds tap_xy=({cx}, {cy}) for {screen.screen_width}x{screen.screen_height}",
                        )
                else:
                    return False, 0.0, f"{action.action.value} missing target_index/tap_xy"

                if action.action == ActionType.TAP:
                    self.driver.tap(cx, cy)
                elif action.action == ActionType.LONG_PRESS:
                    lp_fn = getattr(self.driver, "long_press", None)
                    if not callable(lp_fn):
                        return (
                            False,
                            (time.perf_counter() - t0) * 1000.0,
                            "Driver does not implement long_press",
                        )
                    lp_fn(cx, cy)
                else:
                    # Clear pre-existing non-empty field text to prevent search-query concatenation
                    should_clear = bool(el is not None and (el.text or "").strip())
                    try:
                        self.driver.input_text(
                            cx,
                            cy,
                            action.text or "",
                            clear=should_clear,
                            submit=action.submit,
                        )
                    except TypeError:
                        try:
                            self.driver.input_text(cx, cy, action.text or "", submit=action.submit)
                        except TypeError:
                            self.driver.input_text(cx, cy, action.text or "")
                            if action.submit:
                                enter_fn = getattr(self.driver, "press_enter", None)
                                if callable(enter_fn):
                                    enter_fn()
                return True, (time.perf_counter() - t0) * 1000.0, None

            return False, 0.0, f"Unsupported action: {action.action}"
        except Exception as exc:
            return False, (time.perf_counter() - t0) * 1000.0, str(exc)
