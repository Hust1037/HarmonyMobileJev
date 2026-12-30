"""Validated action execution bridge between cognitive decisions and HarmonyDriver."""

from __future__ import annotations

import os
import re
import time

from ..core.app_resolver import (
    filter_user_launchable_bundles,
    is_likely_bundle_name,
    resolve_target_app_bundle,
)
from ..core.models import ActionType, AgentAction, NormalizedScreen, UIElement
from .drivers.base import HarmonyDriver


_PUA_RE = re.compile(r"[\ue000-\uf8ff\U000f0000-\U000ffffd\U00100000-\U0010fffd]+")


def _fast_freshness_enabled() -> bool:
    raw = os.getenv("HMJEV_FAST_FRESHNESS", "").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def find_tap_conflict(
    screen: NormalizedScreen,
    target: UIElement,
    x: int,
    y: int,
    *,
    overlay_only: bool = False,
) -> UIElement | None:
    """Return a smaller semantic actionable element covering (x, y), if any.

    Guards against tapping a large/composite target whose center actually lands on
    an overlaid or nested control (sticky bar, modal sheet, inner button).
    When `overlay_only=True` (used by `LONG_PRESS`), only cross-window overlays
    block the gesture so long-pressing a container/note is not blocked by inner text/buttons.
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
        if overlay_only and not cross_upper_window:
            continue
        if not cross_upper_window and other.bounds.area >= int(target_area * 0.75):
            continue
        if not (
            other.bounds.left <= x <= other.bounds.right
            and other.bounds.top <= y <= other.bounds.bottom
        ):
            continue
        clean_txt = _PUA_RE.sub("", str(other.text or "")).strip()
        clean_desc = _PUA_RE.sub("", str(other.description or "")).strip()
        if not (clean_txt or clean_desc or other.editable):
            continue
        if conflict is None or other.bounds.area < conflict.bounds.area:
            conflict = other
    return conflict


class ActionExecutor:
    """Validates element freshness and dispatches typed GUI actions to a HarmonyDriver."""

    def __init__(self, driver: HarmonyDriver, default_step_delay_sec: float = 0.25) -> None:
        self.driver = driver
        self.default_step_delay_sec = default_step_delay_sec
        self._installed_apps_cache: list[str] | None = None
        self.last_timing_ms: dict[str, float] = {
            "foreground_ms": 0.0,
            "fresh_dump_ms": 0.0,
            "tap_ms": 0.0,
        }

    def _resolve_open_app_bundle(
        self, raw_bundle: str | None, installed_apps: list[str] | None = None
    ) -> tuple[str | None, str | None]:
        """Resolve an explicit or display-name OPEN_APP target to a runnable bundle ID."""
        raw = str(raw_bundle or "").strip()
        if not raw:
            return None, "OPEN_APP missing bundle_name"

        apps_pool: list[str] = list(installed_apps) if installed_apps else []
        if apps_pool:
            self._installed_apps_cache = apps_pool
        elif self._installed_apps_cache:
            apps_pool = list(self._installed_apps_cache)
        elif not is_likely_bundle_name(raw):
            list_fn = getattr(self.driver, "list_installed_apps", None)
            if callable(list_fn):
                try:
                    apps_pool = list(list_fn() or [])
                    if apps_pool:
                        self._installed_apps_cache = apps_pool
                except Exception:
                    apps_pool = []

        if apps_pool:
            raw_low = raw.lower()
            for cand in apps_pool:
                if cand.strip().lower() == raw_low:
                    return cand, None
            resolved = resolve_target_app_bundle(
                self.driver, raw, apps_pool, allow_device_scan=False
            )
            if not resolved:
                resolved = resolve_target_app_bundle(
                    self.driver, raw, apps_pool, allow_device_scan=True
                )
            if resolved:
                return resolved, None
            cands = filter_user_launchable_bundles(apps_pool)[:80]
            return (
                None,
                f"OPEN_APP unresolved bundle_name={raw!r}. "
                f"Installed bundles include: {', '.join(cands)}. "
                "Retry OPEN_APP with an exact bundle ID from this list "
                "(do NOT tap 搜应用/卓易通 app stores).",
            )

        if not is_likely_bundle_name(raw):
            finder = getattr(self.driver, "find_app_bundle", None)
            if callable(finder):
                try:
                    found = finder(raw)
                except Exception:
                    found = None
                if found:
                    return str(found), None
            return None, f"OPEN_APP cannot launch non-package display name {raw!r}; provide exact bundle ID."
        return raw, None

    def _verify_target_freshness(
        self,
        *,
        action: AgentAction,
        el: UIElement,
        cx: int,
        cy: int,
        screen: NormalizedScreen,
        decide_ms: float,
    ) -> str | None:
        """Verify live foreground and element position with layout-tree resolution.

        Cross-checks `get_foreground_app()` mismatches against a normalized layout dump
        so auxiliary/zero-node background missions (e.g. IM/shell hosts) do not cause
        false-positive `stale_screen` failures.
        """
        self.last_timing_ms["foreground_ms"] = 0.0
        self.last_timing_ms["fresh_dump_ms"] = 0.0
        cur_fg = ""
        fg_changed = False
        t_fg = time.perf_counter()
        if screen.foreground_bundle:
            fast_ok = _fast_freshness_enabled()
            in_fg_fn = getattr(self.driver, "is_bundle_in_foreground", None)
            cached_fn = getattr(self.driver, "get_cached_foreground_app", None)
            fg_fn = getattr(self.driver, "get_foreground_app", None)
            try:
                if fast_ok and callable(in_fg_fn):
                    in_fg, cur_fg = in_fg_fn(screen.foreground_bundle, max_cache_age_sec=2.5)
                    fg_changed = not in_fg and bool(cur_fg)
                elif fast_ok and decide_ms < 2500.0 and callable(cached_fn):
                    cached = cached_fn(max_age_sec=2.5)
                    if cached is not None:
                        cur_fg = cached[0]
                    elif callable(fg_fn):
                        cur_fg, _ = fg_fn()
                    fg_changed = bool(cur_fg and cur_fg != screen.foreground_bundle)
                elif callable(fg_fn):
                    cur_fg, _ = fg_fn()
                    fg_changed = bool(cur_fg and cur_fg != screen.foreground_bundle)
            except Exception:
                cur_fg = ""
                fg_changed = False
        self.last_timing_ms["foreground_ms"] = (time.perf_counter() - t_fg) * 1000.0
        if not fg_changed and decide_ms < 8000.0:
            return None

        dump_fn = getattr(self.driver, "dump_layout", None)
        if not callable(dump_fn):
            if fg_changed:
                return f"stale_screen: foreground changed {screen.foreground_bundle} -> {cur_fg}"
            return None

        try:
            from ..perception.ui_normalizer import DEFAULT_MAX_ELEMENTS, normalize_harmony_layout

            t_dump = time.perf_counter()
            fresh_tree = dump_fn()
            self.last_timing_ms["fresh_dump_ms"] = (time.perf_counter() - t_dump) * 1000.0
            if not isinstance(fresh_tree, dict) or not (
                fresh_tree.get("children") or fresh_tree.get("elements")
            ):
                if fg_changed:
                    return f"stale_screen: foreground changed {screen.foreground_bundle} -> {cur_fg}"
                return None

            fresh_scr = normalize_harmony_layout(
                fresh_tree,
                foreground_bundle=("" if fg_changed else screen.foreground_bundle),
                foreground_ability=screen.foreground_ability,
                max_elements=max(DEFAULT_MAX_ELEMENTS, len(screen.elements) + 20),
            )
            eff_fg = fresh_scr.foreground_bundle or cur_fg
            if screen.foreground_bundle and eff_fg and eff_fg != screen.foreground_bundle:
                return f"stale_screen: foreground changed {screen.foreground_bundle} -> {eff_fg}"

            collapsed_webview = len(screen.elements) >= 5 and len(fresh_scr.elements) <= 2
            if (
                decide_ms >= 8000.0
                and fresh_scr.elements
                and not collapsed_webview
                and fresh_scr.fingerprint != screen.fingerprint
            ):
                old_lbl = (el.text or el.description or el.hint or "").strip().lower()
                hit_match = any(
                    (fe.clickable or fe.editable)
                    and fe.enabled
                    and (
                        (
                            fe.bounds.left - 36 <= cx <= fe.bounds.right + 36
                            and fe.bounds.top - 36 <= cy <= fe.bounds.bottom + 36
                        )
                        or (old_lbl and old_lbl == (fe.text or fe.description or fe.hint or "").strip().lower())
                    )
                    for fe in fresh_scr.elements
                )
                if not hit_match:
                    return f"stale_screen: target_index={action.target_index} vanished after {int(decide_ms)}ms"
        except Exception:
            if fg_changed:
                return f"stale_screen: foreground changed {screen.foreground_bundle} -> {cur_fg}"
        return None

    def execute(
        self,
        action: AgentAction,
        screen: NormalizedScreen,
        *,
        active_goal_wait_sec: float | None = None,
        decide_ms: float = 0.0,
        installed_apps: list[str] | None = None,
    ) -> tuple[bool, float, str | None]:
        """Validate target freshness and execute action on the HarmonyOS device."""
        t0 = time.perf_counter()
        self.last_timing_ms = {"foreground_ms": 0.0, "fresh_dump_ms": 0.0, "tap_ms": 0.0}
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
                resolved_bundle, resolve_err = self._resolve_open_app_bundle(
                    action.bundle_name, installed_apps=installed_apps
                )
                if resolve_err or not resolved_bundle:
                    return False, (time.perf_counter() - t0) * 1000.0, resolve_err or "OPEN_APP missing bundle_name"
                action.bundle_name = resolved_bundle
                self.driver.start_app(
                    resolved_bundle, action.ability_name or "EntryAbility"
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
                    stale_err = self._verify_target_freshness(
                        action=action,
                        el=el,
                        cx=cx,
                        cy=cy,
                        screen=screen,
                        decide_ms=decide_ms,
                    )
                    if stale_err is not None:
                        return False, (time.perf_counter() - t0) * 1000.0, stale_err
                    conflict = find_tap_conflict(
                        screen,
                        el,
                        cx,
                        cy,
                        overlay_only=(action.action == ActionType.LONG_PRESS),
                    )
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

                t_tap = time.perf_counter()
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
                self.last_timing_ms["tap_ms"] = (time.perf_counter() - t_tap) * 1000.0
                return True, (time.perf_counter() - t0) * 1000.0, None

            return False, 0.0, f"Unsupported action: {action.action}"
        except Exception as exc:
            return False, (time.perf_counter() - t0) * 1000.0, str(exc)
