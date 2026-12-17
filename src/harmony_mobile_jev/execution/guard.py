"""Universal, app-agnostic execution safety invariants (`NavigationGuard`).

Enforces structural runtime invariants that hold across ALL HarmonyOS apps:
1. Root-Back Protection: tracks each app's root screen fingerprint and in-app navigation
   depth so a stray `BACK` on an app's home/root screen cannot pop the app off the OS task
   stack into an unrelated background app (e.g., WeChat / Launcher).
2. Loop Rhythm Tracking: deterministically tracks iteration completion for `StepKind.LOOP`
   tasks (e.g., scroll + wait N seconds × K items) so Jev executes at full speed and stops
   on the exact target count.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..core.models import ActionType, AgentAction, NormalizedScreen


def parse_danger_keywords(raw: str | None, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Parse comma/whitespace separated dangerous-action keywords (falls back to `default`)."""
    if raw is None or not str(raw).strip():
        return default
    words = tuple(w.strip() for w in str(raw).replace("，", ",").replace(",", " ").split() if w.strip())
    return words or default


def match_dangerous_action(
    action: AgentAction | None,
    screen: NormalizedScreen,
    keywords: tuple[str, ...] | list[str] | None,
) -> tuple[bool, str, str]:
    """Return `(matched, keyword, target_label)` for potentially destructive Jev actions.

    Only checks `TAP` target labels and `TYPE_TEXT` payloads; substring match, case-insensitive.
    """
    if action is None or not keywords:
        return False, "", ""
    haystack = ""
    if action.action == ActionType.TAP and action.target_index is not None:
        el = screen.find_by_index(action.target_index)
        if el is None:
            return False, "", ""
        haystack = f"{el.text} {el.description} {el.element_id}".strip()
    elif action.action == ActionType.TYPE_TEXT and action.text:
        haystack = str(action.text)
    else:
        return False, "", ""
    low = haystack.lower()
    for kw in keywords:
        clean = str(kw).strip()
        if clean and clean.lower() in low:
            return True, clean, haystack[:60]
    return False, "", ""


_BACK_AFFORDANCE_WORDS = ("back", "navigateup", "navigate_up", "arrow_left")
_BACK_AFFORDANCE_PHRASES = ("返回", "上一页")


def _mentions_back_word(haystack: str) -> bool:
    """Whole-word match so `img_background` / `feedback_btn` / `callback_x` do not count.

    Boundaries are anything outside `[a-z0-9]`, which keeps `img_back`, `btn-back` and
    `arrow_left` matching while rejecting words that merely contain `back`.
    """
    return any(
        re.search(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", haystack) is not None
        for word in _BACK_AFFORDANCE_WORDS
    )


def _has_back_affordance(screen: NormalizedScreen) -> bool:
    """True when the screen itself exposes a top-left back affordance.

    `observe()` anchors the first screen it sees in an app as that app's root, but an app
    launched or restored into a sub-page (e.g. Settings -> account center) is not at its
    root. A visible back chevron is structural proof that BACK is safe here.
    """
    if screen.screen_width <= 0 or screen.screen_height <= 0:
        return False
    max_x = screen.screen_width * 0.25
    max_y = screen.screen_height * 0.15
    for el in screen.elements:
        if not el.clickable or el.bounds.left > max_x or el.bounds.top > max_y:
            continue
        haystack = f"{el.element_id} {el.description} {el.text}".lower()
        if _mentions_back_word(haystack) or any(p in haystack for p in _BACK_AFFORDANCE_PHRASES):
            return True
    return False


@dataclass
class NavigationGuard:
    """App-agnostic navigation depth tracker & Root-Back safety invariant."""

    launcher_bundles: frozenset[str] = frozenset({
        "com.ohos.sceneboard",
        "com.ohos.launcher",
        "com.huawei.hmos.launcher",
    })
    app_root_fps: dict[str, str] = field(default_factory=dict)
    in_app_depth: dict[str, int] = field(default_factory=dict)
    app_fp_stack: dict[str, list[str]] = field(default_factory=dict)
    _last_bundle: str = ""
    _last_fp: str = ""
    _last_action: ActionType | None = None

    def observe(self, screen: NormalizedScreen) -> None:
        """Update per-app root fingerprint and navigation depth after observing a screen."""
        fg = screen.foreground_bundle or ""
        if not fg or fg in self.launcher_bundles or fg in {"visual_ocr", "visual_only"}:
            self._last_bundle = fg
            self._last_fp = screen.fingerprint
            return

        if fg not in self.app_root_fps:
            # First observed screen inside this app is treated as its root anchor
            self.app_root_fps[fg] = screen.fingerprint
            self.in_app_depth[fg] = 0
            self.app_fp_stack[fg] = [screen.fingerprint]
        elif fg != self._last_bundle:
            # Switched into a previously-seen app: if on its root fp, depth=0
            if screen.fingerprint == self.app_root_fps[fg]:
                self.in_app_depth[fg] = 0
                self.app_fp_stack[fg] = [screen.fingerprint]
        else:
            # Stayed inside the same app — update stack & depth based on previous action & screen change
            stack = self.app_fp_stack.setdefault(fg, [self.app_root_fps[fg]])
            changed = bool(self._last_fp and screen.fingerprint != self._last_fp)
            if changed:
                if self._last_action == ActionType.BACK:
                    if screen.fingerprint in stack:
                        idx = stack.index(screen.fingerprint)
                        del stack[idx + 1 :]
                        self.in_app_depth[fg] = idx
                    else:
                        if len(stack) > 1:
                            stack.pop()
                        self.in_app_depth[fg] = max(0, self.in_app_depth.get(fg, 0) - 1)
                elif self._last_action in {ActionType.TAP, ActionType.TYPE_TEXT, ActionType.PRESS_ENTER}:
                    if screen.fingerprint in stack:
                        # Returned to an earlier screen via modal dismiss / tab switch -> unwind stack instead of drifting
                        idx = stack.index(screen.fingerprint)
                        del stack[idx + 1 :]
                        self.in_app_depth[fg] = idx
                    else:
                        stack.append(screen.fingerprint)
                        self.in_app_depth[fg] = len(stack) - 1

        self._last_bundle = fg
        self._last_fp = screen.fingerprint

    def record_action(self, action: AgentAction) -> None:
        self._last_action = action.action

    def is_at_app_root(self, screen: NormalizedScreen) -> bool:
        fg = screen.foreground_bundle or ""
        if not fg or fg in self.launcher_bundles:
            return False
        if _has_back_affordance(screen):
            return False
        root_fp = self.app_root_fps.get(fg)
        depth = self.in_app_depth.get(fg, 0)
        return depth == 0 or (root_fp is not None and screen.fingerprint == root_fp)

    def would_exit_expected_app(
        self,
        action: AgentAction,
        screen: NormalizedScreen,
        *,
        expected_app_bundles: set[str],
        allow_exit_app: bool = False,
    ) -> bool:
        """Return True if executing `BACK` right now risks popping out of an expected app."""
        if allow_exit_app or action.action != ActionType.BACK:
            return False
        fg = screen.foreground_bundle or ""
        if not fg or fg not in expected_app_bundles:
            return False
        return self.is_at_app_root(screen)
