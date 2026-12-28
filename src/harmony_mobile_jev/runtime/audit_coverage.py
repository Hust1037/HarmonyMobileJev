"""Persistent per-page coverage ledger for high-throughput security trigger traversal."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..core.models import (
    ActionType,
    AgentAction,
    NormalizedScreen,
    UIElement,
    compute_page_signature,
)
from .jev_ranking import stable_element_identity
from .transition_ledger import TransitionEntry, TransitionLedger

_DESTRUCTIVE_RE = re.compile(
    r"(卸载|清除全部数据|关闭\s*WLAN|关闭\s*Wi-?Fi|飞行模式|恢复出厂|立即付款|确认支付|确认付款)",
    re.IGNORECASE,
)
_BLOCKED_EFFECTS = frozenset({"noop", "blind", "failed", "oscillation_2", "toggled"})


@dataclass
class PageCoverage:
    """Persistent exploration state scoped to one `(bundle, page_sig)`."""

    visited_sids: set[str] = field(default_factory=set)
    blocked_sids: set[str] = field(default_factory=set)
    external_sids: dict[str, int] = field(default_factory=dict)
    scroll_count: int = 0
    actions_taken: int = 0


def _is_permission_overlay(bundle: str) -> bool:
    low = (bundle or "").lower()
    return "permissionmanager" in low or "shell_assistant" in low


def _is_destructive_element(el: UIElement) -> bool:
    blob = f"{el.text or ''} {el.description or ''}".strip()
    return bool(blob and _DESTRUCTIVE_RE.search(blob))


def _action_target_meta(
    screen: NormalizedScreen, action: AgentAction
) -> tuple[str, str, tuple[int, int] | None]:
    if action.target_index is None:
        return "", "", None
    el = screen.find_by_index(action.target_index)
    if el is None:
        return "", "", None
    sid = stable_element_identity(el, screen)
    lbl = (el.text or el.description or el.hint or "").strip()[:48]
    return sid, lbl, el.bounds.center


@dataclass
class AuditCoverageTracker:
    """Tracks visited/blocked/external controls across pages to steer fast traversal."""

    target_bundle: str
    launcher_bundles: frozenset[str] = frozenset()
    ledger: TransitionLedger = field(default_factory=TransitionLedger)
    pages: dict[tuple[str, str], PageCoverage] = field(default_factory=dict)
    visited_fps: set[str] = field(default_factory=set)
    visited_page_sigs: set[str] = field(default_factory=set)
    unique_taps: int = 0
    external_escapes: int = 0
    external_returns: int = 0
    stagnant_steps: int = 0
    unchanged_streak: int = 0
    external_waited: bool = False

    def page_key(self, screen: NormalizedScreen) -> tuple[str, str]:
        bundle = str(screen.foreground_bundle or "")
        return bundle, compute_page_signature(screen)

    def page_state(self, screen: NormalizedScreen) -> PageCoverage:
        key = self.page_key(screen)
        cov = self.pages.get(key)
        if cov is None:
            cov = PageCoverage()
            self.pages[key] = cov
        return cov

    def is_external_screen(self, screen: NormalizedScreen) -> bool:
        fg = str(screen.foreground_bundle or "")
        if not fg or fg == self.target_bundle:
            return False
        if fg in self.launcher_bundles or _is_permission_overlay(fg):
            return False
        return True

    def observe_screen(self, screen: NormalizedScreen) -> str | None:
        """Close the pending transition, update page coverage, and return classified effect."""
        self.visited_fps.add(screen.fingerprint)
        sig_key = f"{screen.foreground_bundle}|{compute_page_signature(screen)}"
        is_new_sig = sig_key not in self.visited_page_sigs
        self.visited_page_sigs.add(sig_key)

        if not self.is_external_screen(screen):
            self.external_waited = False

        effect = self.ledger.finalize_last_observation(screen)
        if effect is None:
            return None
        last = self.ledger.entries[-1]
        self._apply_transition_effect(last, screen, effect, is_new_sig)
        return effect

    def _apply_transition_effect(
        self,
        last: TransitionEntry,
        screen: NormalizedScreen,
        effect: str,
        is_new_sig: bool,
    ) -> None:
        cov = self.pages.setdefault((last.pre_bundle, last.page_sig), PageCoverage())
        sid = last.stable_id
        escaped = last.pre_bundle == self.target_bundle and self.is_external_screen(screen)
        if escaped:
            self.external_escapes += 1
            if sid:
                cov.external_sids[sid] = cov.external_sids.get(sid, 0) + 1
            self.unchanged_streak = 0
            self.stagnant_steps = 0
            return
        self._update_sid_buckets(cov, sid, effect)
        self.unchanged_streak = self.unchanged_streak + 1 if effect == "noop" else 0
        self.stagnant_steps = 0 if is_new_sig else self.stagnant_steps + 1

    def _update_sid_buckets(self, cov: PageCoverage, sid: str, effect: str) -> None:
        if not sid:
            return
        if effect in _BLOCKED_EFFECTS:
            cov.blocked_sids.add(sid)
            return
        if effect == "progress" and sid not in cov.visited_sids:
            cov.visited_sids.add(sid)
            self.unique_taps += 1

    def record_step(
        self,
        *,
        step: int,
        owner: str,
        screen: NormalizedScreen,
        action: AgentAction,
        executed: bool,
        error: str | None = None,
    ) -> None:
        """Record an executed action into both the transition ledger and page counters."""
        sid, lbl, center = _action_target_meta(screen, action)
        self.ledger.record_action(
            step=step,
            owner=owner,
            screen=screen,
            action=action.action.value,
            target_index=action.target_index,
            stable_id=sid,
            executed=executed,
            error=error,
            target_label=lbl,
            target_center=center,
        )
        cov = self.page_state(screen)
        if action.action == ActionType.TAP:
            cov.actions_taken += 1
        elif action.action == ActionType.SCROLL_DOWN:
            cov.scroll_count += 1

    def excluded_indices(self, screen: NormalizedScreen) -> set[int]:
        """Return interactive element indices excluded on `screen` by coverage or safety."""
        cov = self.page_state(screen)
        exhausted_ext = {s for s, cnt in cov.external_sids.items() if cnt >= 1}
        blocked = cov.visited_sids | cov.blocked_sids | exhausted_ext
        out: set[int] = set()
        for el in screen.elements:
            if not (el.clickable or el.editable):
                continue
            sid = stable_element_identity(el, screen)
            if sid in blocked or _is_destructive_element(el):
                out.add(el.index)
        return out

    def fresh_interactive_count(self, screen: NormalizedScreen) -> int:
        excluded = self.excluded_indices(screen)
        return sum(
            1 for el in screen.elements if (el.clickable or el.editable) and el.index not in excluded
        )

    def fallback_turn_action(
        self,
        screen: NormalizedScreen,
        *,
        max_actions: int = 8,
        max_scrolls: int = 2,
    ) -> AgentAction | None:
        """Return deterministic L0 `SCROLL_DOWN` or `BACK` when current page is exhausted."""
        if screen.needs_visual_fallback:
            return None
        cov = self.page_state(screen)
        fresh_n = self.fresh_interactive_count(screen)
        if fresh_n > 0 and cov.actions_taken < max_actions:
            return None
        if cov.scroll_count < max_scrolls:
            return AgentAction(
                action=ActionType.SCROLL_DOWN,
                confidence=1.0,
                source="rule",
                note="l0_coverage: page exhausted, scroll for fresh controls",
            )
        return AgentAction(
            action=ActionType.BACK,
            confidence=1.0,
            source="rule",
            note="l0_coverage: page & scroll budget exhausted, navigate back",
        )

    def external_recovery_action(
        self,
        screen: NormalizedScreen,
        *,
        ability_name: str,
        step_delay_sec: float,
        max_returns: int = 6,
    ) -> AgentAction | None:
        """Dwell briefly on an escaped external app for sidecar capture, then relaunch target."""
        if not self.is_external_screen(screen):
            return None
        if not self.external_waited:
            self.external_waited = True
            wait_s = "2.0" if step_delay_sec > 0 else "0.0"
            return AgentAction(
                action=ActionType.WAIT,
                text=wait_s,
                confidence=1.0,
                source="rule",
                note=f"l0_external_dwell: wait {wait_s}s on {screen.foreground_bundle}",
            )
        if self.external_returns >= max_returns:
            return None
        self.external_returns += 1
        return AgentAction(
            action=ActionType.OPEN_APP,
            bundle_name=self.target_bundle,
            ability_name=ability_name,
            confidence=1.0,
            source="rule",
            note=f"l0_external_return: relaunch {self.target_bundle}",
        )
