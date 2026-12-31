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
_LEGAL_DOC_LINK_RE = re.compile(
    r"^[《〈<\"'][^》〉>\"']{2,18}(?:协议|政策|条款|声明)[》〉>\"']$"
)
_EXIT_CONFIRM_RE = re.compile(r"(?:确定要?退出|确认退出|是否退出|退出应用|退出\s*APP|再按一次退出)", re.IGNORECASE)
_DISMISS_RE = re.compile(r"^(?:[✕×✖✗✘x]|关闭|跳过|知道了|我知道了)$", re.IGNORECASE)
_SYSTEM_OVERLAY_RE = re.compile(
    r"^(?:com\.ohos\.|com\.huawei\.).*(?:permissionmanager|shell_assistant|huaweiid|accountglobalservice|authwidget|idmwidget|privacycenter|dialog)$",
    re.IGNORECASE,
)
_CLIPBOARD_PERM_RE = re.compile(r"(?:粘贴板|剪贴板|pasteboard)", re.IGNORECASE)
_PRIVACY_HELP_LINK_RE = re.compile(r"(?:进一步了解|隐私说明|权限说明|了解详情)\s*$")
_PRIVACY_CONTEXT_RE = re.compile(r"(?:仅可访问|图库|相册|隐私|权限|个人信息|数据安全|安全访问)")
_THIRD_PARTY_AUTH_JUMP_RE = re.compile(
    r"(?:前往|去|立即)(?:淘宝|天猫|京东|拼多多|抖音|快手|微信|支付宝|美团|微博)(?:授权|绑定|登录)"
)
_BLOCKED_EFFECTS = frozenset({"noop", "blind", "failed", "oscillation_2", "toggled"})


def _coord_bucket(
    center: tuple[int, int] | None, screen_width: int, screen_height: int
) -> tuple[int, int] | None:
    if center is None:
        return None
    w = max(1, int(screen_width or 1260))
    h = max(1, int(screen_height or 2720))
    return (int(center[0] * 24 / w), int(center[1] * 48 / h))


@dataclass
class PageCoverage:
    """Persistent exploration state scoped to one `(bundle, page_sig)`."""

    visited_sids: set[str] = field(default_factory=set)
    blocked_sids: set[str] = field(default_factory=set)
    cooled_coord_buckets: set[tuple[int, int]] = field(default_factory=set)
    external_sids: dict[str, int] = field(default_factory=dict)
    scroll_count: int = 0
    actions_taken: int = 0
    back_exits_app: bool = False


def _is_permission_overlay(bundle: str) -> bool:
    return bool(_SYSTEM_OVERLAY_RE.match((bundle or "").strip()))


def _is_clipboard_permission_dialog(screen: NormalizedScreen) -> bool:
    fg = str(screen.foreground_bundle or "")
    if _CLIPBOARD_PERM_RE.search(fg):
        return True
    blob = " ".join((el.text or el.description or "") for el in screen.elements[:20])
    return bool(blob and _CLIPBOARD_PERM_RE.search(blob))


def _is_destructive_element(el: UIElement) -> bool:
    blob = f"{el.text or ''} {el.description or ''}".strip()
    if not blob:
        return False
    if _DESTRUCTIVE_RE.search(blob) or _LEGAL_DOC_LINK_RE.match(blob):
        return True
    return bool(_PRIVACY_HELP_LINK_RE.search(blob) and _PRIVACY_CONTEXT_RE.search(blob))


def _is_exit_confirm_screen(screen: NormalizedScreen) -> bool:
    blob = " ".join(el.text or el.description for el in screen.elements[:8])
    return bool(blob and _EXIT_CONFIRM_RE.search(blob))


def _is_reusable_dismiss(el: UIElement, screen: NormalizedScreen) -> bool:
    if len(screen.elements) > 4:
        return False
    lbl = (el.text or el.description or "").strip()
    return bool(lbl and _DISMISS_RE.match(lbl))


def _is_third_party_auth_jump(el: UIElement) -> bool:
    blob = f"{el.text or ''} {el.description or ''}".strip()
    return bool(blob and _THIRD_PARTY_AUTH_JUMP_RE.search(blob))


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
    allow_third_party_auth_jump: bool = False
    ledger: TransitionLedger = field(default_factory=TransitionLedger)
    pages: dict[tuple[str, str], PageCoverage] = field(default_factory=dict)
    visited_fps: set[str] = field(default_factory=set)
    visited_page_sigs: set[str] = field(default_factory=set)
    unique_taps: int = 0
    external_escapes: int = 0
    stagnant_steps: int = 0
    unchanged_streak: int = 0
    consecutive_scrolls: int = 0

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

    def is_back_blocked(self, screen: NormalizedScreen) -> bool:
        return self.page_state(screen).back_exits_app

    def is_coverage_exhausted(self, *, max_stagnant: int = 10) -> bool:
        return self.stagnant_steps >= max_stagnant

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

        effect = self.ledger.finalize_last_observation(screen)
        if effect is None:
            return None
        last = self.ledger.entries[-1]
        self._apply_transition_effect(last, screen, effect, is_new_sig)
        return effect

    def _left_target_app(self, last: TransitionEntry, screen: NormalizedScreen) -> bool:
        fg = str(screen.foreground_bundle or "")
        return bool(
            last.pre_bundle == self.target_bundle and fg and fg != self.target_bundle and not _is_permission_overlay(fg)
        )

    def _handle_app_departure(
        self, cov: PageCoverage, last: TransitionEntry, screen: NormalizedScreen
    ) -> bool:
        if not self._left_target_app(last, screen):
            return False
        if last.action == ActionType.BACK.value:
            cov.back_exits_app, self.unchanged_streak = True, 0
            return True
        if not self.is_external_screen(screen):
            return False
        self.external_escapes += 1
        if last.stable_id:
            cov.external_sids[last.stable_id] = cov.external_sids.get(last.stable_id, 0) + 1
        self.unchanged_streak, self.stagnant_steps = 0, 0
        return True

    def _apply_transition_effect(
        self, last: TransitionEntry, screen: NormalizedScreen, effect: str, is_new_sig: bool,
    ) -> None:
        cov = self.pages.setdefault((last.pre_bundle, last.page_sig), PageCoverage())
        if last.action == ActionType.BACK.value and _is_exit_confirm_screen(screen):
            cov.back_exits_app = True
        if self._handle_app_departure(cov, last, screen):
            return
        if last.pre_bundle == self.target_bundle and _is_clipboard_permission_dialog(screen):
            # Triggering a clipboard permission prompt (e.g. when tapping a search input box)
            # must not permanently mark the underlying control as visited/blocked.
            self.unchanged_streak = 0
            return
        same_page = self.page_key(screen) == (last.pre_bundle, last.page_sig)
        self._update_sid_buckets(cov, last.stable_id, effect, same_page=same_page)
        if same_page:
            if effect in {"progress", "toggled"}:
                cov.cooled_coord_buckets.clear()
            elif (
                last.action == ActionType.TAP.value
                and effect in {"noop", "blind", "failed", "oscillation_2"}
                and last.target_center is not None
            ):
                bucket = _coord_bucket(
                    last.target_center, screen.screen_width, screen.screen_height
                )
                if bucket is not None:
                    cov.cooled_coord_buckets.add(bucket)
        self.unchanged_streak = self.unchanged_streak + 1 if effect == "noop" else 0
        self.stagnant_steps = 0 if is_new_sig else self.stagnant_steps + 1

    def _update_sid_buckets(self, cov: PageCoverage, sid: str, effect: str, *, same_page: bool = False) -> None:
        if effect in {"progress", "toggled"} and same_page:
            cov.blocked_sids.clear()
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
        self.consecutive_scrolls = self.consecutive_scrolls + 1 if action.action == ActionType.SCROLL_DOWN else 0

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
            bucket = _coord_bucket(el.bounds.center, screen.screen_width, screen.screen_height)
            in_cooled = bucket is not None and bucket in cov.cooled_coord_buckets
            if (
                ((sid in blocked or in_cooled) and not _is_reusable_dismiss(el, screen))
                or _is_destructive_element(el)
                or (not self.allow_third_party_auth_jump and _is_third_party_auth_jump(el))
            ):
                out.add(el.index)
        return out

    def fresh_interactive_count(self, screen: NormalizedScreen) -> int:
        excluded = self.excluded_indices(screen)
        return sum(
            1 for el in screen.elements if (el.clickable or el.editable) and el.index not in excluded
        )
