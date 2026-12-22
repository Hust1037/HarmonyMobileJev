"""Unified action-transition ledger for cross-owner loop, noop, and oscillation guards."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..core.models import NormalizedScreen, compute_page_signature

_MAX_ENTRIES = 48
_HIGHER_OWNERS = frozenset({"llm", "manager"})
_LOWER_OWNERS = frozenset({"rule", "jev"})


@dataclass
class TransitionEntry:
    step: int
    owner: str  # "rule" | "jev" | "llm" | "manager" | "guard"
    pre_fp: str
    pre_bundle: str
    page_sig: str
    action: str
    target_index: int | None
    stable_id: str
    executed: bool
    error: str | None = None
    pre_label: str = ""
    target_center: tuple[int, int] | None = None
    pre_elem_count: int = 0
    post_elem_count: int = 0
    post_label: str = ""
    post_fp: str = ""
    post_bundle: str = ""
    effect: str = "pending"  # "pending" | "progress" | "toggled" | "blind" | "noop" | "oscillation_2" | "failed"


@dataclass
class TransitionLedger:
    """Single source of truth for action outcomes across rule, Jev, Executor, and Manager."""

    entries: list[TransitionEntry] = field(default_factory=list)

    def record_action(
        self,
        *,
        step: int,
        owner: str,
        screen: NormalizedScreen,
        action: str,
        target_index: int | None,
        stable_id: str,
        executed: bool,
        error: str | None = None,
        target_label: str = "",
        target_center: tuple[int, int] | None = None,
    ) -> TransitionEntry:
        entry = TransitionEntry(
            step=int(step),
            owner=str(owner or "jev"),
            pre_fp=str(screen.fingerprint or ""),
            pre_bundle=str(screen.foreground_bundle or ""),
            page_sig=compute_page_signature(screen),
            action=str(action or ""),
            target_index=target_index,
            stable_id=str(stable_id or ""),
            executed=bool(executed),
            error=str(error)[:120] if error else None,
            pre_label=str(target_label or "")[:48],
            target_center=target_center,
            pre_elem_count=len(screen.elements),
            effect="pending" if (executed and not error) else "failed",
        )
        self.entries.append(entry)
        if len(self.entries) > _MAX_ENTRIES:
            self.entries = self.entries[-_MAX_ENTRIES:]
        return entry

    def finalize_last_observation(self, screen: NormalizedScreen) -> str | None:
        """Close the most recent pending action with its observed post-state and classify effect."""
        if not self.entries:
            return None
        last = self.entries[-1]
        if last.effect != "pending":
            return None
        last.post_fp = str(screen.fingerprint or "")
        last.post_bundle = str(screen.foreground_bundle or "")
        last.post_elem_count = len(screen.elements)
        if not last.executed or last.error:
            last.effect = "failed"
            return last.effect
        if last.post_fp == last.pre_fp and last.post_bundle == last.pre_bundle:
            last.effect = "noop"
            return last.effect
        if (
            last.action == "TAP"
            and last.pre_bundle == last.post_bundle
            and last.pre_elem_count >= 5
            and (last.post_elem_count <= 2 or screen.needs_visual_fallback)
        ):
            last.effect = "blind"
            return last.effect
        if last.action == "TAP":
            prior = [
                e
                for e in self.entries[:-1][-5:]
                if e.executed and not e.error and e.action == "TAP" and e.pre_bundle == last.pre_bundle
            ]
            # 1) Exact 2-cycle A -> B -> A state return (catches toggles/filter chips generically).
            for prev in reversed(prior):
                if prev.pre_fp and prev.pre_fp == last.post_fp and (
                    (prev.post_fp and prev.post_fp == last.pre_fp)
                    or (last.stable_id and prev.stable_id == last.stable_id)
                ):
                    last.effect = "oscillation_2"
                    return last.effect
            # 2) Same stable_id tapped >= 3 times within 4 steps on the same non-generic layout.
            if last.stable_id and last.page_sig != "generic":
                same_sid = [
                    e
                    for e in prior
                    if e.stable_id == last.stable_id
                    and e.page_sig == last.page_sig
                    and last.step - e.step <= 4
                ]
                if len(same_sid) >= 2:
                    last.effect = "oscillation_2"
                    return last.effect
            # 3) Same-spot self-label/PUA-glyph mutation on same page => control toggled state.
            if last.pre_label and last.pre_bundle == last.post_bundle and last.target_center is not None:
                tx, ty = last.target_center
                tol = max(48, int((screen.screen_height or 2400) * 0.025))
                match = screen.find_by_index(last.target_index) if last.target_index is not None else None
                if match is None or abs(match.bounds.center[0] - tx) > tol or abs(match.bounds.center[1] - ty) > tol:
                    match = next(
                        (
                            el
                            for el in screen.elements
                            if el.clickable
                            and not el.editable
                            and abs(el.bounds.center[0] - tx) <= tol
                            and abs(el.bounds.center[1] - ty) <= tol
                        ),
                        None,
                    )
                if match is not None and not match.editable:
                    post_lbl = (match.text or match.description or "").strip()[:48]
                    last.post_label = post_lbl
                    if post_lbl and post_lbl != last.pre_label:
                        last.effect = "toggled"
                        return last.effect
        last.effect = "progress"
        return last.effect

    def oscillating_stable_ids(
        self,
        screen: NormalizedScreen,
        cur_sig: str,
        *,
        current_step: int | None = None,
        max_age: int = 10,
    ) -> set[str]:
        fg = str(screen.foreground_bundle or "")
        out: set[str] = set()
        for e in self.entries[-16:]:
            if e.effect != "oscillation_2" or not e.stable_id or e.pre_bundle != fg:
                continue
            if current_step is not None and current_step - e.step > max_age:
                continue
            if cur_sig != "generic" and e.page_sig not in {"", "generic", cur_sig}:
                continue
            out.add(e.stable_id)
        return out

    def toggled_stable_ids(
        self,
        screen: NormalizedScreen,
        cur_sig: str,
        *,
        current_step: int,
        window: int = 2,
    ) -> set[str]:
        fg = str(screen.foreground_bundle or "")
        out: set[str] = set()
        for e in self.entries[-6:]:
            if e.effect != "toggled" or not e.stable_id or e.pre_bundle != fg:
                continue
            if current_step - e.step > window:
                continue
            if cur_sig != "generic" and e.page_sig not in {"", "generic", cur_sig}:
                continue
            out.add(e.stable_id)
        return out

    def toggled_centers(
        self,
        screen: NormalizedScreen,
        cur_sig: str,
        *,
        current_step: int,
        window: int = 2,
    ) -> list[tuple[int, int]]:
        fg = str(screen.foreground_bundle or "")
        out: list[tuple[int, int]] = []
        for e in self.entries[-6:]:
            if e.effect != "toggled" or e.target_center is None or e.pre_bundle != fg:
                continue
            if current_step - e.step > window:
                continue
            if cur_sig != "generic" and e.page_sig not in {"", "generic", cur_sig}:
                continue
            out.append(e.target_center)
        return out

    def noop_stable_ids(self, screen: NormalizedScreen, cur_sig: str) -> set[str]:
        fg = str(screen.foreground_bundle or "")
        fp = str(screen.fingerprint or "")
        out: set[str] = set()
        for e in self.entries[-8:]:
            if e.effect != "noop" or e.action != "TAP" or not e.stable_id or e.pre_bundle != fg:
                continue
            if e.pre_fp == fp or (cur_sig != "generic" and e.page_sig == cur_sig):
                out.add(e.stable_id)
        return out

    def has_recent_oscillation(self, screen: NormalizedScreen, *, lookback: int = 2) -> bool:
        fg = str(screen.foreground_bundle or "")
        return any(
            e.effect == "oscillation_2" and e.pre_bundle == fg
            for e in self.entries[-lookback:]
        )

    def blind_stable_ids(self, screen: NormalizedScreen, cur_sig: str) -> set[str]:
        fg = str(screen.foreground_bundle or "")
        out: set[str] = set()
        for e in self.entries[-12:]:
            if e.effect != "blind" or e.action != "TAP" or not e.stable_id or e.pre_bundle != fg:
                continue
            if cur_sig != "generic" and e.page_sig not in {"", "generic", cur_sig}:
                continue
            out.add(e.stable_id)
        return out

    def is_cross_owner_cooldown(
        self,
        stable_id: str,
        owner: str,
        current_step: int,
        *,
        page_sig: str = "",
        window: int = 1,
    ) -> bool:
        """Prevent lower-tier rule/Jev from immediately re-tapping an element just tapped by LLM/Manager."""
        if not stable_id or owner not in _LOWER_OWNERS:
            return False
        for e in reversed(self.entries[-6:]):
            if current_step - e.step > window:
                break
            if page_sig and page_sig != "generic" and e.page_sig not in {"", "generic", page_sig}:
                continue
            if (
                e.executed
                and not e.error
                and e.action == "TAP"
                and e.stable_id == stable_id
                and e.owner in _HIGHER_OWNERS
                and current_step >= e.step
            ):
                return True
        return False

    def last_expected_bundle(
        self,
        expected_bundles: set[str],
        launcher_bundles: frozenset[str],
    ) -> str:
        if not expected_bundles:
            return ""
        for e in reversed(self.entries):
            for b in (e.post_bundle, e.pre_bundle):
                if b and b in expected_bundles and b not in launcher_bundles:
                    return b
        return ""
