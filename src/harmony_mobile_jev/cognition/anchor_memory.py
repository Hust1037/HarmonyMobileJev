"""Lightweight persistent UI Anchor Memory for zero-LLM / high-confidence shortcuts."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..core.intent import extract_goal_terms
from ..core.models import NormalizedScreen, UIElement, compact_pipe_text

DEFAULT_ANCHOR_MEMORY_PATH = Path.home() / ".hmjev" / "anchor_memory.json"

_NUM_NORMALIZE_RE = re.compile(r"\d+")
_SYNTHETIC_ARKUI_ID_RE = re.compile(r"^(?:View|Text|Row|Column|Flex|Stack)\([^)]*\)(?:@0x[0-9a-f]+)?$", re.IGNORECASE)
_DYNAMIC_LIST_ENTITY_RE = re.compile(r"(?:[,，]\s*\S|[(（][^()（）]{2,}[)）])")
# Reject dynamic business-value/state widgets (dates, prices, counters, ranges) from static entry anchors
_DYNAMIC_VALUE_HINT_RE = re.compile(
    r"(?:"
    r"\d+\s*[.,:/-]\s*\d+"
    r"|[¥￥$]\s*\d+"
    r"|\d+\s*(?:元|晚|天|米|km|m|%|个|条|次|人|星|分|时|日|月|号|住|离|起|折)"
    r"|(?:住|离|checkin|checkout)\s*[:：]?\s*\d+"
    r")",
    re.IGNORECASE,
)


def _is_synthetic_element_id(el_id: str) -> bool:
    clean = (el_id or "").strip()
    if not clean:
        return True
    if clean.isdigit():
        return True
    return bool(_SYNTHETIC_ARKUI_ID_RE.match(clean))


def is_usable_page_signature(sig: str) -> bool:
    """Return True only when a page signature carries real non-placeholder structural identity."""
    clean = (sig or "").strip()
    if not clean or clean in {"empty", "generic"}:
        return False
    if "View(#)@" in clean:
        return False
    stripped = re.sub(r"[#|\s._-]+", "", clean)
    return len(stripped) >= 2


def compute_page_signature(screen: NormalizedScreen) -> str:
    """Build a stable compact signature from top/bottom static structural anchors."""
    if not screen.elements:
        return "empty"
    h = screen.screen_height or 2720
    top_cut = int(h * 0.18)
    bot_cut = int(h * 0.84)
    tokens: list[str] = []
    for el in screen.elements:
        if el.bounds.top <= top_cut or el.bounds.bottom >= bot_cut:
            el_id = (el.element_id or "").strip()
            raw = "" if _is_synthetic_element_id(el_id) else el_id
            if not raw:
                raw = (el.text or el.description or "").strip()
            if not raw:
                continue
            cleaned = _NUM_NORMALIZE_RE.sub("#", compact_pipe_text(raw, max_len=14))
            if not re.sub(r"[#\W_]+", "", cleaned):
                continue
            if cleaned not in tokens:
                tokens.append(cleaned)
                if len(tokens) >= 4:
                    break
    if not tokens:
        for el in screen.elements[:8]:
            el_id = (el.element_id or "").strip()
            raw = "" if _is_synthetic_element_id(el_id) else el_id
            if not raw:
                raw = (el.text or el.description or "").strip()
            if not raw:
                continue
            cleaned = _NUM_NORMALIZE_RE.sub("#", compact_pipe_text(raw, max_len=14))
            if re.sub(r"[#\W_]+", "", cleaned) and cleaned not in tokens:
                tokens.append(cleaned)
                if len(tokens) >= 4:
                    break
    return "|".join(tokens) if tokens else "generic"


@dataclass
class AnchorEntry:
    bundle: str
    page_sig: str
    intent_terms: list[str] = field(default_factory=list)
    element_id: str = ""
    text_hint: str = ""
    node_type: str = ""
    x_pct: float = 0.0
    y_pct: float = 0.0
    action: str = "TAP"
    success_count: int = 1
    fail_count: int = 0
    last_used_ts: float = 0.0

    @property
    def is_trusted(self) -> bool:
        return self.success_count >= 1 and self.success_count > self.fail_count * 2

    @property
    def is_direct_shortcut(self) -> bool:
        return (
            self.success_count >= 3
            and self.fail_count == 0
            and bool(self.element_id or len(self.text_hint) >= 2)
        )


@dataclass
class AnchorMatch:
    entry: AnchorEntry
    element: UIElement
    match_score: float
    direct_shortcut: bool


class AnchorMemory:
    """Stores verified UI entry anchors across runs for fast zero-LLM or Jev-boosted hits."""

    def __init__(
        self,
        store_path: Path | None = None,
        *,
        enable_persistence: bool = False,
        max_entries_per_bundle: int = 24,
    ) -> None:
        self.store_path = (
            store_path if store_path is not None else (DEFAULT_ANCHOR_MEMORY_PATH if enable_persistence else None)
        )
        self.enable_persistence = bool(enable_persistence and self.store_path is not None)
        self.max_entries_per_bundle = max(4, max_entries_per_bundle)
        self._entries: dict[str, list[AnchorEntry]] = {}
        if self.enable_persistence:
            self._load()

    def _load(self) -> None:
        if not self.store_path or not self.store_path.is_file():
            return
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, dict):
            return
        for bundle, items in raw.items():
            if not isinstance(items, list):
                continue
            parsed: list[AnchorEntry] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    entry_hint = str(item.get("text_hint") or "")
                    entry_sig = str(item.get("page_sig") or "")
                    entry_id = str(item.get("element_id") or "")
                    if not is_usable_page_signature(entry_sig):
                        continue
                    if entry_hint and (
                        _DYNAMIC_VALUE_HINT_RE.search(entry_hint)
                        or _DYNAMIC_LIST_ENTITY_RE.search(entry_hint)
                    ):
                        continue
                    parsed.append(
                        AnchorEntry(
                            bundle=str(item.get("bundle") or bundle),
                            page_sig=entry_sig,
                            intent_terms=[str(t) for t in (item.get("intent_terms") or []) if t],
                            element_id="" if _is_synthetic_element_id(entry_id) else entry_id,
                            text_hint=entry_hint,
                            node_type=str(item.get("node_type") or ""),
                            x_pct=float(item.get("x_pct") or 0.0),
                            y_pct=float(item.get("y_pct") or 0.0),
                            action=str(item.get("action") or "TAP"),
                            success_count=int(item.get("success_count") or 0),
                            fail_count=int(item.get("fail_count") or 0),
                            last_used_ts=float(item.get("last_used_ts") or 0.0),
                        )
                    )
                except (TypeError, ValueError):
                    continue
            if parsed:
                self._entries[str(bundle)] = parsed[-self.max_entries_per_bundle :]

    def _save(self) -> None:
        if not self.enable_persistence or self.store_path is None:
            return
        try:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                bundle: [asdict(e) for e in entries[-self.max_entries_per_bundle :]]
                for bundle, entries in self._entries.items()
                if entries
            }
            self.store_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    @staticmethod
    def _element_pct(el: UIElement, screen: NormalizedScreen) -> tuple[float, float]:
        w = max(1, screen.screen_width or 1260)
        h = max(1, screen.screen_height or 2720)
        cx, cy = el.bounds.center
        return round(cx / w, 4), round(cy / h, 4)

    @staticmethod
    def _clean_text_hint(el: UIElement) -> str:
        raw = (el.text or el.description or "").strip()
        if not raw:
            return ""
        txt = compact_pipe_text(raw, max_len=20)
        if (
            txt.isdigit()
            or len(txt) > 20
            or _DYNAMIC_VALUE_HINT_RE.search(raw)
            or _DYNAMIC_LIST_ENTITY_RE.search(raw)
        ):
            return ""
        return txt

    def match_screen(
        self,
        screen: NormalizedScreen,
        *,
        intent: str,
        excluded_indices: set[int] | None = None,
    ) -> list[AnchorMatch]:
        bundle = (screen.foreground_bundle or "").strip()
        entries = self._entries.get(bundle)
        if not entries or not intent:
            return []
        excl = excluded_indices or set()
        page_sig = compute_page_signature(screen)
        sig_usable = is_usable_page_signature(page_sig)
        goal_terms = extract_goal_terms(intent)
        intent_low = intent.lower()
        candidates = [
            el for el in screen.elements
            if (el.clickable or el.editable) and el.index not in excl
        ]
        if not candidates:
            return []

        matches: list[AnchorMatch] = []
        for entry in entries:
            if not entry.is_trusted:
                continue
            e_terms = set(entry.intent_terms)
            hint_in_intent = bool(entry.text_hint and len(entry.text_hint) >= 2 and entry.text_hint.lower() in intent_low)
            term_overlap = len(e_terms & goal_terms) if (e_terms and goal_terms) else 0
            if not hint_in_intent and term_overlap == 0:
                continue

            sig_match = bool(sig_usable and entry.page_sig == page_sig)
            scored_els: list[tuple[UIElement, float]] = []
            for el in candidates:
                sc = 0.0
                id_match = bool(
                    entry.element_id
                    and not _is_synthetic_element_id(entry.element_id)
                    and el.element_id == entry.element_id
                )
                el_txt = self._clean_text_hint(el)
                txt_exact = bool(entry.text_hint and el_txt and el_txt.lower() == entry.text_hint.lower())
                txt_sub = bool(
                    not txt_exact
                    and entry.text_hint
                    and len(entry.text_hint) >= 2
                    and el_txt
                    and (entry.text_hint.lower() in el_txt.lower() or el_txt.lower() in entry.text_hint.lower())
                )
                if not (id_match or txt_exact or txt_sub):
                    continue
                x_pct, y_pct = self._element_pct(el, screen)
                dx = abs(x_pct - entry.x_pct)
                dy = abs(y_pct - entry.y_pct)
                if not id_match and dy > 0.22:
                    continue
                if id_match:
                    sc += 4.0
                if txt_exact:
                    sc += 4.0
                elif txt_sub:
                    sc += 2.0
                if dx <= 0.12 and dy <= 0.10:
                    sc += 2.0
                if sig_match:
                    sc += 2.0
                if hint_in_intent:
                    sc += 1.5
                sc += min(2.0, term_overlap * 0.8)
                if sc >= 5.0:
                    scored_els.append((el, sc))

            if not scored_els:
                continue
            scored_els.sort(key=lambda pair: -pair[1])
            best_el, best_sc = scored_els[0]
            unique_el = len(scored_els) == 1 or (scored_els[0][1] - scored_els[1][1] >= 1.5)
            has_semantic_id = bool(entry.element_id and not _is_synthetic_element_id(entry.element_id))
            is_direct = bool(
                entry.is_direct_shortcut
                and sig_match
                and unique_el
                and (has_semantic_id or hint_in_intent)
            )
            matches.append(
                AnchorMatch(
                    entry=entry,
                    element=best_el,
                    match_score=best_sc,
                    direct_shortcut=is_direct,
                )
            )

        matches.sort(
            key=lambda m: (
                int(m.direct_shortcut),
                m.entry.success_count - 2 * m.entry.fail_count,
                m.match_score,
            ),
            reverse=True,
        )
        return matches

    def record_outcome(
        self,
        *,
        screen: NormalizedScreen,
        intent: str,
        element: UIElement,
        succeeded: bool,
    ) -> None:
        bundle = (screen.foreground_bundle or "").strip()
        if not bundle or not intent:
            return
        raw_el_id = (element.element_id or "").strip()
        el_id = "" if _is_synthetic_element_id(raw_el_id) else raw_el_id
        raw_el_text = (element.text or element.description or "").strip()
        if raw_el_text and (
            _DYNAMIC_VALUE_HINT_RE.search(raw_el_text)
            or _DYNAMIC_LIST_ENTITY_RE.search(raw_el_text)
        ):
            return
        text_hint = self._clean_text_hint(element)
        if not el_id and not text_hint:
            return
        page_sig = compute_page_signature(screen)
        if not is_usable_page_signature(page_sig):
            return
        terms = sorted(extract_goal_terms(intent))[:6]
        if not terms and not text_hint:
            return
        x_pct, y_pct = self._element_pct(element, screen)
        now = time.time()

        bucket = self._entries.setdefault(bundle, [])
        existing: AnchorEntry | None = None
        for entry in bucket:
            if entry.page_sig != page_sig:
                continue
            same_id = bool(el_id and entry.element_id == el_id)
            same_txt = bool(text_hint and entry.text_hint == text_hint)
            close_pos = abs(entry.x_pct - x_pct) <= 0.10 and abs(entry.y_pct - y_pct) <= 0.08
            if (same_id and close_pos) or (same_txt and close_pos):
                existing = entry
                break

        if existing is not None:
            if succeeded:
                existing.success_count += 1
                for t in terms:
                    if t not in existing.intent_terms and len(existing.intent_terms) < 6:
                        existing.intent_terms.append(t)
            else:
                existing.fail_count += 1
                existing.success_count = min(existing.success_count, 2)
            existing.last_used_ts = now
        elif succeeded:
            bucket.append(
                AnchorEntry(
                    bundle=bundle,
                    page_sig=page_sig,
                    intent_terms=terms,
                    element_id=el_id,
                    text_hint=text_hint,
                    node_type=element.node_type,
                    x_pct=x_pct,
                    y_pct=y_pct,
                    action="TAP",
                    success_count=1,
                    fail_count=0,
                    last_used_ts=now,
                )
            )
        if len(bucket) > self.max_entries_per_bundle:
            bucket.sort(key=lambda e: (e.success_count - 2 * e.fail_count, e.last_used_ts))
            self._entries[bundle] = bucket[-self.max_entries_per_bundle :]
        self._save()
