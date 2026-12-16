"""Mobilerun-aligned LLM context management: MobileAgentState, App Cards, Shared Memory, and Window Budgeting.

Implements Mobilerun's core context-engineering strategies for HarmonyOS NEXT:
1. Structured `MobileAgentState` & compact outcome-aware `action_history` (replaces unbounded chat logs)
2. Role-scoped context isolation (`manager` planning/extracting vs `executor` atomic rescue)
3. On-demand `AppCardRegistry` + bounded cross-run `PersistentAppMemory` (`~/.hmjev/app_memory.json`)
4. Priority-ladder `ContextBudgetController` preventing context-window exhaustion on small or long-horizon runs
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.models import NormalizedScreen, StepTrace

DEFAULT_APP_MEMORY_PATH = Path.home() / ".hmjev" / "app_memory.json"
DEFAULT_APP_CARDS_DIR = Path.home() / ".hmjev" / "app_cards"

# Lightweight built-in HarmonyOS App Cards (loaded ONLY when foreground matches)
BUILTIN_APP_CARDS: dict[str, str] = {
    "com.huawei.hmos.settings": (
        "搜索入口在顶部 searchMenuButton；「关于本机」常位于列表底部或通过设置内搜索直达。"
    ),
    "com.huawei.hmos.notepad": (
        "首次启动弹窗先点「同意」；新建笔记点「createNote」；遇到版本提示先关闭再输入正文。"
    ),
    "com.hexin.hmn.sjcg": (
        "底部 Tab 可切换「行情」，顶部搜索图标/搜索栏可直接检索股票代码或名称。"
    ),
    "com.ss.hm.ugc.aweme": (
        "在推荐/首页视频流中用 SCROLL_DOWN 切下一条视频，配合 WAIT(秒数) 停留浏览。"
    ),
    "com.xunmeng.pinduoduo.hos": (
        "顶部搜索栏点击后可直接输入商品关键词并提交搜索；浏览详情查看价格后用 BACK 返回结果页。"
    ),
}

_SENSITIVE_TIP_RE = re.compile(
    r"(password|passwd|pwd|secret|token|cookie|验证码|银行卡|身份证|密码|余额|密钥)",
    re.IGNORECASE,
)


DEFAULT_CONTEXT_WINDOW_TOKENS = 8192


def resolve_context_char_budget(context_window_tokens: int | None = None) -> int:
    """Convert LLM context_window (tokens, default 8192) into a safe user-prompt char cap."""
    tokens = context_window_tokens
    if tokens is None:
        raw = os.getenv("HMJEV_CONTEXT_WINDOW", "").strip()
        if raw.isdigit() and int(raw) > 0:
            tokens = int(raw)
    if tokens is None or tokens <= 0:
        tokens = DEFAULT_CONTEXT_WINDOW_TOKENS
    # Reserve space for system prompt (~700 tok), optional vision image (~1200 tok), and output (1024 tok)
    usable_tokens = max(900, int(tokens * 0.48) - 1200)
    return max(2200, min(usable_tokens * 2, 16000))


def compact_plan_steps_for_llm(
    plan_steps: list[dict[str, Any]] | None,
    *,
    role: str = "manager",
    max_done_keep: int = 1,
) -> list[dict[str, Any]] | None:
    """Fold early completed plan steps whose facts are already persisted in WorkingMemory."""
    if not plan_steps:
        return None
    if role == "executor":
        active = [s for s in plan_steps if s.get("status") == "in_progress"]
        pending = [s for s in plan_steps if s.get("status") == "pending"][:1]
        trimmed = active + pending
        return trimmed or plan_steps[-2:]

    done_steps = [s for s in plan_steps if s.get("status") in {"done", "skipped"}]
    rest = [s for s in plan_steps if s.get("status") not in {"done", "skipped"}]
    kept_done = done_steps[-max_done_keep:] if max_done_keep > 0 else []
    return kept_done + rest


def format_action_history_for_llm(
    steps: list[StepTrace],
    *,
    limit: int = 5,
    current_screen: NormalizedScreen | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic outcome-aware action history with observation IDs and screen deltas."""
    if not steps or limit <= 0:
        return []
    obs_ids: dict[str, str] = {}

    def _obs_tag(fp: str) -> str:
        if not fp:
            return ""
        if fp not in obs_ids:
            obs_ids[fp] = f"o{len(obs_ids) + 1}"
        return obs_ids[fp]

    for s_all in steps:
        _obs_tag(s_all.screen_fingerprint)
    if current_screen is not None:
        _obs_tag(current_screen.fingerprint)

    out: list[dict[str, Any]] = []
    start_idx = max(0, len(steps) - limit)
    for i in range(start_idx, len(steps)):
        s = steps[i]
        entry: dict[str, Any] = {
            "step": s.step,
            "src": s.action.source,
            "act": s.action.action.value,
            "ok": s.executed,
        }
        if s.action.target_index is not None:
            entry["idx"] = s.action.target_index
        if s.target_label:
            entry["target"] = s.target_label[:18]
        if s.action.text:
            entry["text"] = s.action.text[:32]
        if s.action.bundle_name:
            entry["bundle"] = s.action.bundle_name

        has_next = i + 1 < len(steps)
        next_fp = (
            steps[i + 1].screen_fingerprint
            if has_next
            else (current_screen.fingerprint if current_screen is not None else "")
        )
        next_cnt = (
            steps[i + 1].element_count
            if has_next
            else (len(current_screen.elements) if current_screen is not None else None)
        )
        next_bnd = (
            steps[i + 1].foreground_bundle
            if has_next
            else (current_screen.foreground_bundle if current_screen is not None else "")
        )
        o_prev = _obs_tag(s.screen_fingerprint)
        o_next = _obs_tag(next_fp)
        if o_prev and o_next:
            entry["obs"] = f"{o_prev}->{o_next}"
        if next_fp and s.action.action.value != "WAIT":
            if next_bnd and s.foreground_bundle and next_bnd != s.foreground_bundle:
                entry["delta"] = f"app:{next_bnd.split('.')[-1]}"
            elif next_fp == s.screen_fingerprint:
                entry["delta"] = "same"
            elif next_cnt is not None:
                entry["delta"] = f"el:{s.element_count}->{next_cnt}"

        if s.error:
            entry["err"] = str(s.error)[:60]
        elif s.action.source == "llm" and s.action.note:
            clean = re.sub(r"\s*\[[^\]]+\]\s*$", "", s.action.note).strip()
            if clean:
                entry["note"] = clean[:56]
        out.append(entry)
    return out


class AppCardRegistry:
    """Loads built-in and user-supplied per-app guidance cards (`~/.hmjev/app_cards/`)."""

    def __init__(self, cards_dir: Path | None = None) -> None:
        if cards_dir is not None:
            self.cards_dir = cards_dir
        else:
            env_dir = os.getenv("HMJEV_APP_CARDS_DIR", "").strip()
            self.cards_dir = Path(env_dir).expanduser() if env_dir else DEFAULT_APP_CARDS_DIR
        self._custom_cache: dict[str, str] = {}

    def get_card(self, bundle_name: str) -> str | None:
        bundle = (bundle_name or "").strip()
        if not bundle:
            return None
        if bundle in self._custom_cache:
            return self._custom_cache[bundle] or None

        # Check user override files (.txt, .md, .json) under ~/.hmjev/app_cards/
        for ext in (".txt", ".md", ".json"):
            cand = self.cards_dir / f"{bundle}{ext}"
            try:
                if cand.is_file():
                    raw = cand.read_text(encoding="utf-8").strip()
                    if ext == ".json":
                        data = json.loads(raw)
                        if isinstance(data, dict):
                            raw = str(data.get("hint") or data.get("summary") or "").strip()
                    if raw:
                        compact = " ".join(raw.split())[:160]
                        self._custom_cache[bundle] = compact
                        return compact
            except Exception:
                continue

        self._custom_cache[bundle] = ""
        return BUILTIN_APP_CARDS.get(bundle)


class PersistentAppMemory:
    """Bounded cross-run per-bundle structural memory (`~/.hmjev/app_memory.json`)."""

    def __init__(
        self,
        memory_path: Path | None = None,
        *,
        max_bundles: int = 32,
        max_notes_per_bundle: int = 3,
    ) -> None:
        self.memory_path_override = memory_path
        self.max_bundles = max_bundles
        self.max_notes_per_bundle = max_notes_per_bundle

    def _resolve_path(self) -> Path:
        if self.memory_path_override is not None:
            return self.memory_path_override
        env_p = os.getenv("HMJEV_APP_MEMORY_PATH", "").strip()
        return Path(env_p).expanduser() if env_p else DEFAULT_APP_MEMORY_PATH

    def _load(self) -> dict[str, list[str]]:
        path = self._resolve_path()
        try:
            if not path.is_file():
                return {}
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return {}
            cleaned: dict[str, list[str]] = {}
            for k, v in data.items():
                if isinstance(k, str) and isinstance(v, list):
                    cleaned[k] = [str(x).strip()[:80] for x in v if str(x).strip()][: self.max_notes_per_bundle]
            return cleaned
        except Exception:
            return {}

    def get_notes(self, bundle_name: str) -> list[str]:
        if not bundle_name:
            return []
        return self._load().get(bundle_name, [])

    def record_note(self, bundle_name: str, note: str) -> None:
        clean_b = (bundle_name or "").strip()
        clean_n = " ".join(str(note or "").split()).strip()
        if not clean_b or not clean_n or len(clean_n) < 4:
            return
        if _SENSITIVE_TIP_RE.search(clean_n):
            return
        clean_n = clean_n[:80]

        data = self._load()
        notes = [n for n in data.pop(clean_b, []) if n != clean_n]
        notes.append(clean_n)
        data[clean_b] = notes[-self.max_notes_per_bundle :]
        while len(data) > self.max_bundles:
            oldest_key = next(iter(data))
            data.pop(oldest_key, None)

        path = self._resolve_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass


@dataclass
class MobileAgentState:
    """Mobilerun-aligned bounded state passed to System Two (LLM) per step."""

    mode: str
    goal: str
    role: str
    step_number: int
    foreground_bundle: str
    screen_state: str
    action_history: list[dict[str, Any]] = field(default_factory=list)
    installed_apps: list[str] | None = None
    hybrid_hint: str = ""
    working_memory: list[str] | None = None
    plan_steps: list[dict[str, Any]] | None = None
    app_hints: list[str] = field(default_factory=list)
    session_summary: str = ""
    needs_visual_fallback: bool = False


def fit_context_to_budget(
    *,
    goal: str,
    screen_state: str,
    recent_actions: list[dict[str, Any]],
    installed_apps: list[str] | None = None,
    hybrid_hint: str = "",
    working_memory: list[str] | None = None,
    plan_steps: list[dict[str, Any]] | None = None,
    app_hints: list[str] | None = None,
    session_summary: str = "",
    max_chars: int = 6500,
) -> dict[str, Any]:
    """Progressively compact low-priority context layers until total prompt stays under `max_chars`."""
    apps = list(installed_apps) if installed_apps else None
    p_steps = list(plan_steps) if plan_steps else None
    hist = list(recent_actions[-5:]) if recent_actions else []
    mem = list(working_memory) if working_memory else None
    hints = list(app_hints) if app_hints else None
    sess = session_summary.strip()
    scr = screen_state

    def _estimate_size() -> int:
        total = len(goal) + len(hybrid_hint) + len(scr) + len(sess) + 120
        if apps:
            total += sum(len(a) + 2 for a in apps)
        if p_steps:
            total += len(json.dumps(p_steps, ensure_ascii=False))
        if hist:
            total += len(json.dumps(hist, ensure_ascii=False))
        if mem:
            total += len(json.dumps(mem, ensure_ascii=False))
        if hints:
            total += sum(len(h) + 4 for h in hints)
        return total

    # Tier 1: trim installed apps list first (rarely needed inside an app)
    if _estimate_size() > max_chars and apps and len(apps) > 8:
        apps = apps[:8]
    if _estimate_size() > max_chars and apps and not ("app_drift" in hybrid_hint or "launch" in hybrid_hint.lower()):
        apps = None

    # Tier 2: collapse completed PlanSteps beyond active step
    if _estimate_size() > max_chars and p_steps:
        p_steps = compact_plan_steps_for_llm(p_steps, role="executor", max_done_keep=0)

    # Tier 3: shrink action history sliding window
    if _estimate_size() > max_chars and len(hist) > 2:
        hist = hist[-2:]

    # Tier 4: bound screen element lines, but spread the remaining budget across the
    # whole screen instead of keeping only the top 18 interactive rows. State-bearing
    # rows (selected/checked/input), numeric/date rows, and short prompt hints are
    # preserved first so the Manager can still see in-progress form/dialog state.
    if _estimate_size() > max_chars:
        lines = scr.splitlines()
        if len(lines) > 12:
            header = [ln for ln in lines if not ln.lstrip().startswith("[")]
            indexed_body = [
                (idx, ln) for idx, ln in enumerate(lines) if ln.lstrip().startswith("[")
            ]
            if len(indexed_body) > 30:
                def _line_label(ln: str) -> str:
                    m = re.search(r'"([^"]*)"', ln)
                    return m.group(1) if m else ln

                def _is_state_hint_row(ln: str) -> bool:
                    low = ln.lower()
                    label = _line_label(ln)
                    return bool(
                        "selected" in low
                        or "checked" in low
                        or "(input" in low
                        or any(
                            key in label
                            for key in (
                                "请选择", "请确认", "请填写", "请输入",
                                "已选", "入住", "离店",
                                "确定", "完成", "取消", "加载", "失败",
                            )
                        )
                    )

                def _sample_rows(rows: list[tuple[int, str]], cap: int) -> list[int]:
                    if cap <= 0 or not rows:
                        return []
                    if len(rows) <= cap:
                        return [i for i, _ in rows]
                    tail_n = min(max(1, cap // 4), len(rows) // 3)
                    head_n = min(max(1, cap // 3), len(rows) - tail_n)
                    mid_n = max(0, cap - head_n - tail_n)
                    picked = [i for i, _ in rows[:head_n]]
                    if mid_n > 0:
                        mid = rows[head_n : len(rows) - tail_n]
                        if len(mid) <= mid_n:
                            picked.extend(i for i, _ in mid)
                        else:
                            step_n = len(mid) / float(mid_n)
                            picked.extend(mid[int(k * step_n)][0] for k in range(mid_n))
                    if tail_n > 0:
                        picked.extend(i for i, _ in rows[-tail_n:])
                    return picked

                state_rows = [(i, ln) for i, ln in indexed_body if _is_state_hint_row(ln)]
                numeric_rows = [
                    (i, ln) for i, ln in indexed_body
                    if not _is_state_hint_row(ln) and re.search(r"\d", _line_label(ln))
                ]
                other_rows = [
                    (i, ln) for i, ln in indexed_body
                    if not _is_state_hint_row(ln) and not re.search(r"\d", _line_label(ln))
                ]
                chosen_idx = _sample_rows(state_rows, min(16, max(4, len(state_rows))))
                remaining = max(0, 40 - len(chosen_idx))
                chosen_idx.extend(_sample_rows(numeric_rows, remaining))
                remaining = max(0, 40 - len(chosen_idx))
                chosen_idx.extend(_sample_rows(other_rows, remaining))
                chosen_set = set(chosen_idx)
                chosen_lines = [
                    ln for idx, ln in indexed_body if idx in chosen_set
                ]
                scr = "\n".join(header + chosen_lines)

    # Tier 5: bound WorkingMemory / session summary / app hints as last resort
    if _estimate_size() > max_chars and mem and len(mem) > 6:
        mem = mem[-6:]
    if _estimate_size() > max_chars and hints:
        hints = hints[:1]
    if _estimate_size() > max_chars and len(sess) > 220:
        sess = sess[-220:]

    return {
        "screen_state": scr,
        "recent_actions": hist,
        "installed_apps": apps,
        "working_memory": mem,
        "plan_steps": p_steps,
        "app_hints": hints,
        "session_summary": sess,
    }


class MobileContextManager:
    """Orchestrates Mobilerun-aligned state assembly, App Cards, Shared Memory, and window budgeting."""

    def __init__(
        self,
        *,
        context_window: int | None = None,
        cards_dir: Path | None = None,
        app_memory_path: Path | None = None,
        enable_persistent_memory: bool = True,
    ) -> None:
        self.context_window = context_window
        self.max_prompt_chars = resolve_context_char_budget(context_window)
        self.app_cards = AppCardRegistry(cards_dir=cards_dir)
        self.app_memory = PersistentAppMemory(memory_path=app_memory_path)
        self.enable_persistent_memory = enable_persistent_memory

    def get_bundle_hints(self, bundle_name: str) -> list[str]:
        hints: list[str] = []
        card = self.app_cards.get_card(bundle_name)
        if card:
            hints.append(f"[AppCard] {card}")
        if self.enable_persistent_memory:
            for note in self.app_memory.get_notes(bundle_name)[-2:]:
                hints.append(f"[Learned] {note}")
        return hints

    def learn_from_step(self, bundle_name: str, step_result: str) -> None:
        if not self.enable_persistent_memory:
            return
        # Only persist structural navigation tips rather than ephemeral quotes/numbers
        if any(k in step_result for k in ("入口", "按钮", "搜索", "底部", "弹窗", "返回", "Tab", "菜单")):
            self.app_memory.record_note(bundle_name, step_result)

    def prepare_llm_state(
        self,
        *,
        mode: str,
        goal: str,
        screen: NormalizedScreen,
        steps: list[StepTrace],
        installed_apps: list[str] | None,
        launcher_bundles: frozenset[str],
        expected_app_bundles: set[str] | None = None,
        hybrid_hint: str = "",
        working_memory: list[str] | None = None,
        plan_steps: list[dict[str, Any]] | None = None,
        role: str = "executor",
        session_summary: str = "",
    ) -> MobileAgentState:
        fg = screen.foreground_bundle or ""
        on_launcher = not fg or fg in launcher_bundles
        drifted = bool(expected_app_bundles and fg and fg not in expected_app_bundles)
        needs_apps = bool(
            installed_apps
            and (
                on_launcher
                or drifted
                or not plan_steps
                or "app_drift" in hybrid_hint
                or "launch" in hybrid_hint.lower()
            )
        )
        gated_apps = list(installed_apps[:20]) if needs_apps and installed_apps else None

        include_bounds = bool(screen.needs_visual_fallback or mode == "audit")
        screen_state = screen.to_prompt_state(
            max_elements=120,
            include_bounds=include_bounds,
            include_id=False,
            max_text_len=64,
            deduplicate_pipe=True,
            include_zone=not include_bounds,
        )
        hist_limit = 5 if role == "manager" else 3
        compact_hist = format_action_history_for_llm(steps, limit=hist_limit, current_screen=screen)
        compact_plan = compact_plan_steps_for_llm(plan_steps, role=role, max_done_keep=1)
        app_hints = self.get_bundle_hints(fg)

        fitted = fit_context_to_budget(
            goal=goal,
            screen_state=screen_state,
            recent_actions=compact_hist,
            installed_apps=gated_apps,
            hybrid_hint=hybrid_hint,
            working_memory=working_memory,
            plan_steps=compact_plan,
            app_hints=app_hints,
            session_summary=session_summary,
            max_chars=self.max_prompt_chars,
        )
        return MobileAgentState(
            mode=mode,
            goal=goal,
            role=role,
            step_number=len(steps) + 1,
            foreground_bundle=fg,
            screen_state=fitted["screen_state"],
            action_history=fitted["recent_actions"],
            installed_apps=fitted["installed_apps"],
            hybrid_hint=hybrid_hint,
            working_memory=fitted["working_memory"],
            plan_steps=fitted["plan_steps"],
            app_hints=fitted["app_hints"] or [],
            session_summary=fitted["session_summary"],
            needs_visual_fallback=screen.needs_visual_fallback,
        )
