"""Bounded multi-run session persistence & rolling compaction (`HarmonyChatSession`).

Automatically preserves cross-turn working memory and a bounded rolling summary
across consecutive `hmjev run` invocations (`~/.hmjev/session.json` by default),
preventing context-window exhaustion over long multi-step / multi-command workflows.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..cognition.router import WorkingMemory
from ..core.intent import extract_target_app_names
from ..core.models import RunResult

_CONTINUATION_RE = re.compile(
    r"(?:继续|接着|顺便|再(?:看|查|搜|点|发|写|打开)|刚才|上面|下面|向下|向上|左滑|右滑|"
    r"返回|上一页|之前|上一个|上次|那个|这些|把结果|它|"
    r"\b(?:continue|again|previous|last|then|that|it|follow\s*up|scroll|back)\b)",
    re.IGNORECASE,
)

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent

DEFAULT_SESSION_PATH = Path.home() / ".hmjev" / "session.json"
DEFAULT_SESSION_TTL_SEC = 12 * 3600.0


def resolve_session_path(session_path: Path | None = None) -> Path:
    if session_path is not None:
        return session_path
    env_path = os.getenv("HMJEV_SESSION_PATH", "").strip()
    if env_path:
        return Path(env_path).expanduser()
    return DEFAULT_SESSION_PATH


def _read_session_payload(path: Path, ttl_sec: float = DEFAULT_SESSION_TTL_SEC) -> dict[str, Any] | None:
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    updated_at = float(data.get("updated_at") or 0.0)
    if ttl_sec > 0 and updated_at > 0 and (time.time() - updated_at) > ttl_sec:
        return None
    return data


def load_session_snapshot(
    session_path: Path | None = None,
    *,
    ttl_sec: float = DEFAULT_SESSION_TTL_SEC,
) -> dict[str, Any] | None:
    """Read-only summary of persisted cross-run session state for CLI status display."""
    return _read_session_payload(resolve_session_path(session_path), ttl_sec=ttl_sec)


@dataclass
class HarmonyChatSession:
    """Persistent bounded multi-run session with O(1) rolling LLM context."""

    agent: HarmonyMobileJevAgent
    max_recent_turns: int = 3
    max_summary_chars: int = 360
    session_path: Path | None = None
    enable_persistence: bool = True
    session_ttl_sec: float = DEFAULT_SESSION_TTL_SEC
    session_memory: WorkingMemory = field(default_factory=lambda: WorkingMemory(max_items=12))
    recent_turns: list[dict[str, Any]] = field(default_factory=list)
    rolling_summary: str = ""
    turns_executed: int = 0
    updated_at: float = 0.0

    def __post_init__(self) -> None:
        explicit_path = self.session_path is not None or bool(os.getenv("HMJEV_SESSION_PATH", "").strip())
        is_mock_driver = type(getattr(self.agent, "driver", None)).__name__ == "MockHarmonyDriver"
        if not self.enable_persistence or (is_mock_driver and not explicit_path):
            self._resolved_session_path: Path | None = None
            return
        self._resolved_session_path = resolve_session_path(self.session_path)
        self.load()

    def load(self) -> bool:
        """Load persisted session turns, rolling summary, and working memory if fresh."""
        if self._resolved_session_path is None:
            return False
        data = _read_session_payload(self._resolved_session_path, ttl_sec=self.session_ttl_sec)
        if not data:
            return False
        self.rolling_summary = str(data.get("rolling_summary") or "")[: self.max_summary_chars]
        self.turns_executed = int(data.get("turns_executed") or 0)
        self.updated_at = float(data.get("updated_at") or 0.0)
        raw_turns = data.get("recent_turns")
        if isinstance(raw_turns, list):
            self.recent_turns = [t for t in raw_turns if isinstance(t, dict)][-self.max_recent_turns :]
        raw_mem = data.get("memory")
        if isinstance(raw_mem, list):
            self.session_memory = WorkingMemory(max_items=self.session_memory.max_items)
            self.session_memory.update([str(x) for x in raw_mem])
        return True

    def save(self) -> None:
        """Persist bounded session state to disk so subsequent `hmjev run` calls inherit it."""
        if self._resolved_session_path is None:
            return
        self.updated_at = time.time()
        payload = {
            "version": 1,
            "updated_at": self.updated_at,
            "turns_executed": self.turns_executed,
            "rolling_summary": self.rolling_summary[: self.max_summary_chars],
            "recent_turns": self.recent_turns[-self.max_recent_turns :],
            "memory": self.session_memory.snapshot(),
        }
        try:
            self._resolved_session_path.parent.mkdir(parents=True, exist_ok=True)
            self._resolved_session_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _roll_turns(self, keep_recent: int) -> int:
        if len(self.recent_turns) <= keep_recent:
            return 0
        to_fold = self.recent_turns[:-keep_recent] if keep_recent > 0 else list(self.recent_turns)
        self.recent_turns = self.recent_turns[-keep_recent:] if keep_recent > 0 else []
        snippets: list[str] = []
        if self.rolling_summary:
            snippets.append(self.rolling_summary)
        for t in to_fold:
            status = "OK" if t.get("success") else "STOP"
            goal_s = str(t.get("goal", ""))[:28]
            out_s = str(t.get("outcome", ""))[:40]
            part = f"#{t.get('turn')}[{status}] {goal_s}"
            if out_s:
                part += f"->{out_s}"
            snippets.append(part)
        joined = " ; ".join(s for s in snippets if s)
        if len(joined) > self.max_summary_chars:
            joined = ".." + joined[-(self.max_summary_chars - 2) :]
        self.rolling_summary = joined
        return len(to_fold)

    def build_session_context(self) -> str:
        """Render a compact bounded context summary of prior turns for the next goal."""
        parts: list[str] = []
        if self.rolling_summary:
            parts.append(f"Earlier: {self.rolling_summary}")
        if self.recent_turns:
            recent_strs = [
                f"T{t['turn']}({'OK' if t['success'] else 'STOP'}): {str(t['goal'])[:32]} => {str(t['outcome'])[:48]}"
                for t in self.recent_turns
            ]
            parts.append("RecentTurns: " + " | ".join(recent_strs))
        return " || ".join(parts)

    def compact(self) -> str:
        """Manually compact all older turns into `rolling_summary`, freeing prompt budget."""
        folded = self._roll_turns(keep_recent=1 if len(self.recent_turns) > 1 else 0)
        self.save()
        return (
            f"Compacted {folded} turn(s); summary={len(self.rolling_summary)} chars, "
            f"memory={len(self.session_memory.items)} item(s)"
        )

    def clear(self) -> None:
        self.recent_turns.clear()
        self.rolling_summary = ""
        self.session_memory = WorkingMemory(max_items=self.session_memory.max_items)
        self.turns_executed = 0
        self.updated_at = 0.0
        if self._resolved_session_path is not None:
            try:
                if self._resolved_session_path.is_file():
                    self._resolved_session_path.unlink()
            except Exception:
                pass

    def should_inherit_context(self, new_goal: str) -> bool:
        """Scope cross-run memory to related/follow-up tasks so unrelated tasks stay clean."""
        if not (self.recent_turns or self.rolling_summary or self.session_memory.items):
            return False
        clean_new = new_goal.strip()
        # Re-running the exact same standalone goal should not inherit stale extracted answers
        if self.recent_turns and clean_new == str(self.recent_turns[-1].get("goal", "")).strip():
            return False
        if _CONTINUATION_RE.search(clean_new):
            return True
        new_apps = {a.lower() for a in extract_target_app_names(clean_new)}
        if not new_apps:
            return False
        prev_apps: set[str] = set()
        if self.recent_turns:
            prev_apps = {a.lower() for a in extract_target_app_names(str(self.recent_turns[-1].get("goal", "")))}
        return bool(new_apps & prev_apps)

    def run_turn(self, user_goal: str, *, start_bundle: str | None = None) -> RunResult:
        clean_goal = user_goal.strip()
        inherit = self.should_inherit_context(clean_goal)
        if not inherit:
            self.recent_turns.clear()
            self.rolling_summary = ""
            self.session_memory = WorkingMemory(max_items=self.session_memory.max_items)
        self.turns_executed += 1
        ctx_str = self.build_session_context() if inherit else ""
        mem_snapshot = self.session_memory.snapshot() if inherit else []

        res = self.agent.run_goal(
            goal=clean_goal,
            start_bundle=start_bundle,
            initial_memory=mem_snapshot,
            session_summary=ctx_str,
        )

        # Pull back updated working memory accumulated during the goal run
        updated_mem = getattr(self.agent, "_last_run_memory", None)
        if isinstance(updated_mem, list) and updated_mem:
            self.session_memory.update([str(x) for x in updated_mem])

        outcome = ""
        if res.steps:
            last_note = (res.steps[-1].action.note or "").strip()
            outcome = last_note[:80] if last_note else res.stop_reason
        else:
            outcome = res.stop_reason

        self.recent_turns.append({
            "turn": self.turns_executed,
            "goal": clean_goal,
            "success": res.success,
            "outcome": outcome,
            "steps": len(res.steps),
        })
        self._roll_turns(keep_recent=self.max_recent_turns)
        self.save()
        return res
