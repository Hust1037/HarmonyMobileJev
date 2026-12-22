"""App Cards, persistent per-app structural memory, and bounded MobileAgentState."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_APP_MEMORY_PATH = Path.home() / ".hmjev" / "app_memory.json"
DEFAULT_APP_CARDS_DIR = Path.home() / ".hmjev" / "app_cards"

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
_TRANSIENT_TASK_STATE_RE = re.compile(
    r"(?:已完成|已复制|已到剪贴板|已打开|直接用\s*OPEN_APP|直接打开|无需再次|准备就绪)",
    re.IGNORECASE,
)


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
            return self._custom_cache[bundle] or BUILTIN_APP_CARDS.get(bundle)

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

    def _load(self, *, strict: bool = False) -> dict[str, list[str]]:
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
                    valid = [
                        str(x).strip()[:80]
                        for x in v
                        if str(x).strip()
                        and not _SENSITIVE_TIP_RE.search(str(x))
                        and not _TRANSIENT_TASK_STATE_RE.search(str(x))
                    ]
                    cleaned[k] = valid[-self.max_notes_per_bundle :]
            return cleaned
        except Exception:
            if strict:
                raise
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
        if _SENSITIVE_TIP_RE.search(clean_n) or _TRANSIENT_TASK_STATE_RE.search(clean_n):
            return
        clean_n = clean_n[:80]

        try:
            data = self._load(strict=True)
        except Exception:
            return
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
