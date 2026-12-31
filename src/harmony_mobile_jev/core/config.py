"""Configuration loading and persistence for `hmjev` (`~/.hmjev/config.json` + `.env`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path.home() / ".hmjev" / "config.json"

# Mapping from config.json keys to environment variables used across the package.
CONFIG_TO_ENV: dict[str, str] = {
    "brain": "HMJEV_BRAIN",
    "driver": "HARMONY_DRIVER",
    "serial": "HARMONY_DEVICE_SERIAL",
    "typesafe_api_key": "TYPESAFE_API_KEY",
    "jev_base_url": "JEV_BASE_URL",
    "jev_model": "JEV_MODEL",
    "llm_provider": "LLM_PROVIDER",
    "llm_base_url": "LLM_BASE_URL",
    "llm_model": "LLM_MODEL",
    "llm_api_key": "LLM_API_KEY",
    "vision": "HMJEV_VISION",
    "max_steps": "HMJEV_MAX_STEPS",
    "hybrid_conf": "HMJEV_HYBRID_CONF",
    "context_window": "HMJEV_CONTEXT_WINDOW",
    "jev_min_confidence": "HMJEV_JEV_MIN_CONF",
    "checklist_mode": "HMJEV_CHECKLIST_MODE",
    "speculative": "HMJEV_SPECULATIVE",
    "speculative_max_steps": "HMJEV_SPECULATIVE_MAX_STEPS",
    "danger_keywords": "HMJEV_DANGER_KEYWORDS",
    "danger_policy": "HMJEV_DANGER_POLICY",
    # Latency-experiment switches (all default off; see runtime/executor_backends.py)
    "jev_ranking_cache": "HMJEV_JEV_RANKING_CACHE",
    "jev_mismatch_fallback": "HMJEV_JEV_MISMATCH_FALLBACK",
    "jev_reuse": "HMJEV_JEV_REUSE",
    "jev_reuse_max": "HMJEV_JEV_REUSE_MAX",
    "jev_single_choice": "HMJEV_JEV_SINGLE_CHOICE",
    "jev_max_candidates": "HMJEV_JEV_MAX_CANDIDATES",
    "jev_max_elements": "HMJEV_JEV_MAX_ELEMENTS",
    "jev_no_public": "HMJEV_JEV_NO_PUBLIC",
    "router": "HMJEV_ROUTER",
    "router_literal_direct": "HMJEV_ROUTER_LITERAL_DIRECT",
    "settle_reobserve_sec": "HMJEV_SETTLE_REOBSERVE_SEC",
    "audit_focus": "HMJEV_AUDIT_FOCUS",
    "audit_scenario_prompts": "HMJEV_AUDIT_SCENARIO_PROMPTS",
}

DEFAULT_DANGER_KEYWORDS: tuple[str, ...] = (
    "支付",
    "付款",
    "立即下单",
    "确认订单",
    "删除",
    "注销",
    "解绑",
    "恢复出厂",
    "清除数据",
)
DANGER_POLICIES: tuple[str, ...] = ("block", "record_only")

BRAIN_MODE_OPTIONS: tuple[dict[str, str], ...] = (
    {
        "id": "hybrid",
        "title": "Manager–Jev 紧反馈混合模式（推荐）",
        "badge": "Recommended",
        "summary": "LLM Manager 每拍重评并下发原子指令，Jev 单动作定位执行；Jev 弃权/故障自动回退 LLM 执行器",
    },
    {
        "id": "jev",
        "title": "纯 Jev 模式（System One）",
        "badge": "Fast & Low-Cost",
        "summary": "全程仅调用 Jev 决策模型，百毫秒级响应、极低 Token 成本，适合高频常规操作",
    },
    {
        "id": "llm",
        "title": "纯 LLM 模式（System Two）",
        "badge": "Reasoning",
        "summary": "同一 Manager 循环，无 Jev 时由 LLM 直接输出单动作 / VLM 兜底，适合强语义推理任务",
    },
)

JEV_PRESETS: tuple[dict[str, str], ...] = (
    {
        "id": "bocha",
        "label": "Bocha Jev (bocha-jev-v1)",
        "base_url": "https://jev.bocha.cn/v1/systemone",
        "model": "bocha-jev-v1",
    },
    {
        "id": "typesafe",
        "label": "TypeSafe Official (jev-1.14.0)",
        "base_url": "https://api.typesafe.ai/v1/systemone",
        "model": "jev-1.14.0",
    },
    {
        "id": "local",
        "label": "Local Jev Server (127.0.0.1:8090)",
        "base_url": "http://127.0.0.1:8090/v1/systemone",
        "model": ".",
    },
    {
        "id": "custom",
        "label": "自定义 Jev Endpoint",
        "base_url": "",
        "model": "",
    },
)

LLM_PRESETS: tuple[dict[str, str], ...] = (
    {
        "id": "claude_local",
        "label": "自动读取 ~/.claude/settings.json",
        "provider": "anthropic",
        "base_url": "",
        "model": "",
    },
    {
        "id": "minimax",
        "label": "MiniMax (Anthropic 兼容)",
        "provider": "anthropic",
        "base_url": "https://api.minimaxi.com/anthropic",
        "model": "MiniMax-M4",
    },
    {
        "id": "anthropic",
        "label": "Anthropic Official (Claude)",
        "provider": "anthropic",
        "base_url": "https://api.anthropic.com",
        "model": "claude-3-5-sonnet-latest",
    },
    {
        "id": "openai",
        "label": "OpenAI (gpt-4o-mini)",
        "provider": "openai",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
    },
    {
        "id": "deepseek",
        "label": "DeepSeek (OpenAI 兼容)",
        "provider": "openai",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
    },
    {
        "id": "custom",
        "label": "自定义 OpenAI / Anthropic 兼容接口",
        "provider": "openai",
        "base_url": "",
        "model": "",
    },
)


def get_config_path() -> Path:
    """Resolve user config path, respecting `HMJEV_CONFIG_PATH` override."""
    override = os.getenv("HMJEV_CONFIG_PATH")
    return Path(override).expanduser() if override else DEFAULT_CONFIG_PATH


def load_user_config(config_path: Path | None = None) -> dict[str, Any]:
    """Read persisted JSON configuration if present and valid."""
    path = config_path or get_config_path()
    try:
        if not path.is_file():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_user_config(data: dict[str, Any], config_path: Path | None = None) -> Path:
    """Persist configuration keys into `~/.hmjev/config.json`."""
    path = config_path or get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = {k: v for k, v in data.items() if v is not None and v != "" and v != {}}
    path.write_text(
        json.dumps(cleaned, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def load_dotenv_into_env(filenames: tuple[str, ...] = (".env.local", ".env")) -> list[Path]:
    """Load `.env.local` / `.env` without overriding existing environment variables."""
    loaded: list[Path] = []
    for fname in filenames:
        p = Path(fname)
        if not p.is_file():
            continue
        for raw_line in p.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v
        loaded.append(p)
    return loaded


def apply_runtime_config(
    *,
    dotenv_files: tuple[str, ...] = (".env.local", ".env"),
    config_path: Path | None = None,
) -> tuple[list[Path], Path | None]:
    """Load `.env*` then `~/.hmjev/config.json` defaults into `os.environ`.

    Precedence (highest to lowest):
      CLI flags > shell env vars > `.env.local` / `.env` > `~/.hmjev/config.json`.
    """
    loaded_envs = load_dotenv_into_env(dotenv_files)
    cfg_file = config_path or get_config_path()
    cfg = load_user_config(cfg_file)
    for cfg_key, env_key in CONFIG_TO_ENV.items():
        if cfg_key not in cfg or env_key in os.environ:
            continue
        val = cfg[cfg_key]
        if isinstance(val, bool):
            os.environ[env_key] = "true" if val else "false"
        elif isinstance(val, (list, tuple)):
            joined = ",".join(str(x).strip() for x in val if str(x).strip())
            if joined:
                os.environ[env_key] = joined
        elif isinstance(val, dict):
            if val:
                os.environ[env_key] = json.dumps(val, ensure_ascii=False)
        elif val is not None and str(val) != "":
            os.environ[env_key] = str(val)
    try:
        cfg_exists = cfg_file.is_file()
    except Exception:
        cfg_exists = False
    return loaded_envs, (cfg_file if cfg_exists else None)


def mask_secret(value: str | None) -> str:
    """Return a masked representation of an API key for terminal status output."""
    if not value:
        return "(not set)"
    v = value.strip()
    if len(v) <= 8 or v.startswith("your_"):
        return "(not set)" if v.startswith("your_") else "****"
    return f"{v[:4]}...{v[-4:]}"
