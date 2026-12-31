"""Shared configuration service for both TUI (`hmjev setup`) and Web (`hmjev ui`)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ..cognition.jev_client import JevClientError, TypeSafeJevClient, make_choice, resolve_jev_api_key
from ..cognition.llm_client import GenerativeLLMClient, LLMClientError, load_claude_settings_env
from ..core.config import (
    BRAIN_MODE_OPTIONS,
    JEV_PRESETS,
    LLM_PRESETS,
    get_config_path,
    load_user_config,
    mask_secret,
    save_user_config,
)
from ..execution.drivers.hdc_driver import HdcUitestDriver, resolve_hdc_bin
from ..runtime.audit_scenarios import (
    AUDIT_SCENARIO_META,
    get_default_scenario_focus_map,
    normalize_scenario_name,
)

VALID_SETUP_BRAINS = ("hybrid", "jev", "llm")


def list_online_devices() -> dict[str, Any]:
    hdc_bin = resolve_hdc_bin()
    try:
        devices = HdcUitestDriver.list_devices(hdc_bin)
        return {"ok": True, "hdc_bin": hdc_bin, "devices": devices}
    except Exception as exc:
        return {"ok": False, "hdc_bin": hdc_bin, "devices": [], "error": str(exc)}


def get_setup_snapshot(config_path: Path | None = None) -> dict[str, Any]:
    """Return current sanitized configuration + presets + environment detections."""
    cfg_path = config_path or get_config_path()
    saved = load_user_config(cfg_path)
    claude_env = load_claude_settings_env()

    raw_jev_key = str(saved.get("typesafe_api_key") or os.getenv("TYPESAFE_API_KEY") or "").strip()
    if not raw_jev_key:
        jev_url_hint = str(
            saved.get("jev_base_url") or os.getenv("JEV_BASE_URL") or "https://jev.bocha.cn/v1/systemone"
        )
        raw_jev_key = resolve_jev_api_key(base_url=jev_url_hint)
    if raw_jev_key.startswith("your_"):
        raw_jev_key = ""

    raw_llm_key = str(
        saved.get("llm_api_key")
        or os.getenv("LLM_API_KEY")
        or os.getenv("ANTHROPIC_AUTH_TOKEN")
        or os.getenv("OPENAI_API_KEY")
        or claude_env.get("ANTHROPIC_AUTH_TOKEN")
        or claude_env.get("ANTHROPIC_API_KEY")
        or ""
    ).strip()
    if raw_llm_key.startswith("your_"):
        raw_llm_key = ""

    llm_from_claude = bool(
        not saved.get("llm_api_key")
        and not os.getenv("LLM_API_KEY")
        and (claude_env.get("ANTHROPIC_AUTH_TOKEN") or claude_env.get("ANTHROPIC_API_KEY"))
    )

    brain = str(saved.get("brain") or os.getenv("HMJEV_BRAIN") or "hybrid").strip()
    if brain not in VALID_SETUP_BRAINS:
        brain = "hybrid"

    try:
        hybrid_conf = float(saved.get("hybrid_conf", os.getenv("HMJEV_HYBRID_CONF", 0.35)))
    except (TypeError, ValueError):
        hybrid_conf = 0.35
    hybrid_conf = round(min(max(hybrid_conf, 0.05), 0.95), 2)

    try:
        max_steps = int(saved.get("max_steps", os.getenv("HMJEV_MAX_STEPS", 15)))
    except (TypeError, ValueError):
        max_steps = 15
    max_steps = min(max(max_steps, 1), 100)

    jev_base_url = str(
        saved.get("jev_base_url")
        or os.getenv("JEV_BASE_URL")
        or "https://jev.bocha.cn/v1/systemone"
    ).strip()
    jev_model = str(
        saved.get("jev_model")
        or os.getenv("JEV_MODEL")
        or ("bocha-jev-v1" if "bocha" in jev_base_url else "jev-1.14.0")
    ).strip()

    llm_provider = str(
        saved.get("llm_provider")
        or os.getenv("LLM_PROVIDER")
        or ("anthropic" if claude_env else "openai")
    ).strip().lower()
    if llm_provider not in {"anthropic", "openai"}:
        llm_provider = "anthropic" if claude_env else "openai"

    llm_base_url = str(
        saved.get("llm_base_url")
        or os.getenv("LLM_BASE_URL")
        or (claude_env.get("ANTHROPIC_BASE_URL", "") if llm_provider == "anthropic" else "")
    ).strip()
    llm_model = str(
        saved.get("llm_model")
        or os.getenv("LLM_MODEL")
        or (claude_env.get("ANTHROPIC_MODEL", "") if llm_provider == "anthropic" else "")
    ).strip()

    default_prompts = get_default_scenario_focus_map()
    raw_custom_prompts = saved.get("audit_scenario_prompts")
    custom_prompts: dict[str, str] = {}
    if isinstance(raw_custom_prompts, dict):
        for raw_k, raw_v in raw_custom_prompts.items():
            norm_k = str(raw_k or "").strip().lower().replace("_", "-")
            if norm_k not in default_prompts:
                continue
            val = str(raw_v or "").strip()
            if val and val != default_prompts[norm_k]:
                custom_prompts[norm_k] = val
    audit_focus = str(saved.get("audit_focus") or os.getenv("HMJEV_AUDIT_FOCUS") or "").strip()
    scenario_presets = [
        {**meta, "default_prompt": default_prompts.get(meta["id"], "")}
        for meta in AUDIT_SCENARIO_META
    ]

    return {
        "config_path": str(cfg_path),
        "config_exists": cfg_path.is_file() if _safe_is_file(cfg_path) else False,
        "claude_detected": bool(claude_env),
        "claude_base_url": claude_env.get("ANTHROPIC_BASE_URL", ""),
        "claude_model": claude_env.get("ANTHROPIC_MODEL", ""),
        "settings": {
            "brain": brain,
            "hybrid_conf": hybrid_conf,
            "driver": str(saved.get("driver") or os.getenv("HARMONY_DRIVER") or "auto"),
            "serial": str(saved.get("serial") or os.getenv("HARMONY_DEVICE_SERIAL") or ""),
            "max_steps": max_steps,
            "vision": bool(saved.get("vision", False)),
            "jev_base_url": jev_base_url,
            "jev_model": jev_model,
            "has_jev_key": bool(raw_jev_key),
            "jev_key_masked": mask_secret(raw_jev_key),
            "llm_provider": llm_provider,
            "llm_base_url": llm_base_url,
            "llm_model": llm_model,
            "has_llm_key": bool(raw_llm_key),
            "llm_key_masked": mask_secret(raw_llm_key),
            "llm_from_claude": llm_from_claude,
            "audit_focus": audit_focus,
            "audit_scenario_prompts": custom_prompts,
        },
        "presets": {
            "brains": list(BRAIN_MODE_OPTIONS),
            "jev": list(JEV_PRESETS),
            "llm": list(LLM_PRESETS),
            "audit_scenarios": scenario_presets,
        },
        "sample_command": build_sample_command(brain, max_steps),
    }


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except Exception:
        return False


def build_sample_command(brain: str, max_steps: int = 15) -> str:
    mode_hint = ""
    if brain == "jev":
        mode_hint = " --brain jev"
    elif brain == "llm":
        mode_hint = " --brain llm"
    elif brain == "hybrid":
        mode_hint = " --brain hybrid"
    steps_part = f" --steps {max_steps}" if max_steps != 15 else ""
    return f'hmjev run "打开设置并查看当前 WLAN 和电量"{mode_hint}{steps_part}'


def apply_and_save_setup(
    payload: dict[str, Any],
    *,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Validate and persist setup settings into `~/.hmjev/config.json` without losing untouched keys."""
    cfg_path = config_path or get_config_path()
    current = load_user_config(cfg_path)
    updated = dict(current)

    brain = str(payload.get("brain", updated.get("brain", "hybrid"))).strip().lower()
    if brain not in VALID_SETUP_BRAINS:
        raise ValueError(f"Unsupported brain mode: {brain}")
    updated["brain"] = brain

    if "hybrid_conf" in payload and payload["hybrid_conf"] not in (None, ""):
        hc = float(payload["hybrid_conf"])
        updated["hybrid_conf"] = round(min(max(hc, 0.05), 0.95), 2)

    if "driver" in payload and str(payload["driver"]).strip() in {"auto", "hdc", "hmdriver2"}:
        updated["driver"] = str(payload["driver"]).strip()

    if "serial" in payload:
        serial = str(payload["serial"] or "").strip()
        if serial:
            updated["serial"] = serial
        else:
            updated.pop("serial", None)

    if "max_steps" in payload and payload["max_steps"] not in (None, ""):
        updated["max_steps"] = min(max(int(payload["max_steps"]), 1), 100)

    if "vision" in payload and payload["vision"] is not None:
        updated["vision"] = bool(payload["vision"])

    # Jev settings
    if "jev_base_url" in payload:
        val = str(payload["jev_base_url"] or "").strip()
        if val:
            updated["jev_base_url"] = val
        else:
            updated.pop("jev_base_url", None)

    if "jev_model" in payload:
        val = str(payload["jev_model"] or "").strip()
        if val:
            updated["jev_model"] = val
        else:
            updated.pop("jev_model", None)

    if payload.get("clear_jev_key"):
        updated.pop("typesafe_api_key", None)
    elif "typesafe_api_key" in payload:
        k = str(payload["typesafe_api_key"] or "").strip()
        if k and "..." not in k and k != "****":
            updated["typesafe_api_key"] = k

    # LLM settings
    if "llm_provider" in payload:
        prov = str(payload["llm_provider"] or "").strip().lower()
        if prov in {"anthropic", "openai"}:
            updated["llm_provider"] = prov

    if "llm_base_url" in payload:
        val = str(payload["llm_base_url"] or "").strip()
        if val:
            updated["llm_base_url"] = val
        else:
            updated.pop("llm_base_url", None)

    if "llm_model" in payload:
        val = str(payload["llm_model"] or "").strip()
        if val:
            updated["llm_model"] = val
        else:
            updated.pop("llm_model", None)

    if payload.get("clear_llm_key"):
        updated.pop("llm_api_key", None)
    elif "llm_api_key" in payload:
        k = str(payload["llm_api_key"] or "").strip()
        if k and "..." not in k and k != "****":
            updated["llm_api_key"] = k

    # Audit prompt settings
    if "audit_focus" in payload:
        val = str(payload["audit_focus"] or "").strip()
        if val:
            updated["audit_focus"] = val
        else:
            updated.pop("audit_focus", None)

    if "audit_scenario_prompts" in payload and isinstance(payload["audit_scenario_prompts"], dict):
        default_prompts = get_default_scenario_focus_map()
        cleaned_prompts: dict[str, str] = {}
        for raw_k, raw_v in payload["audit_scenario_prompts"].items():
            norm_k = str(raw_k or "").strip().lower().replace("_", "-")
            if norm_k not in default_prompts:
                continue
            key = normalize_scenario_name(norm_k)
            val = str(raw_v or "").strip()
            if val and val != default_prompts[key]:
                cleaned_prompts[key] = val
        if cleaned_prompts:
            updated["audit_scenario_prompts"] = cleaned_prompts
        else:
            updated.pop("audit_scenario_prompts", None)

    saved_path = save_user_config(updated, cfg_path)
    snap = get_setup_snapshot(saved_path)
    return {
        "ok": True,
        "saved_path": str(saved_path),
        "snapshot": snap,
    }


def probe_jev_connection(
    *,
    base_url: str,
    model: str,
    api_key: str | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Run a tiny 2-option System One choice call to verify Jev API reachability & auth."""
    saved = load_user_config(config_path or get_config_path())
    effective_key = (api_key or "").strip()
    if not effective_key or "..." in effective_key or effective_key == "****":
        effective_key = str(saved.get("typesafe_api_key") or os.getenv("TYPESAFE_API_KEY") or "").strip()
    if (not effective_key or "..." in effective_key or effective_key == "****"):
        effective_key = resolve_jev_api_key(
            base_url=base_url.strip()
            or str(saved.get("jev_base_url") or os.getenv("JEV_BASE_URL") or "https://jev.bocha.cn/v1/systemone")
        )

    try:
        client = TypeSafeJevClient(
            api_key=effective_key or None,
            model=model.strip() or None,
            base_url=base_url.strip() or None,
            timeout_sec=15.0,
            max_retries=0,
        )
        resp = client.system_one(
            {"goal": "Connectivity check", "screen": "[0] Button(click) \"OK\""},
            {
                "action": make_choice(
                    "Pick DONE to confirm connectivity.",
                    {"DONE": "Confirm connectivity", "WAIT": "Wait"},
                )
            },
        )
        choice = resp.choices.get("action")
        return {
            "ok": True,
            "model": resp.model or client.model,
            "latency_ms": round(resp.latency_ms, 1),
            "server_latency_ms": round(resp.server_latency_ms, 1) if resp.server_latency_ms is not None else None,
            "choice": choice.choice if choice else "OK",
            "message": f"Jev API 连通成功 ({resp.model or client.model}, {resp.latency_ms:.0f}ms)",
        }
    except (JevClientError, Exception) as exc:
        return {
            "ok": False,
            "message": str(exc),
        }


def probe_llm_connection(
    *,
    provider: str,
    base_url: str,
    model: str,
    api_key: str | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Run a tiny text-only System Two call to verify LLM API reachability & JSON output."""
    saved = load_user_config(config_path or get_config_path())
    effective_key = (api_key or "").strip()
    if not effective_key or "..." in effective_key or effective_key == "****":
        effective_key = str(saved.get("llm_api_key") or "").strip() or None

    try:
        client = GenerativeLLMClient(
            provider=provider.strip() or None,
            api_key=effective_key,
            base_url=base_url.strip() or None,
            model=model.strip() or None,
            timeout_sec=20.0,
            enable_vision=False,
        )
        dec = client.decide(
            mode="goal",
            goal="Confirm API connectivity and return DONE immediately",
            screen_state="Foreground: com.ohos.sceneboard\nElements:\n  [0] Text(view) \"Connectivity Test\"",
            recent_actions=[],
        )
        return {
            "ok": True,
            "provider": client.provider,
            "model": dec.model or client.model,
            "latency_ms": round(dec.latency_ms, 1),
            "action": dec.action,
            "message": f"LLM API 连通成功 ({client.provider}/{dec.model or client.model}, {dec.latency_ms:.0f}ms)",
        }
    except (LLMClientError, Exception) as exc:
        return {
            "ok": False,
            "message": str(exc),
        }
