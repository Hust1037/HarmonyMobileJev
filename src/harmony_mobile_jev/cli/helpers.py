"""CLI flag resolution and driver / cognition client factory helpers."""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

from ..cognition.context_manager import DEFAULT_CONTEXT_WINDOW_TOKENS
from ..cognition.jev_client import JevClient, MockJevClient, TypeSafeJevClient, resolve_jev_api_key
from ..cognition.llm_client import GenerativeLLMClient, LLMClient, MockLLMClient, load_claude_settings_env
from ..execution.drivers import MockHarmonyDriver, create_harmony_driver
from ..execution.drivers.base import HarmonyDriver

VALID_BRAINS = ("jev", "llm", "hybrid")


def has_llm_credentials() -> bool:
    claude_env = load_claude_settings_env()
    return bool(
        os.getenv("LLM_API_KEY")
        or os.getenv("ANTHROPIC_AUTH_TOKEN")
        or os.getenv("ANTHROPIC_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or claude_env.get("ANTHROPIC_AUTH_TOKEN")
        or claude_env.get("ANTHROPIC_API_KEY")
    )


def resolve_brain(args: argparse.Namespace) -> str:
    explicit_brain = getattr(args, "brain", None)
    if explicit_brain:
        return str(explicit_brain)

    provider = getattr(args, "provider", None)
    reasoning = getattr(args, "reasoning", None)

    if provider == "jev":
        return "hybrid" if reasoning is True else "jev"
    if provider in {"anthropic", "openai"}:
        return "hybrid" if reasoning is True else "llm"

    if reasoning is True:
        return "hybrid"
    if reasoning is False:
        return "jev"

    env_brain = os.getenv("HMJEV_BRAIN", "").strip()
    if env_brain in VALID_BRAINS:
        return env_brain

    if getattr(args, "mock", False) or getattr(args, "mock_jev", False):
        return "jev"

    jev_url = getattr(args, "jev_url", None) or os.getenv("JEV_BASE_URL", "")
    has_custom_jev_url = bool(jev_url and "api.typesafe.ai" not in jev_url)
    jev_key = resolve_jev_api_key(base_url=jev_url or None)
    has_jev_key = bool(jev_key) and not jev_key.startswith("your_")
    has_jev = has_jev_key or has_custom_jev_url
    has_llm = has_llm_credentials()

    if has_jev and has_llm:
        return "hybrid"
    if has_jev:
        return "jev"
    if has_llm:
        return "llm"

    return "jev"


def resolve_vision(args: argparse.Namespace) -> bool | None:
    v = getattr(args, "vision", None)
    if v is not None:
        return bool(v)
    env_v = os.getenv("HMJEV_VISION", "").strip().lower()
    if env_v in {"1", "true", "yes"}:
        return True
    if env_v in {"0", "false", "no"}:
        return False
    return None


def resolve_vision_flags(
    args: argparse.Namespace, *, brain: str, is_mock: bool
) -> tuple[bool, bool, bool]:
    """Align with Mobilerun: vision/screenshots are OFF by default unless `--vision` is set."""
    del brain
    vision_opt = resolve_vision(args)
    jev_images = bool(getattr(args, "jev_images", False) or (vision_opt is True))
    if vision_opt is False:
        jev_images = False
    llm_vision = bool(vision_opt is True)
    capture_screenshots = False if is_mock else bool((vision_opt is True) or jev_images)
    return capture_screenshots, jev_images, llm_vision


def resolve_steps(args: argparse.Namespace, default: int = 15) -> int:
    if getattr(args, "max_steps", None) is not None:
        return int(args.max_steps)
    env_steps = os.getenv("HMJEV_MAX_STEPS", "").strip()
    if env_steps.isdigit() and int(env_steps) > 0:
        return int(env_steps)
    return default


def resolve_context_window(args: argparse.Namespace) -> int:
    cw = getattr(args, "context_window", None)
    if cw is not None and int(cw) > 0:
        return int(cw)
    env_cw = os.getenv("HMJEV_CONTEXT_WINDOW", "").strip()
    if env_cw.isdigit() and int(env_cw) > 0:
        return int(env_cw)
    return DEFAULT_CONTEXT_WINDOW_TOKENS


def default_hybrid_conf() -> float:
    raw = os.getenv("HMJEV_HYBRID_CONF", "").strip()
    if raw:
        try:
            return round(min(max(float(raw), 0.05), 0.95), 2)
        except ValueError:
            pass
    return 0.35


def build_driver(args: argparse.Namespace) -> tuple[HarmonyDriver, str]:
    if getattr(args, "mock", False):
        scenario = getattr(args, "mock_scenario", "weakened_reject_crash")
        bundle = getattr(args, "bundle", None) or getattr(args, "bundle_pos", None) or "com.demo.harmonyshop"
        return MockHarmonyDriver(scenario=scenario, target_bundle=bundle), f"mock (scenario={scenario})"

    driver_name = getattr(args, "driver", None) or os.getenv("HARMONY_DRIVER", "auto")
    serial = getattr(args, "serial", None) or os.getenv("HARMONY_DEVICE_SERIAL") or None
    return create_harmony_driver(driver_name, serial=serial)


def build_jev(args: argparse.Namespace, brain: str) -> JevClient | None:
    if brain == "llm":
        return None
    if getattr(args, "mock", False) or getattr(args, "mock_jev", False):
        return MockJevClient()
    jev_model = getattr(args, "jev_model", None) or (
        getattr(args, "model", None) if brain in {"jev", "hybrid"} else None
    )
    return TypeSafeJevClient(
        model=jev_model,
        base_url=getattr(args, "jev_url", None),
    )


def build_llm(args: argparse.Namespace, brain: str, llm_vision: bool) -> LLMClient | None:
    if brain == "jev":
        return None
    if getattr(args, "mock", False) and not getattr(args, "live_llm", False):
        return MockLLMClient()
    provider = getattr(args, "provider", None)
    llm_provider = provider if provider in {"anthropic", "openai"} else None
    llm_model = getattr(args, "llm_model", None) or (
        getattr(args, "model", None) if brain == "llm" else None
    )
    return GenerativeLLMClient(
        provider=llm_provider,
        base_url=getattr(args, "llm_base_url", None),
        model=llm_model,
        enable_vision=llm_vision,
    )


def default_trace_dir(prefix: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("traces") / f"{prefix}_{stamp}"
