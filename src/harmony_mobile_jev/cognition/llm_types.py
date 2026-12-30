"""Shared System Two (LLM) data models, protocol, screenshot encoder, and JSON helpers."""

from __future__ import annotations

import base64
import io
import json
import re
import ssl
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


class LLMClientError(RuntimeError):
    """Raised when traditional LLM / VLM invocation fails."""


@dataclass
class LLMDecision:
    action: str
    target_index: int | None = None
    tap_xy: tuple[int, int] | None = None
    tap_xy_normalized: bool = False
    text: str | None = None
    bundle_name: str | None = None
    submit: bool = False
    reasoning: str = ""
    memory: list[str] = field(default_factory=list)
    subgoal: str = ""
    done_when: str = ""
    executor_steps: int | None = None
    text_bindings: dict[str, str] = field(default_factory=dict)
    step_status: str = ""
    step_result: str = ""
    replan: list[dict[str, Any]] = field(default_factory=list)
    handoff: str = "jev"
    audit_findings: list[dict[str, Any]] = field(default_factory=list)
    plan: str = ""
    progress_summary: str = ""
    add_memory: str = ""
    answer: str = ""
    request_accomplished: bool = False
    input_text: str | None = None
    checklist: list[dict[str, Any]] | None = None
    reopen_ids: list[int] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    server_latency_ms: float | None = None
    model: str = ""
    raw_text: str = ""


class LLMClient(Protocol):
    def decide(
        self,
        *,
        mode: str,
        goal: str,
        screen_state: str,
        recent_actions: list[dict[str, Any]],
        installed_apps: list[str] | None = None,
        screenshot_path: Path | None = None,
        hybrid_hint: str = "",
        working_memory: list[str] | None = None,
        plan_steps: list[dict[str, Any]] | None = None,
        force_vision: bool = False,
        role: str = "manager",
        app_hints: list[str] | None = None,
        session_summary: str = "",
        max_context_chars: int | None = None,
        manager_protocol: bool = False,
        plan_text: str = "",
        progress_summary: str = "",
        current_subgoal: str = "",
        device_date: str = "",
        previous_screen_state: str = "",
        error_history: list[str] | None = None,
        pending_user_messages: list[str] | None = None,
        backend_note: str = "",
        checklist_mode: bool = False,
        checklist_text: str = "",
        escalation_note: str = "",
        final_review_mode: bool = False,
    ) -> LLMDecision:
        ...


def load_claude_settings_env() -> dict[str, str]:
    """Read env block from `~/.claude/settings.json` if present (non-destructive)."""
    cfg_path = Path.home() / ".claude" / "settings.json"
    try:
        if not cfg_path.is_file():
            return {}
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        env = data.get("env")
        if isinstance(env, dict):
            return {str(k): str(v) for k, v in env.items()}
    except Exception:
        pass
    return {}


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract the first JSON object from LLM text, stripping markdown fences if any."""
    cleaned = raw_text.strip()
    fence_m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_m:
        cleaned = fence_m.group(1)
    else:
        brace_m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_m:
            cleaned = brace_m.group(0)
    return json.loads(cleaned)


def extract_server_latency(raw: dict[str, Any], headers: dict[str, str]) -> float | None:
    """Extract pure server GPU inference time (excluding network RTT)."""
    hdr_val = headers.get("x-inference-latency-ms") or headers.get("x-server-latency-ms")
    if hdr_val:
        try:
            return float(hdr_val)
        except ValueError:
            pass
    for key in ("server_latency_ms", "inference_ms", "latency_ms"):
        if raw.get(key) is not None:
            try:
                return float(raw[key])
            except (TypeError, ValueError):
                pass
    return None


def encode_screenshot_b64(screenshot_path: Path, max_dim: int = 1024) -> tuple[str, str]:
    """Downscale screenshots to compact JPEG (~80KB) to cut LLM upload & latency."""
    try:
        from PIL import Image

        with Image.open(screenshot_path) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((max_dim, max_dim))
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=78)
            return base64.b64encode(buf.getvalue()).decode("ascii"), "image/jpeg"
    except Exception:
        raw_b64 = base64.b64encode(screenshot_path.read_bytes()).decode("ascii")
        mtype = "image/jpeg" if screenshot_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
        return raw_b64, mtype


def build_ssl_context(*, force_tls12: bool = False) -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    if hasattr(ssl, "OP_IGNORE_UNEXPECTED_EOF"):
        ctx.options |= ssl.OP_IGNORE_UNEXPECTED_EOF
    if force_tls12 and hasattr(ssl, "TLSVersion"):
        ctx.maximum_version = ssl.TLSVersion.TLSv1_2
    return ctx
