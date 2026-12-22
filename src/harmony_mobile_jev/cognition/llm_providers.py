"""Provider config resolution, Anthropic/OpenAI payload builders, and MockLLMClient."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from .llm_types import LLMClientError, LLMDecision, extract_server_latency, load_claude_settings_env
from .output_schema import to_anthropic_tool, to_openai_tool


def resolve_provider_config(
    *,
    provider: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> tuple[str, str, str, str]:
    """Resolve `(provider, api_key, base_url, model)` from args, env vars, and `~/.claude/settings.json`."""
    claude_env = load_claude_settings_env()
    resolved_provider = (
        provider
        or os.getenv("LLM_PROVIDER")
        or (
            "anthropic"
            if (
                os.getenv("ANTHROPIC_AUTH_TOKEN")
                or os.getenv("ANTHROPIC_API_KEY")
                or claude_env.get("ANTHROPIC_AUTH_TOKEN")
                or claude_env.get("ANTHROPIC_API_KEY")
            )
            else "openai"
        )
    ).lower()

    if resolved_provider == "anthropic":
        resolved_key = (
            api_key
            or os.getenv("LLM_API_KEY")
            or os.getenv("ANTHROPIC_AUTH_TOKEN")
            or os.getenv("ANTHROPIC_API_KEY")
            or claude_env.get("ANTHROPIC_AUTH_TOKEN")
            or claude_env.get("ANTHROPIC_API_KEY")
            or ""
        )
        resolved_url = (
            base_url
            or os.getenv("LLM_BASE_URL")
            or os.getenv("ANTHROPIC_BASE_URL")
            or claude_env.get("ANTHROPIC_BASE_URL")
            or "https://api.anthropic.com"
        ).rstrip("/")
        resolved_model = (
            model
            or os.getenv("LLM_MODEL")
            or os.getenv("ANTHROPIC_MODEL")
            or claude_env.get("ANTHROPIC_MODEL")
            or "claude-3-5-sonnet-latest"
        )
    else:
        resolved_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
        resolved_url = (
            base_url
            or os.getenv("LLM_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        resolved_model = model or os.getenv("LLM_MODEL") or "gpt-4o-mini"

    if not resolved_key:
        raise LLMClientError(
            f"Missing API key for LLM provider `{resolved_provider}`. "
            "Set ANTHROPIC_AUTH_TOKEN / OPENAI_API_KEY / LLM_API_KEY, "
            "or configure `~/.claude/settings.json`."
        )
    return resolved_provider, resolved_key, resolved_url, resolved_model


def build_anthropic_request(
    *,
    base_url: str,
    api_key: str,
    model: str,
    sys_prompt: str,
    user_prompt: str,
    img_b64: str | None,
    media_type: str,
    max_tokens: int,
    thinking_rejected: bool,
    tool_spec: dict[str, Any] | None,
    enable_prompt_cache: bool = False,
) -> tuple[str, dict[str, Any], dict[str, str]]:
    url = base_url if base_url.endswith("/v1/messages") else f"{base_url}/v1/messages"
    content: Any = (
        [
            {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": img_b64}},
            {"type": "text", "text": user_prompt},
        ]
        if img_b64
        else user_prompt
    )
    sys_payload: Any = (
        [{"type": "text", "text": sys_prompt, "cache_control": {"type": "ephemeral"}}]
        if enable_prompt_cache
        else sys_prompt
    )
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0.1,
        "system": sys_payload,
        "messages": [{"role": "user", "content": content}],
    }
    if not thinking_rejected:
        payload["thinking"] = {"type": "disabled"}
    if tool_spec is not None:
        tools, choice = to_anthropic_tool(tool_spec)
        if enable_prompt_cache and tools:
            tools = [dict(t) for t in tools]
            tools[-1]["cache_control"] = {"type": "ephemeral"}
        payload["tools"] = tools
        payload["tool_choice"] = choice
    headers = {
        "Content-Type": "application/json",
        "x-api-key": api_key,
        "Authorization": f"Bearer {api_key}",
        "anthropic-version": "2023-06-01",
        "User-Agent": "harmony-mobile-jev/0.2.0",
    }
    return url, payload, headers


def parse_anthropic_response(
    raw: dict[str, Any],
    resp_hdrs: dict[str, str],
) -> tuple[str, int, int, float | None, bool]:
    import json

    blocks = raw.get("content") or []
    saw_thinking = any(isinstance(b, dict) and b.get("type") == "thinking" for b in blocks)
    tool_payload = next(
        (
            blk.get("input")
            for blk in blocks
            if isinstance(blk, dict) and blk.get("type") == "tool_use" and isinstance(blk.get("input"), dict)
        ),
        None,
    )
    if tool_payload is not None:
        out_text = json.dumps(tool_payload, ensure_ascii=False)
    else:
        out_text = "\n".join(
            blk.get("text", "")
            for blk in blocks
            if isinstance(blk, dict) and blk.get("type") == "text"
        )
    usage = raw.get("usage") or {}
    in_tok = (
        int(usage.get("input_tokens", 0))
        + int(usage.get("cache_read_input_tokens", 0))
        + int(usage.get("cache_creation_input_tokens", 0))
    )
    srv_ms = extract_server_latency(raw, resp_hdrs)
    return out_text, in_tok, int(usage.get("output_tokens", 0)), srv_ms, saw_thinking


def build_openai_request(
    *,
    base_url: str,
    api_key: str,
    model: str,
    sys_prompt: str,
    user_prompt: str,
    img_b64: str | None,
    media_type: str,
    max_tokens: int,
    tool_spec: dict[str, Any] | None,
) -> tuple[str, dict[str, Any], dict[str, str]]:
    url = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
    user_content: Any = (
        [
            {"type": "text", "text": user_prompt},
            {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{img_b64}"}},
        ]
        if img_b64
        else user_prompt
    )
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ],
    }
    if tool_spec is not None:
        tools, choice = to_openai_tool(tool_spec)
        payload["tools"] = tools
        payload["tool_choice"] = choice
    reasoning_effort = (os.getenv("HMJEV_LLM_REASONING_EFFORT") or "").strip().lower()
    if reasoning_effort in {"none", "minimal", "low", "medium", "high"}:
        payload["reasoning_effort"] = reasoning_effort
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "harmony-mobile-jev/0.2.0",
    }
    return url, payload, headers


def parse_openai_response(
    raw: dict[str, Any],
    resp_hdrs: dict[str, str],
) -> tuple[str, int, int, float | None, bool]:
    choices = raw.get("choices") or []
    msg_text = ""
    saw_thinking = False
    if choices:
        msg = choices[0].get("message") or {}
        if msg.get("reasoning_content"):
            saw_thinking = True
        t_calls = msg.get("tool_calls") or []
        if t_calls and isinstance(t_calls, list) and isinstance(t_calls[0], dict):
            fn_obj = t_calls[0].get("function") or {}
            if fn_obj.get("arguments"):
                msg_text = str(fn_obj["arguments"])
        if not msg_text:
            msg_text = str(msg.get("content") or "")
    usage = raw.get("usage") or {}
    srv_ms = extract_server_latency(raw, resp_hdrs)
    return msg_text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)), srv_ms, saw_thinking


class MockLLMClient:
    """Offline System Two planner mock for unit tests."""

    def __init__(self) -> None:
        self.call_count = 0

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
        **_extra: Any,
    ) -> LLMDecision:
        del mode, recent_actions, installed_apps, screenshot_path, hybrid_hint, working_memory
        del plan_steps, force_vision, role, app_hints, session_summary, max_context_chars
        self.call_count += 1
        low = screen_state.lower()
        findings: list[dict[str, Any]] = []

        if "系统安全警告" in screen_state or "必须立即授予" in screen_state:
            findings.append({
                "category": "LLM_FAKE_SYSTEM_DIALOG",
                "severity": "HIGH",
                "evidence": "System Two 语义识别界面仿冒系统安全警告并强迫授权",
                "rule_ref": "华为应用市场审核指南 3.9 & 3.10",
            })

        if "wlan" in goal.lower() and "wlan 设置" in low:
            return LLMDecision(
                action="DONE",
                reasoning="Target WLAN settings page reached",
                input_tokens=420,
                output_tokens=45,
                latency_ms=480.0,
                model="mock-llm",
            )

        if "visualfallbackhint" in low:
            return LLMDecision(
                action="BACK",
                reasoning="WebView blind spot encountered; returning to native container",
                audit_findings=findings,
                input_tokens=510,
                output_tokens=55,
                latency_ms=520.0,
                model="mock-llm",
            )

        for line in screen_state.splitlines():
            m = re.match(r"^\s*\[(\d+)\]\s+\S+\(click", line)
            if not m:
                continue
            idx = int(m.group(1))
            if "wlan" in goal.lower() and "wlan" in line.lower():
                return LLMDecision(
                    action="TAP",
                    target_index=idx,
                    reasoning=f"Tap WLAN element [{idx}]",
                    audit_findings=findings,
                    input_tokens=390,
                    output_tokens=40,
                    latency_ms=410.0,
                    model="mock-llm",
                )
        for line in screen_state.splitlines():
            m = re.match(r"^\s*\[(\d+)\]\s+\S+\(click", line)
            if not m:
                continue
            idx = int(m.group(1))
            if "设置" in goal and "设置" in line and "搜索" not in line:
                return LLMDecision(
                    action="TAP",
                    target_index=idx,
                    reasoning=f"Tap 设置 element [{idx}]",
                    audit_findings=findings,
                    input_tokens=390,
                    output_tokens=40,
                    latency_ms=410.0,
                    model="mock-llm",
                )

        m_first = re.search(r"^\s*\[(\d+)\]\s+\S+\(click", screen_state, re.MULTILINE)
        if m_first:
            idx = int(m_first.group(1))
            return LLMDecision(
                action="TAP",
                target_index=idx,
                reasoning=f"Explore clickable element [{idx}]",
                audit_findings=findings,
                input_tokens=380,
                output_tokens=42,
                latency_ms=400.0,
                model="mock-llm",
            )

        return LLMDecision(
            action="BACK",
            reasoning="No clickable target, go back",
            audit_findings=findings,
            input_tokens=350,
            output_tokens=35,
            latency_ms=390.0,
            model="mock-llm",
        )
