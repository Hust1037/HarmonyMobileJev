"""Traditional Generative LLM / VLM client (System Two) for HarmonyMobileJev."""

from __future__ import annotations

import logging
import os
import ssl
import time
from pathlib import Path
from typing import Any, Callable

_logger = logging.getLogger(__name__)

from .llm_providers import (
    MockLLMClient,
    build_anthropic_request,
    build_openai_request,
    parse_anthropic_response,
    parse_openai_response,
    resolve_provider_config,
)
from .llm_transport import (
    build_decision_from_sanitized,
    post_json_with_retry,
    run_manager_decision,
    run_repair_loop,
)
from .llm_types import (
    LLMClient,
    LLMClientError,
    LLMDecision,
    build_ssl_context,
    encode_screenshot_b64,
    extract_json_object,
    extract_server_latency,
    load_claude_settings_env,
)
from .output_schema import (
    build_mobile_action_tool,
    extract_valid_screen_indices,
    resolve_output_token_budget,
    validate_and_sanitize_decision,
)
from .prompts import _build_system_prompt, _build_user_prompt, _format_flat_history, _format_flat_plan

_extract_json_object = extract_json_object
_extract_server_latency = extract_server_latency


class GenerativeLLMClient:
    """HTTP client supporting Anthropic Messages (MiniMax Claude) & OpenAI Chat APIs."""

    def __init__(
        self,
        *,
        provider: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_sec: float = 45.0,
        enable_vision: bool = True,
        enable_tools: bool = True,
    ) -> None:
        self.provider, self.api_key, self.base_url, self.model = resolve_provider_config(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
        )
        self.timeout_sec = timeout_sec
        self._vision_rejected = False
        self._tools_rejected = False
        self._thinking_rejected = False
        self._prompt_cache_rejected = False
        self._model_uses_thinking = False
        self._ssl_ctx = build_ssl_context()
        env_cache = os.getenv("HMJEV_PROMPT_CACHE")
        self.enable_prompt_cache = (
            env_cache.strip().lower() not in {"0", "false", "no"}
            if env_cache is not None
            else True
        )
        env_vision = os.getenv("LLM_ENABLE_VISION")
        self.enable_vision = (
            env_vision.strip().lower() not in {"0", "false", "no"}
            if env_vision is not None
            else enable_vision
        )
        env_tools = os.getenv("HMJEV_LLM_TOOLS")
        self.enable_tools = (
            env_tools.strip().lower() not in {"0", "false", "no"}
            if env_tools is not None
            else enable_tools
        )

    def _invoke_with_capability_fallback(
        self,
        *,
        sys_prompt: str,
        user_prompt: str,
        img_b64: str | None,
        media_type: str,
        max_tokens: int,
        tool_spec: dict[str, Any] | None,
    ) -> tuple[str, int, int, float | None, str | None]:
        active_img = img_b64
        active_tool = tool_spec if (self.enable_tools and not self._tools_rejected) else None
        local_thinking = self._model_uses_thinking
        thinking_floor = 8092 if max_tokens >= 1000 else 1536
        active_max_tokens = max(max_tokens, thinking_floor) if local_thinking else max_tokens
        eff_sys_prompt = (
            f"{sys_prompt}\nCRITICAL: Keep internal thinking <= 50 words (2 brief sentences max) and emit the tool call/JSON immediately."
            if local_thinking
            else sys_prompt
        )
        empty_retries = 0
        budget = getattr(self, "_active_call_budget", None)
        deadline = budget[2] if isinstance(budget, tuple) and len(budget) >= 3 else None
        while True:
            t_call = time.perf_counter()
            try:
                raw_text, in_tok, out_tok, srv_ms = self._call_api(
                    eff_sys_prompt,
                    user_prompt,
                    active_img,
                    media_type=media_type,
                    max_tokens=active_max_tokens,
                    tool_spec=active_tool,
                )
                call_ms = (time.perf_counter() - t_call) * 1000.0
                if call_ms >= 15000.0:
                    _logger.warning(
                        "LLM call slow (model=%s, elapsed=%.0fms, in=%d, out=%d, max_tokens=%d, tools=%s, empty_retry=%d)",
                        self.model,
                        call_ms,
                        in_tok,
                        out_tok,
                        active_max_tokens,
                        bool(active_tool),
                        empty_retries,
                    )
                has_budget = deadline is None or (deadline - time.monotonic()) >= 4.0
                if not raw_text.strip() and empty_retries < 2 and has_budget:
                    empty_retries += 1
                    had_thinking = local_thinking
                    local_thinking = True
                    eff_sys_prompt = (
                        f"{sys_prompt}\nCRITICAL: Keep internal thinking <= 50 words (2 brief sentences max) and emit the tool call/JSON immediately."
                    )
                    active_max_tokens = min(max(active_max_tokens * 2, thinking_floor), 8092)
                    if active_tool is not None and (not had_thinking or empty_retries >= 2):
                        active_tool = None
                    _logger.warning(
                        "LLM empty response retry %d/2 (model=%s, elapsed=%.0fms, in=%d, out=%d, max_tokens=%d, tools=%s)",
                        empty_retries,
                        self.model,
                        call_ms,
                        in_tok,
                        out_tok,
                        active_max_tokens,
                        bool(active_tool),
                    )
                    continue
                return raw_text, in_tok, out_tok, srv_ms, active_img
            except LLMClientError as exc:
                err_low = str(exc).lower()
                is_4xx = "http 400" in err_low or "http 422" in err_low
                if (
                    is_4xx
                    and self.provider == "anthropic"
                    and not getattr(self, "_prompt_cache_rejected", False)
                    and any(kw in err_low for kw in ("cache_control", "ephemeral", "prompt_cache"))
                ):
                    self._prompt_cache_rejected = True
                    continue
                if is_4xx and not self._thinking_rejected and "thinking" in err_low:
                    self._thinking_rejected = True
                    continue
                is_schema_err = is_4xx and any(
                    kw in err_low for kw in ("tool", "function", "schema", "additionalproperties", "unsupported")
                )
                if active_tool is not None and is_schema_err:
                    self._tools_rejected = True
                    active_tool = None
                    continue
                is_vision_err = is_4xx or any(
                    kw in err_low for kw in ("image", "vision", "multimodal", "unsupported")
                )
                if active_img is not None and is_vision_err:
                    self.enable_vision = False
                    self._vision_rejected = True
                    active_img = None
                    continue
                raise

    def _prepare_vision(
        self,
        *,
        screen_state: str,
        user_prompt: str,
        screenshot_path: Path | None,
        force_vision: bool,
        allow_fallback_xy_only_with_vision: bool,
    ) -> tuple[str | None, str, bool, str]:
        use_vision = (
            (self.enable_vision or (force_vision and not self._vision_rejected))
            and screenshot_path is not None
            and screenshot_path.is_file()
        )
        img_b64, media_type = (
            self._encode_screenshot_b64(screenshot_path, max_dim=768)
            if use_vision and screenshot_path is not None
            else (None, "image/png")
        )
        if use_vision:
            user_prompt += (
                "\n\n[Vision-SoM] Numbered boxes [N] on the attached screenshot match [N] in CurrentScreen "
                "(green=editable input, red=clickable, blue=text). Prefer `target_index` when a numbered box covers the target. "
                "If the target has no numbered box (WebView/Canvas/XComponent or unlabeled visual icon), "
                "emit `tap_xy: [x, y]` in normalized 0..1000 coordinates ([0,0]=top-left, [1000,1000]=bottom-right)."
            )
        elif "VisualFallbackHint:" in screen_state:
            user_prompt += (
                "\n\n[No-Vision] No screenshot attached; do NOT output `tap_xy`. "
                + (
                    "Use BACK, HOME, OPEN_APP, SCROLL, WAIT, or visible indices."
                    if allow_fallback_xy_only_with_vision
                    else "Use visible indices or deterministic actions."
                )
            )
        return img_b64, media_type, use_vision, user_prompt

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
        if manager_protocol:
            return self._decide_manager(
                mode=mode,
                goal=goal,
                screen_state=screen_state,
                recent_actions=recent_actions,
                installed_apps=installed_apps,
                screenshot_path=screenshot_path,
                working_memory=working_memory,
                force_vision=force_vision,
                app_hints=app_hints,
                session_summary=session_summary,
                max_context_chars=max_context_chars,
                plan_text=plan_text,
                progress_summary=progress_summary,
                current_subgoal=current_subgoal,
                device_date=device_date,
                previous_screen_state=previous_screen_state,
                error_history=error_history,
                pending_user_messages=pending_user_messages,
                backend_note=backend_note,
                checklist_mode=checklist_mode,
                checklist_text=checklist_text,
                escalation_note=escalation_note,
                final_review_mode=final_review_mode,
            )

        has_plan = bool(plan_steps)
        sys_prompt = _build_system_prompt(mode, role=role, has_plan=has_plan)
        user_prompt = _build_user_prompt(
            mode=mode,
            goal=goal,
            screen_state=screen_state,
            recent_actions=recent_actions,
            installed_apps=installed_apps,
            hybrid_hint=hybrid_hint,
            working_memory=working_memory,
            plan_steps=plan_steps,
            app_hints=app_hints,
            session_summary=session_summary,
            max_context_chars=max_context_chars,
        )
        valid_indices = extract_valid_screen_indices(screen_state)
        max_tokens = resolve_output_token_budget(mode=mode, role=role, has_plan=has_plan)
        img_b64, media_type, use_vision, user_prompt = self._prepare_vision(
            screen_state=screen_state,
            user_prompt=user_prompt,
            screenshot_path=screenshot_path,
            force_vision=force_vision,
            allow_fallback_xy_only_with_vision=True,
        )
        self._last_prompt_debug = {
            "role": role,
            "mode": mode,
            "system_prompt": sys_prompt,
            "user_prompt": user_prompt,
            "used_vision": bool(use_vision),
            "screenshot_path": str(screenshot_path) if screenshot_path else None,
        }
        allow_tap_xy = bool(use_vision)
        allow_app_launch = bool(installed_apps) or (role == "manager" and mode != "audit")
        tool_spec = build_mobile_action_tool(
            mode=mode,
            role=role,
            has_plan=has_plan,
            allow_tap_xy=allow_tap_xy,
            allow_app_launch=allow_app_launch,
        )
        prev_budget = getattr(self, "_active_call_budget", None)
        if role == "executor":
            self._active_call_budget = (min(float(self.timeout_sec), 20.0), 2, time.monotonic() + 30.0)
        else:
            self._active_call_budget = (min(float(self.timeout_sec), 25.0), 2, time.monotonic() + 45.0)
        try:
            sanitized, raw_text, in_tok, out_tok, srv_ms, latency_ms = run_repair_loop(
                self,
                sys_prompt=sys_prompt,
                user_prompt=user_prompt,
                img_b64=img_b64,
                media_type=media_type,
                max_tokens=max_tokens,
                tool_spec=tool_spec,
                validator=lambda parsed: validate_and_sanitize_decision(
                    parsed,
                    mode=mode,
                    role=role,
                    has_plan=has_plan,
                    valid_indices=valid_indices,
                    plan_steps=plan_steps,
                    allow_tap_xy=allow_tap_xy,
                    allow_app_launch=allow_app_launch,
                    normalized_tap_xy=bool(use_vision),
                ),
                repair_suffix="Be brief and fix ONLY the error above immediately.",
                error_prefix="Failed Mobilerun output validation",
            )
        finally:
            self._active_call_budget = prev_budget
        return build_decision_from_sanitized(
            sanitized,
            raw_text=raw_text,
            in_tok=in_tok,
            out_tok=out_tok,
            srv_ms=srv_ms,
            latency_ms=latency_ms,
            model=self.model,
            manager_mode=False,
        )

    def _decide_manager(self, **kwargs: Any) -> LLMDecision:
        """Mobilerun-aligned Manager decision protocol (plan/subgoal/finish/direct action)."""
        return run_manager_decision(self, kwargs)

    @staticmethod
    def _encode_screenshot_b64(screenshot_path: Path, max_dim: int = 1024) -> tuple[str, str]:
        return encode_screenshot_b64(screenshot_path, max_dim=max_dim)

    def _call_api(
        self,
        sys_prompt: str,
        user_prompt: str,
        img_b64: str | None,
        *,
        media_type: str = "image/png",
        max_tokens: int = 400,
        tool_spec: dict[str, Any] | None = None,
    ) -> tuple[str, int, int, float | None]:
        if self.provider == "anthropic":
            url, payload, headers = build_anthropic_request(
                base_url=self.base_url,
                api_key=self.api_key,
                model=self.model,
                sys_prompt=sys_prompt,
                user_prompt=user_prompt,
                img_b64=img_b64,
                media_type=media_type,
                max_tokens=max_tokens,
                thinking_rejected=self._thinking_rejected,
                tool_spec=tool_spec,
                enable_prompt_cache=bool(
                    getattr(self, "enable_prompt_cache", True)
                    and not getattr(self, "_prompt_cache_rejected", False)
                ),
            )
            raw, resp_hdrs = self._post_json(url, payload, headers)
            out_text, in_tok, out_tok, srv_ms, saw_thinking = parse_anthropic_response(raw, resp_hdrs)
        else:
            url, payload, headers = build_openai_request(
                base_url=self.base_url,
                api_key=self.api_key,
                model=self.model,
                sys_prompt=sys_prompt,
                user_prompt=user_prompt,
                img_b64=img_b64,
                media_type=media_type,
                max_tokens=max_tokens,
                tool_spec=tool_spec,
            )
            raw, resp_hdrs = self._post_json(url, payload, headers)
            out_text, in_tok, out_tok, srv_ms, saw_thinking = parse_openai_response(raw, resp_hdrs)
        if saw_thinking:
            self._model_uses_thinking = True
        return out_text, in_tok, out_tok, srv_ms

    def _build_ssl_context(self, *, force_tls12: bool = False) -> ssl.SSLContext:
        return build_ssl_context(force_tls12=force_tls12)

    def _post_json(
        self, url: str, payload: dict[str, Any], headers: dict[str, str]
    ) -> tuple[dict[str, Any], dict[str, str]]:
        budget = getattr(self, "_active_call_budget", None)
        if isinstance(budget, tuple) and len(budget) >= 3:
            eff_timeout, eff_attempts, eff_deadline = budget
        else:
            eff_timeout, eff_attempts, eff_deadline = self.timeout_sec, 2, None
        return post_json_with_retry(
            url,
            payload,
            headers,
            timeout_sec=eff_timeout,
            default_ssl_ctx=getattr(self, "_ssl_ctx", None),
            ssl_ctx_builder=self._build_ssl_context,
            max_attempts=eff_attempts,
            deadline_monotonic=eff_deadline,
        )


__all__ = [
    "GenerativeLLMClient",
    "LLMClient",
    "LLMClientError",
    "LLMDecision",
    "MockLLMClient",
    "_build_system_prompt",
    "_build_user_prompt",
    "_extract_json_object",
    "_extract_server_latency",
    "_format_flat_history",
    "_format_flat_plan",
    "load_claude_settings_env",
]
