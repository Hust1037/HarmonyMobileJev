"""Traditional Generative LLM / VLM client (System Two) for HarmonyMobileJev.

Supports:
1. Anthropic Messages API (`/v1/messages`) — works out-of-the-box with MiniMax Claude
   endpoint (`https://api.minimaxi.com/anthropic`), official Anthropic, etc.
2. OpenAI-compatible Chat Completions API (`/chat/completions`) — works with OpenAI,
   DeepSeek, Ollama, OpenRouter, vLLM, etc.
3. Automatic config discovery from environment variables or `~/.claude/settings.json`.
4. Optional screenshot Base64 multimodal attachment with automatic text-only fallback
   if the configured model rejects image blocks.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .output_schema import (
    OutputValidationError,
    build_manager_tool,
    build_mobile_action_tool,
    build_planner_tool,
    extract_valid_screen_indices,
    resolve_output_token_budget,
    to_anthropic_tool,
    to_openai_tool,
    validate_and_sanitize_decision,
    validate_and_sanitize_manager_response,
    validate_and_sanitize_plan,
)
from .prompts import (
    _PLANNER_SYSTEM_PROMPT,
    _build_manager_system_prompt,
    _build_manager_user_prompt,
    _build_system_prompt,
    _build_user_prompt,
    _format_flat_history,
    _format_flat_plan,
)


class LLMClientError(RuntimeError):
    """Raised when traditional LLM / VLM invocation fails."""


@dataclass
class LLMDecision:
    action: str
    target_index: int | None = None
    tap_xy: tuple[int, int] | None = None
    grid_cell: str | None = None
    text: str | None = None
    bundle_name: str | None = None
    submit: bool = False
    reasoning: str = ""
    memory: list[str] = field(default_factory=list)
    subgoal: str = ""  # Atomic next sub-objective handed to System One (Jev)
    done_when: str = ""  # Completion criterion telling Jev when `subgoal` is satisfied
    executor_steps: int | None = None  # Bounded Jev step budget before returning to Manager
    text_bindings: dict[str, str] = field(default_factory=dict)  # Slot -> concrete text bindings
    step_status: str = ""  # "done" | "in_progress" | "" for structured PlanState
    step_result: str = ""  # Extracted fact / summary recorded when step_status == "done"
    replan: list[dict[str, Any]] = field(default_factory=list)  # Optional replacement remaining steps
    handoff: str = "jev"  # "jev" (hand back to System One) | "llm" (keep System Two next step)
    audit_findings: list[dict[str, Any]] = field(default_factory=list)
    # --- Manager-protocol fields (Mobilerun-aligned Manager–Executor loop) ---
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
        grid_mode: bool = False,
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


def _extract_json_object(raw_text: str) -> dict[str, Any]:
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
        claude_env = load_claude_settings_env()

        self.provider = (
            provider
            or os.getenv("LLM_PROVIDER")
            or ("anthropic" if (os.getenv("ANTHROPIC_AUTH_TOKEN") or os.getenv("ANTHROPIC_API_KEY") or claude_env.get("ANTHROPIC_AUTH_TOKEN")) else "openai")
        ).lower()

        if self.provider == "anthropic":
            self.api_key = (
                api_key
                or os.getenv("LLM_API_KEY")
                or os.getenv("ANTHROPIC_AUTH_TOKEN")
                or os.getenv("ANTHROPIC_API_KEY")
                or claude_env.get("ANTHROPIC_AUTH_TOKEN")
                or claude_env.get("ANTHROPIC_API_KEY")
                or ""
            )
            self.base_url = (
                base_url
                or os.getenv("LLM_BASE_URL")
                or os.getenv("ANTHROPIC_BASE_URL")
                or claude_env.get("ANTHROPIC_BASE_URL")
                or "https://api.anthropic.com"
            ).rstrip("/")
            self.model = (
                model
                or os.getenv("LLM_MODEL")
                or os.getenv("ANTHROPIC_MODEL")
                or claude_env.get("ANTHROPIC_MODEL")
                or "claude-3-5-sonnet-latest"
            )
        else:
            self.api_key = (
                api_key
                or os.getenv("LLM_API_KEY")
                or os.getenv("OPENAI_API_KEY")
                or ""
            )
            self.base_url = (
                base_url
                or os.getenv("LLM_BASE_URL")
                or os.getenv("OPENAI_BASE_URL")
                or "https://api.openai.com/v1"
            ).rstrip("/")
            self.model = model or os.getenv("LLM_MODEL") or "gpt-4o-mini"

        if not self.api_key:
            raise LLMClientError(
                f"Missing API key for LLM provider `{self.provider}`. "
                "Set ANTHROPIC_AUTH_TOKEN / OPENAI_API_KEY / LLM_API_KEY, "
                "or configure `~/.claude/settings.json`."
            )
        self.timeout_sec = timeout_sec
        self._vision_rejected = False
        self._tools_rejected = False
        self._thinking_rejected = False
        self._model_uses_thinking = False
        self._ssl_ctx = ssl.create_default_context()
        if hasattr(ssl, "OP_IGNORE_UNEXPECTED_EOF"):
            self._ssl_ctx.options |= ssl.OP_IGNORE_UNEXPECTED_EOF
        env_vision = os.getenv("LLM_ENABLE_VISION")
        if env_vision is not None:
            self.enable_vision = env_vision.strip().lower() not in {"0", "false", "no"}
        else:
            self.enable_vision = enable_vision
        env_tools = os.getenv("HMJEV_LLM_TOOLS")
        if env_tools is not None:
            self.enable_tools = env_tools.strip().lower() not in {"0", "false", "no"}
        else:
            self.enable_tools = enable_tools

    def _invoke_with_capability_fallback(
        self,
        *,
        sys_prompt: str,
        user_prompt: str,
        img_b64: str | None,
        media_type: str,
        max_tokens: int,
        tool_spec: dict[str, Any] | None,
        grid_mode: bool = False,
    ) -> tuple[str, int, int, float | None, str | None]:
        active_img = img_b64
        active_tool = tool_spec if (self.enable_tools and not self._tools_rejected) else None
        thinking_floor = 2048 if max_tokens >= 1000 else 1536
        active_max_tokens = max(max_tokens, thinking_floor) if self._model_uses_thinking else max_tokens
        eff_sys_prompt = (
            f"{sys_prompt}\nCRITICAL: Keep internal thinking <= 50 words (2 brief sentences max) and emit the tool call/JSON immediately."
            if self._model_uses_thinking
            else sys_prompt
        )
        empty_retries = 0
        while True:
            try:
                raw_text, in_tok, out_tok, srv_ms = self._call_api(
                    eff_sys_prompt,
                    user_prompt,
                    active_img,
                    media_type=media_type,
                    max_tokens=active_max_tokens,
                    tool_spec=active_tool,
                )
                if not raw_text.strip() and empty_retries < 2:
                    empty_retries += 1
                    had_thinking = self._model_uses_thinking
                    self._model_uses_thinking = True
                    eff_sys_prompt = (
                        f"{sys_prompt}\nCRITICAL: Keep internal thinking <= 50 words (2 brief sentences max) and emit the tool call/JSON immediately."
                    )
                    active_max_tokens = min(max(active_max_tokens * 2, thinking_floor), 3072)
                    if active_tool is not None and (not had_thinking or empty_retries >= 2):
                        self._tools_rejected = True
                        active_tool = None
                    continue
                return raw_text, in_tok, out_tok, srv_ms, active_img
            except LLMClientError as exc:
                err_low = str(exc).lower()
                is_4xx = "http 400" in err_low or "http 422" in err_low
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
                if active_img is not None and not grid_mode:
                    self.enable_vision = False
                    self._vision_rejected = True
                    active_img = None
                    continue
                raise

    def plan(
        self,
        *,
        goal: str,
        installed_apps: list[str] | None = None,
    ) -> tuple[list[dict[str, Any]], int, int, float]:
        """Decompose a natural-language goal into typed PlanSteps (1 fast text-only call)."""
        parts = [f"Goal: {goal}"]
        if installed_apps:
            parts.append(f"InstalledApps: {', '.join(installed_apps[:40])}")
        parts.append("Respond with structured plan only.")
        user_prompt = "\n\n".join(parts)
        planner_tool = build_planner_tool()
        t0 = time.perf_counter()
        raw_text, in_tok, out_tok, _, _ = self._invoke_with_capability_fallback(
            sys_prompt=_PLANNER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            img_b64=None,
            media_type="image/png",
            max_tokens=1200,
            tool_spec=planner_tool,
        )
        try:
            parsed = _extract_json_object(raw_text)
        except (json.JSONDecodeError, ValueError, KeyError):
            retry_prompt = (
                user_prompt
                + '\n\nPrevious response was empty or invalid. Return ONLY raw JSON matching {"steps": [...]}.'
            )
            raw_text2, in2, out2, _, _ = self._invoke_with_capability_fallback(
                sys_prompt=_PLANNER_SYSTEM_PROMPT,
                user_prompt=retry_prompt,
                img_b64=None,
                media_type="image/png",
                max_tokens=4096,
                tool_spec=None,
            )
            in_tok += in2
            out_tok += out2
            parsed = _extract_json_object(raw_text2)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        steps = validate_and_sanitize_plan(parsed)
        return steps, in_tok, out_tok, latency_ms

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
        grid_mode: bool = False,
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
            )
        has_plan = bool(plan_steps)
        sys_prompt = _build_system_prompt(
            mode,
            grid_mode=grid_mode,
            role=role,
            has_plan=has_plan,
        )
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
        max_tokens = resolve_output_token_budget(
            mode=mode,
            role=role,
            has_plan=has_plan,
            grid_mode=grid_mode,
        )
        img_b64: str | None = None
        media_type = "image/png"
        use_vision = (
            (self.enable_vision or grid_mode or (force_vision and not self._vision_rejected))
            and screenshot_path is not None
            and screenshot_path.is_file()
        )
        if use_vision and screenshot_path is not None:
            img_b64, media_type = self._encode_screenshot_b64(
                screenshot_path,
                max_dim=1024 if grid_mode else 768,
            )

        allow_tap_xy = bool(
            use_vision and ("VisualFallbackHint:" in screen_state or mode == "audit")
        )
        if not use_vision and not grid_mode and "VisualFallbackHint:" in screen_state:
            user_prompt += (
                "\n\n[No-Vision] No screenshot attached; do NOT output `tap_xy`. "
                "Use BACK, HOME, OPEN_APP, SCROLL, WAIT, or visible indices."
            )
        tool_spec = build_mobile_action_tool(
            mode=mode,
            role=role,
            has_plan=has_plan,
            grid_mode=grid_mode,
            allow_tap_xy=allow_tap_xy,
            allow_app_launch=bool(installed_apps) or role == "manager",
        )

        t0 = time.perf_counter()
        raw_text = ""
        total_in_tok = 0
        total_out_tok = 0
        srv_ms: float | None = None
        sanitized: dict[str, Any] | None = None
        repair_reason = ""
        for attempt in range(3):
            if attempt == 0:
                prompt_to_send = user_prompt
            else:
                prompt_to_send = (
                    f"{user_prompt}\n\n"
                    f"[Output Repair {attempt}/2] Previous response failed schema validation: {repair_reason}\n"
                    "Be brief and fix ONLY the error above immediately."
                )
            raw_text, in_tok, out_tok, call_srv_ms, img_b64 = self._invoke_with_capability_fallback(
                sys_prompt=sys_prompt,
                user_prompt=prompt_to_send,
                img_b64=img_b64,
                media_type=media_type,
                max_tokens=max_tokens,
                tool_spec=tool_spec,
                grid_mode=grid_mode,
            )
            total_in_tok += in_tok
            total_out_tok += out_tok
            if call_srv_ms is not None:
                srv_ms = (srv_ms or 0.0) + call_srv_ms
            try:
                parsed = _extract_json_object(raw_text)
                sanitized = validate_and_sanitize_decision(
                    parsed,
                    mode=mode,
                    role=role,
                    has_plan=has_plan,
                    grid_mode=grid_mode,
                    valid_indices=valid_indices,
                    plan_steps=plan_steps,
                    allow_tap_xy=allow_tap_xy,
                )
                break
            except (json.JSONDecodeError, OutputValidationError, ValueError) as exc:
                repair_reason = str(exc)
                if attempt == 2:
                    raise LLMClientError(
                        f"Failed Mobilerun output validation after 3 attempts ({repair_reason}): {raw_text[:240]}"
                    ) from exc
        assert sanitized is not None
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return LLMDecision(
            action=sanitized["action"],
            target_index=sanitized["target_index"],
            tap_xy=sanitized["tap_xy"],
            grid_cell=sanitized["grid_cell"],
            text=sanitized["text"],
            bundle_name=sanitized["bundle_name"],
            submit=sanitized["submit"],
            reasoning=sanitized["reasoning"],
            memory=sanitized["memory"],
            subgoal=sanitized["subgoal"],
            done_when=sanitized["done_when"],
            executor_steps=sanitized["executor_steps"],
            text_bindings=sanitized["text_bindings"],
            step_status=sanitized["step_status"],
            step_result=sanitized["step_result"],
            replan=sanitized["replan"],
            handoff=sanitized["handoff"],
            audit_findings=sanitized["audit_findings"],
            input_tokens=total_in_tok,
            output_tokens=total_out_tok,
            latency_ms=latency_ms,
            server_latency_ms=srv_ms,
            model=self.model,
            raw_text=raw_text,
        )

    def _decide_manager(
        self,
        *,
        mode: str,
        goal: str,
        screen_state: str,
        recent_actions: list[dict[str, Any]],
        installed_apps: list[str] | None = None,
        screenshot_path: Path | None = None,
        working_memory: list[str] | None = None,
        force_vision: bool = False,
        app_hints: list[str] | None = None,
        session_summary: str = "",
        max_context_chars: int | None = None,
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
    ) -> LLMDecision:
        """Mobilerun-aligned Manager decision protocol (plan/subgoal/finish/direct action)."""
        sys_prompt = _build_manager_system_prompt(
            mode, backend_note=backend_note, checklist_mode=checklist_mode
        )
        user_prompt = _build_manager_user_prompt(
            goal=goal,
            screen_state=screen_state,
            recent_actions=recent_actions,
            installed_apps=installed_apps,
            plan_text=plan_text,
            current_subgoal=current_subgoal,
            progress_summary=progress_summary,
            working_memory=working_memory,
            app_hints=app_hints,
            session_summary=session_summary,
            device_date=device_date,
            previous_screen_state=previous_screen_state,
            error_history=error_history,
            pending_messages=pending_user_messages,
            backend_note=backend_note,
            max_context_chars=max_context_chars,
            checklist_text=checklist_text,
            escalation_note=escalation_note,
        )
        valid_indices = extract_valid_screen_indices(screen_state)
        max_tokens = 900
        img_b64: str | None = None
        media_type = "image/png"
        use_vision = (
            (self.enable_vision or (force_vision and not self._vision_rejected))
            and screenshot_path is not None
            and screenshot_path.is_file()
        )
        if use_vision and screenshot_path is not None:
            img_b64, media_type = self._encode_screenshot_b64(screenshot_path, max_dim=768)
        allow_tap_xy = bool(use_vision)
        if not use_vision and "VisualFallbackHint:" in screen_state:
            user_prompt += (
                "\n\n[No-Vision] No screenshot attached; do NOT output `tap_xy`. "
                "Use visible indices or deterministic actions."
            )
        tool_spec = build_manager_tool(checklist_mode=checklist_mode)
        t0 = time.perf_counter()
        raw_text = ""
        total_in_tok = 0
        total_out_tok = 0
        srv_ms: float | None = None
        sanitized: dict[str, Any] | None = None
        repair_reason = ""
        for attempt in range(3):
            prompt_to_send = user_prompt if attempt == 0 else (
                f"{user_prompt}\n\n"
                f"[Output Repair {attempt}/2] Previous response failed schema validation: {repair_reason}\n"
                "Return ONLY the corrected JSON object."
            )
            raw_text, in_tok, out_tok, call_srv_ms, img_b64 = self._invoke_with_capability_fallback(
                sys_prompt=sys_prompt,
                user_prompt=prompt_to_send,
                img_b64=img_b64,
                media_type=media_type,
                max_tokens=max_tokens,
                tool_spec=tool_spec,
                grid_mode=False,
            )
            total_in_tok += in_tok
            total_out_tok += out_tok
            if call_srv_ms is not None:
                srv_ms = (srv_ms or 0.0) + call_srv_ms
            try:
                parsed = _extract_json_object(raw_text)
                sanitized = validate_and_sanitize_manager_response(
                    parsed,
                    valid_indices=valid_indices,
                    allow_tap_xy=allow_tap_xy,
                    mode=mode,
                    checklist_mode=checklist_mode,
                )
                break
            except (json.JSONDecodeError, OutputValidationError, ValueError) as exc:
                repair_reason = str(exc)
                if attempt == 2:
                    raise LLMClientError(
                        f"Failed Manager output validation after 3 attempts ({repair_reason}): {raw_text[:240]}"
                    ) from exc
        assert sanitized is not None
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return LLMDecision(
            action=sanitized["action"] or "",
            target_index=sanitized["target_index"],
            tap_xy=sanitized["tap_xy"],
            text=sanitized["text"],
            bundle_name=sanitized["bundle_name"],
            submit=sanitized["submit"],
            reasoning=sanitized["reasoning"],
            memory=sanitized["memory"],
            subgoal=sanitized["subgoal"],
            text_bindings=sanitized["text_bindings"],
            audit_findings=sanitized["audit_findings"],
            plan=sanitized["plan"],
            progress_summary=sanitized["progress_summary"],
            answer=sanitized["answer"],
            request_accomplished=sanitized["request_accomplished"],
            input_text=sanitized["input_text"],
            checklist=sanitized.get("checklist"),
            reopen_ids=list(sanitized.get("reopen_ids") or []),
            input_tokens=total_in_tok,
            output_tokens=total_out_tok,
            latency_ms=latency_ms,
            server_latency_ms=srv_ms,
            model=self.model,
            raw_text=raw_text,
        )

    @staticmethod
    def _encode_screenshot_b64(screenshot_path: Path, max_dim: int = 1024) -> tuple[str, str]:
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
            url = (
                self.base_url
                if self.base_url.endswith("/v1/messages")
                else f"{self.base_url}/v1/messages"
            )
            content: Any
            if img_b64:
                content = [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": img_b64,
                        },
                    },
                    {"type": "text", "text": user_prompt},
                ]
            else:
                content = user_prompt

            payload: dict[str, Any] = {
                "model": self.model,
                "max_tokens": max_tokens,
                "temperature": 0.1,
                "system": sys_prompt,
                "messages": [{"role": "user", "content": content}],
            }
            if not self._thinking_rejected:
                payload["thinking"] = {"type": "disabled"}
            if tool_spec is not None:
                tools, choice = to_anthropic_tool(tool_spec)
                payload["tools"] = tools
                payload["tool_choice"] = choice
            headers = {
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "Authorization": f"Bearer {self.api_key}",
                "anthropic-version": "2023-06-01",
                "User-Agent": "harmony-mobile-jev/0.2.0",
            }
            raw, resp_hdrs = self._post_json(url, payload, headers)
            blocks = raw.get("content") or []
            if any(isinstance(b, dict) and b.get("type") == "thinking" for b in blocks):
                self._model_uses_thinking = True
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
            srv_ms = _extract_server_latency(raw, resp_hdrs)
            return (
                out_text,
                in_tok,
                int(usage.get("output_tokens", 0)),
                srv_ms,
            )

        # OpenAI-compatible Chat Completions
        url = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else f"{self.base_url}/chat/completions"
        )
        user_content: Any
        if img_b64:
            user_content = [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{img_b64}"}},
            ]
        else:
            user_content = user_prompt

        payload = {
            "model": self.model,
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
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "harmony-mobile-jev/0.2.0",
        }
        raw, resp_hdrs = self._post_json(url, payload, headers)
        choices = raw.get("choices") or []
        msg_text = ""
        if choices:
            msg = choices[0].get("message") or {}
            if msg.get("reasoning_content"):
                self._model_uses_thinking = True
            t_calls = msg.get("tool_calls") or []
            if t_calls and isinstance(t_calls, list) and isinstance(t_calls[0], dict):
                fn_obj = t_calls[0].get("function") or {}
                if fn_obj.get("arguments"):
                    msg_text = str(fn_obj["arguments"])
            if not msg_text:
                msg_text = str(msg.get("content") or "")
        usage = raw.get("usage") or {}
        srv_ms = _extract_server_latency(raw, resp_hdrs)
        return (
            msg_text,
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
            srv_ms,
        )

    def _build_ssl_context(self, *, force_tls12: bool = False) -> ssl.SSLContext:
        ctx = ssl.create_default_context()
        if hasattr(ssl, "OP_IGNORE_UNEXPECTED_EOF"):
            ctx.options |= ssl.OP_IGNORE_UNEXPECTED_EOF
        if force_tls12 and hasattr(ssl, "TLSVersion"):
            ctx.maximum_version = ssl.TLSVersion.TLSv1_2
        return ctx

    def _post_json(
        self, url: str, payload: dict[str, Any], headers: dict[str, str]
    ) -> tuple[dict[str, Any], dict[str, str]]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_err: Exception | None = None
        retryable_codes = {429, 500, 502, 503, 504, 520, 522, 524, 529}
        force_tls12 = False
        for attempt in range(3):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            ctx = (
                self._build_ssl_context(force_tls12=True)
                if force_tls12
                else getattr(self, "_ssl_ctx", None) or self._build_ssl_context()
            )
            opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
            try:
                with opener.open(req, timeout=self.timeout_sec) as resp:
                    hdrs = {k.lower(): v for k, v in resp.headers.items()}
                    return json.loads(resp.read().decode("utf-8")), hdrs
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
                if exc.code in retryable_codes and attempt < 2:
                    last_err = exc
                    time.sleep(0.8 * (attempt + 1))
                    continue
                raise LLMClientError(f"LLM HTTP {exc.code} from {url}: {err_body}") from exc
            except (urllib.error.URLError, ssl.SSLError, TimeoutError, OSError) as exc:
                last_err = exc
                err_reason = str(getattr(exc, "reason", exc)).lower()
                if "unexpected_eof_while_reading" in err_reason or "eof occurred" in err_reason:
                    force_tls12 = True
                if attempt < 2:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise LLMClientError(f"LLM request failed ({url}): {exc}") from exc
        raise LLMClientError(f"LLM request failed ({url}): {last_err}")


def _extract_server_latency(raw: dict[str, Any], headers: dict[str, str]) -> float | None:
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
        grid_mode: bool = False,
        working_memory: list[str] | None = None,
        plan_steps: list[dict[str, Any]] | None = None,
        force_vision: bool = False,
        role: str = "manager",
        app_hints: list[str] | None = None,
        session_summary: str = "",
        max_context_chars: int | None = None,
        **_extra: Any,
    ) -> LLMDecision:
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

        # Goal completion check
        if "wlan" in goal.lower() and "wlan 设置" in low:
            return LLMDecision(
                action="DONE",
                reasoning="Target WLAN settings page reached",
                input_tokens=420,
                output_tokens=45,
                latency_ms=480.0,
                model="mock-llm",
            )

        # WebView visual fallback: tap center or go back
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

        # Pick matching element index from Elements list (more specific sub-goals first)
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

        # Fallback: first clickable element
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
