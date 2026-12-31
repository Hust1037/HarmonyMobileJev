"""HTTP POST retry/TLS transport and LLM capability fallback helpers."""

from __future__ import annotations

import json
import logging
import ssl
import time
import urllib.error
import urllib.request
from typing import Any, Callable

_logger = logging.getLogger(__name__)

from .llm_types import LLMClientError, LLMDecision, build_ssl_context, extract_json_object
from .output_schema import (
    OutputValidationError,
    build_final_review_tool,
    build_manager_tool,
    extract_valid_screen_indices,
    validate_and_sanitize_manager_response,
)
from .prompts import (
    _build_final_review_system_prompt,
    _build_final_review_user_prompt,
    _build_manager_system_prompt,
    _build_manager_user_prompt,
)


def post_json_with_retry(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout_sec: float,
    default_ssl_ctx: ssl.SSLContext | None,
    ssl_ctx_builder: Callable[..., ssl.SSLContext] = build_ssl_context,
    max_attempts: int = 2,
    deadline_monotonic: float | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """POST JSON payload with bounded transient HTTP/TLS retry, attempt logging & TLS 1.2 EOF fallback."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_err: Exception | None = None
    retryable_codes = {429, 500, 502, 503, 504, 520, 522, 524, 529}
    force_tls12 = False
    model = str(payload.get("model") or "")
    attempts = max(1, int(max_attempts))
    for attempt in range(attempts):
        eff_timeout = float(timeout_sec)
        if deadline_monotonic is not None:
            remaining = deadline_monotonic - time.monotonic()
            if remaining < 1.5:
                raise LLMClientError(
                    f"LLM call budget exhausted before attempt {attempt + 1}/{attempts} ({url}): {last_err}"
                )
            eff_timeout = min(eff_timeout, remaining)
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        ctx = (
            ssl_ctx_builder(force_tls12=True)
            if force_tls12
            else default_ssl_ctx or ssl_ctx_builder()
        )
        opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
        t_att = time.perf_counter()
        try:
            with opener.open(req, timeout=eff_timeout) as resp:
                hdrs = {k.lower(): v for k, v in resp.headers.items()}
                data = json.loads(resp.read().decode("utf-8"))
                att_ms = (time.perf_counter() - t_att) * 1000.0
                if attempt > 0 or att_ms >= 15000.0:
                    _logger.warning(
                        "LLM HTTP slow/retried ok attempt=%d/%d model=%s elapsed=%.0fms timeout=%.1fs max_tokens=%s",
                        attempt + 1,
                        attempts,
                        model,
                        att_ms,
                        eff_timeout,
                        payload.get("max_tokens"),
                    )
                return data, hdrs
        except urllib.error.HTTPError as exc:
            att_ms = (time.perf_counter() - t_att) * 1000.0
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
            can_retry = (
                exc.code in retryable_codes
                and attempt + 1 < attempts
                and (deadline_monotonic is None or (deadline_monotonic - time.monotonic()) >= 3.0)
            )
            _logger.warning(
                "LLM HTTP %d attempt=%d/%d model=%s elapsed=%.0fms retry=%s",
                exc.code,
                attempt + 1,
                attempts,
                model,
                att_ms,
                can_retry,
            )
            if can_retry:
                last_err = exc
                time.sleep(0.8 * (attempt + 1))
                continue
            raise LLMClientError(f"LLM HTTP {exc.code} from {url}: {err_body}") from exc
        except (urllib.error.URLError, ssl.SSLError, TimeoutError, OSError) as exc:
            att_ms = (time.perf_counter() - t_att) * 1000.0
            last_err = exc
            err_reason = str(getattr(exc, "reason", exc)).lower()
            if "unexpected_eof_while_reading" in err_reason or "eof occurred" in err_reason:
                force_tls12 = True
            can_retry = (
                attempt + 1 < attempts
                and (deadline_monotonic is None or (deadline_monotonic - time.monotonic()) >= 3.0)
            )
            _logger.warning(
                "LLM transport error attempt=%d/%d model=%s elapsed=%.0fms timeout=%.1fs err=%s retry=%s",
                attempt + 1,
                attempts,
                model,
                att_ms,
                eff_timeout,
                type(exc).__name__,
                can_retry,
            )
            if can_retry:
                time.sleep(0.5 * (attempt + 1))
                continue
            raise LLMClientError(f"LLM request failed ({url}): {exc}") from exc
    raise LLMClientError(f"LLM request failed ({url}): {last_err}")


def run_repair_loop(
    client: Any,
    *,
    sys_prompt: str,
    user_prompt: str,
    img_b64: str | None,
    media_type: str,
    max_tokens: int,
    tool_spec: dict[str, Any] | None,
    validator: Callable[[dict[str, Any]], dict[str, Any]],
    repair_suffix: str,
    error_prefix: str,
) -> tuple[dict[str, Any], str, int, int, float | None, float]:
    """Execute up to 3 structured-output repair attempts using client's fallback invoker."""
    t0 = time.perf_counter()
    raw_text = ""
    total_in_tok = 0
    total_out_tok = 0
    srv_ms: float | None = None
    sanitized: dict[str, Any] | None = None
    repair_reason = ""
    for attempt in range(3):
        prompt_to_send = (
            user_prompt
            if attempt == 0
            else (
                f"{user_prompt}\n\n"
                f"[Output Repair {attempt}/2] Previous response failed schema validation: {repair_reason}\n"
                f"{repair_suffix}"
            )
        )
        raw_text, in_tok, out_tok, call_srv_ms, img_b64 = client._invoke_with_capability_fallback(
            sys_prompt=sys_prompt,
            user_prompt=prompt_to_send,
            img_b64=img_b64,
            media_type=media_type,
            max_tokens=max_tokens,
            tool_spec=tool_spec,
        )
        total_in_tok += in_tok
        total_out_tok += out_tok
        if call_srv_ms is not None:
            srv_ms = (srv_ms or 0.0) + call_srv_ms
        try:
            parsed = extract_json_object(raw_text)
            sanitized = validator(parsed)
            break
        except (json.JSONDecodeError, OutputValidationError, ValueError) as exc:
            repair_reason = str(exc)
            _logger.warning(
                "LLM output repair %d/3 (%s): %s (in=%d, out=%d, elapsed=%.0fms)",
                attempt + 1,
                error_prefix,
                repair_reason[:160],
                total_in_tok,
                total_out_tok,
                (time.perf_counter() - t0) * 1000.0,
            )
            if attempt == 2:
                raise LLMClientError(
                    f"{error_prefix} after 3 attempts ({repair_reason}): {raw_text[:240]}"
                ) from exc
    assert sanitized is not None
    return sanitized, raw_text, total_in_tok, total_out_tok, srv_ms, (time.perf_counter() - t0) * 1000.0


def build_decision_from_sanitized(
    sanitized: dict[str, Any],
    *,
    raw_text: str,
    in_tok: int,
    out_tok: int,
    srv_ms: float | None,
    latency_ms: float,
    model: str,
    manager_mode: bool = False,
) -> LLMDecision:
    """Construct `LLMDecision` from validated output dict."""
    if manager_mode:
        return LLMDecision(
            action=sanitized["action"] or "",
            target_index=sanitized["target_index"],
            tap_xy=sanitized["tap_xy"],
            tap_xy_normalized=bool(sanitized.get("tap_xy_normalized", False)),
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
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            server_latency_ms=srv_ms,
            model=model,
            raw_text=raw_text,
        )
    return LLMDecision(
        action=sanitized["action"],
        target_index=sanitized["target_index"],
        tap_xy=sanitized["tap_xy"],
        tap_xy_normalized=bool(sanitized.get("tap_xy_normalized", False)),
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
        input_tokens=in_tok,
        output_tokens=out_tok,
        latency_ms=latency_ms,
        server_latency_ms=srv_ms,
        model=model,
        raw_text=raw_text,
    )


def run_manager_decision(client: Any, kwargs: dict[str, Any]) -> LLMDecision:
    """Execute Manager-protocol LLM decision (plan/subgoal/checklist/finish/direct action)."""
    mode = kwargs["mode"]
    screen_state = kwargs["screen_state"]
    checklist_mode = bool(kwargs.get("checklist_mode", False))
    final_review_mode = bool(kwargs.get("final_review_mode", False))
    if final_review_mode:
        sys_prompt = _build_final_review_system_prompt()
        user_prompt = _build_final_review_user_prompt(
            goal=kwargs["goal"],
            screen_state=screen_state,
            recent_actions=kwargs["recent_actions"],
            checklist_text=kwargs.get("checklist_text", ""),
            working_memory=kwargs.get("working_memory"),
            device_date=kwargs.get("device_date", ""),
            max_context_chars=kwargs.get("max_context_chars"),
        )
    else:
        sys_prompt = _build_manager_system_prompt(
            mode,
            backend_note=kwargs.get("backend_note", ""),
            checklist_mode=checklist_mode,
        )
        user_prompt = _build_manager_user_prompt(
            goal=kwargs["goal"],
            screen_state=screen_state,
            recent_actions=kwargs["recent_actions"],
            installed_apps=kwargs.get("installed_apps"),
            plan_text=kwargs.get("plan_text", ""),
            current_subgoal=kwargs.get("current_subgoal", ""),
            progress_summary=kwargs.get("progress_summary", ""),
            working_memory=kwargs.get("working_memory"),
            app_hints=kwargs.get("app_hints"),
            session_summary=kwargs.get("session_summary", ""),
            device_date=kwargs.get("device_date", ""),
            previous_screen_state=kwargs.get("previous_screen_state", ""),
            error_history=kwargs.get("error_history"),
            pending_messages=kwargs.get("pending_user_messages"),
            backend_note=kwargs.get("backend_note", ""),
            max_context_chars=kwargs.get("max_context_chars"),
            checklist_text=kwargs.get("checklist_text", ""),
            escalation_note=kwargs.get("escalation_note", ""),
        )
    valid_indices = extract_valid_screen_indices(screen_state)
    img_b64, media_type, use_vision, user_prompt = client._prepare_vision(
        screen_state=screen_state,
        user_prompt=user_prompt,
        screenshot_path=kwargs.get("screenshot_path"),
        force_vision=bool(kwargs.get("force_vision", False)),
        allow_fallback_xy_only_with_vision=False,
    )
    shot = kwargs.get("screenshot_path")
    client._last_prompt_debug = {
        "role": "manager",
        "mode": mode,
        "system_prompt": sys_prompt,
        "user_prompt": user_prompt,
        "used_vision": bool(use_vision),
        "screenshot_path": str(shot) if shot else None,
    }
    tool_spec = (
        build_final_review_tool(allow_tap_xy=bool(use_vision))
        if final_review_mode
        else build_manager_tool(checklist_mode=checklist_mode, allow_tap_xy=bool(use_vision))
    )
    max_tokens = 900 if final_review_mode else 8092
    prev_budget = getattr(client, "_active_call_budget", None)
    mgr_timeout = min(float(getattr(client, "timeout_sec", 45.0) or 45.0), 25.0)
    client._active_call_budget = (mgr_timeout, 2, time.monotonic() + 45.0)
    try:
        sanitized, raw_text, in_tok, out_tok, srv_ms, latency_ms = run_repair_loop(
            client,
            sys_prompt=sys_prompt,
            user_prompt=user_prompt,
            img_b64=img_b64,
            media_type=media_type,
            max_tokens=max_tokens,
            tool_spec=tool_spec,
            validator=lambda parsed: validate_and_sanitize_manager_response(
                parsed,
                valid_indices=valid_indices,
                allow_tap_xy=bool(use_vision),
                mode=mode,
                checklist_mode=checklist_mode,
                normalized_tap_xy=bool(use_vision),
            ),
            repair_suffix="Return ONLY the corrected JSON object.",
            error_prefix="Failed Manager output validation",
        )
    finally:
        client._active_call_budget = prev_budget
    return build_decision_from_sanitized(
        sanitized,
        raw_text=raw_text,
        in_tok=in_tok,
        out_tok=out_tok,
        srv_ms=srv_ms,
        latency_ms=latency_ms,
        model=client.model,
        manager_mode=True,
    )
