"""Mobilerun-aligned LLM action constraints, tool schemas, and validation rules."""

from __future__ import annotations

import re
from typing import Any

from .manager_schema import (
    DECISION_ACTIONS,
    PLAN_STEP_KINDS,
    ROLE_OUTPUT_TOKEN_BUDGETS,
    OutputValidationError,
    build_final_review_tool,
    build_manager_tool,
    extract_valid_screen_indices,
    parse_audit_findings,
    parse_int_or_none,
    parse_memory_items,
    parse_text_bindings,
    parse_xy_or_none,
    resolve_output_token_budget,
    to_anthropic_tool,
    to_openai_tool,
    validate_and_sanitize_manager_response,
)
from .planner import is_non_keyboard_selection_step

_UNCONFIRMED_DONE_RE = re.compile(
    r"(?:"
    r"(?:尚未|还未|仍未|未(?:能)?)(?:确认|选择|选中|勾选|设置|修改|切换|完成|满足)"
    r"|需(?:先|要)?(?:在|点|去)[^\n。；;]{1,24}(?:选|改|设|点|切)"
    r"|(?:not\s+yet\s+(?:selected|set|confirmed|filtered)|unconfirmed|remaining\s+condition)"
    r")",
    re.IGNORECASE,
)


def build_mobile_action_tool(
    *,
    mode: str,
    role: str = "manager",
    has_plan: bool = True,
    allow_tap_xy: bool = True,
    allow_app_launch: bool = True,
) -> dict[str, Any]:
    """Build a compact role-scoped JSON Schema tool definition for native tool-calling."""
    effective_allow_launch = bool(allow_app_launch)
    allowed_actions = [a for a in DECISION_ACTIONS if effective_allow_launch or a != "OPEN_APP"]
    props: dict[str, Any] = {
        "action": {"type": "string", "enum": allowed_actions},
        "reasoning": {"type": "string", "description": "Concise 1-sentence reason (or full answer if DONE)."},
    }
    required = ["action", "reasoning"]

    props["target_index"] = {"type": ["integer", "null"]}
    if allow_tap_xy:
        props["tap_xy"] = {
            "type": ["array", "null"],
            "items": {"type": "integer"},
            "minItems": 2,
            "maxItems": 2,
            "description": "Normalized [x, y] in 0..1000 (top-left [0,0], bottom-right [1000,1000]) when screenshot is attached.",
        }
    props["text"] = {"type": ["string", "null"]}
    props["submit"] = {"type": "boolean"}
    if effective_allow_launch:
        props["bundle_name"] = {"type": ["string", "null"]}
    props["handoff"] = {"type": "string", "enum": ["jev", "llm"]}

    include_plan_fields = (role == "manager") or has_plan or (mode == "audit")
    if include_plan_fields:
        props["memory"] = {"type": "array", "items": {"type": "string"}, "maxItems": 4}
        props["subgoal"] = {"type": "string"}
        props["done_when"] = {"type": "string"}
        props["executor_steps"] = {"type": ["integer", "null"]}
        props["text_bindings"] = {
            "type": "array",
            "maxItems": 4,
            "items": {
                "type": "object",
                "properties": {"slot": {"type": "string"}, "value": {"type": "string"}},
                "required": ["slot", "value"],
            },
        }
        props["step_status"] = {"type": "string", "enum": ["in_progress", "done"]}
        props["step_result"] = {"type": "string"}
    else:
        props["memory"] = {"type": "array", "items": {"type": "string"}, "maxItems": 3}

    if role == "manager" and mode != "audit":
        props["replan"] = {
            "type": "array",
            "maxItems": 8,
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": list(PLAN_STEP_KINDS)},
                    "intent": {"type": "string"},
                    "target_app": {"type": ["string", "null"]},
                    "input_text": {"type": ["string", "null"]},
                    "target_count": {"type": "integer"},
                    "wait_sec": {"type": ["number", "null"]},
                    "done_when": {"type": ["string", "null"]},
                },
                "required": ["kind", "intent"],
            },
        }

    if mode == "audit":
        props["audit_findings"] = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "severity": {"type": "string", "enum": ["HIGH", "MEDIUM", "LOW"]},
                    "evidence": {"type": "string"},
                    "rule_ref": {"type": "string"},
                },
                "required": ["category", "severity", "evidence"],
            },
        }

    return {
        "name": "emit_mobile_action",
        "description": "Emit exactly one validated HarmonyOS GUI action and minimal state delta.",
        "input_schema": {
            "type": "object",
            "properties": props,
            "required": required,
            "additionalProperties": False,
        },
    }


def validate_and_sanitize_decision(
    parsed: dict[str, Any],
    *,
    mode: str,
    role: str = "manager",
    has_plan: bool = True,
    valid_indices: set[int] | None = None,
    plan_steps: list[dict[str, Any]] | None = None,
    allow_tap_xy: bool = True,
    allow_app_launch: bool = True,
    normalized_tap_xy: bool = False,
) -> dict[str, Any]:
    """Validate required fields, indices, and terminal gates; clamp all string/list lengths."""
    if not isinstance(parsed, dict):
        raise OutputValidationError("Response must be a JSON object.")

    raw_act = str(parsed.get("action") or "").strip().upper()
    if raw_act not in DECISION_ACTIONS:
        raise OutputValidationError(
            f"Unsupported action {raw_act!r}. Must be one of {', '.join(DECISION_ACTIONS)}."
        )

    target_index = parse_int_or_none(parsed.get("target_index"))
    tap_xy = parse_xy_or_none(parsed.get("tap_xy"))
    raw_text = parsed.get("text")
    text = str(raw_text) if raw_text is not None else None
    raw_bundle = parsed.get("bundle_name")
    bundle_name = str(raw_bundle).strip() if raw_bundle is not None and str(raw_bundle).strip() else None

    if not allow_tap_xy and tap_xy is not None:
        if target_index is None and raw_act in {"TAP", "LONG_PRESS", "TYPE_TEXT"}:
            raise OutputValidationError(
                "tap_xy is disabled without a screenshot; use a visible 'target_index' or BACK/HOME/OPEN_APP/SCROLL/WAIT."
            )
        tap_xy = None
    if tap_xy is not None and normalized_tap_xy and not (
        0 <= tap_xy[0] <= 1000 and 0 <= tap_xy[1] <= 1000
    ):
        raise OutputValidationError(
            f"tap_xy={list(tap_xy)} must be within normalized 0..1000 range."
        )
    if target_index is not None and valid_indices is not None and target_index not in valid_indices:
        sample = sorted(valid_indices)[:15]
        raise OutputValidationError(
            f"target_index={target_index} is not in CurrentScreen elements {sample}."
        )
    if raw_act in {"TAP", "LONG_PRESS"} and target_index is None and tap_xy is None:
        raise OutputValidationError(
            f"{raw_act} requires a valid integer 'target_index' from CurrentScreen or 'tap_xy' [x, y]."
        )
    if raw_act == "TYPE_TEXT":
        if not (text and text.strip()):
            raise OutputValidationError("TYPE_TEXT requires non-empty string 'text'.")
        if target_index is None and tap_xy is None:
            raise OutputValidationError("TYPE_TEXT requires 'target_index' (or 'tap_xy') of the input field.")
    if raw_act == "OPEN_APP" and not allow_app_launch:
        raise OutputValidationError(
            "OPEN_APP is not allowed when allow_app_launch=False; choose an in-app UI action (TAP/TYPE_TEXT/SCROLL_DOWN/BACK/WAIT/DONE)."
        )
    if raw_act == "OPEN_APP" and not bundle_name:
        raise OutputValidationError("OPEN_APP requires non-empty 'bundle_name'.")

    raw_st = str(parsed.get("step_status") or "").strip().lower()
    if raw_act == "DONE" and plan_steps:
        remaining = [s for s in plan_steps if str(s.get("status") or "") in {"in_progress", "pending"}]
        cur_in_prog = next((s for s in remaining if str(s.get("status") or "") == "in_progress"), None)
        manager_confirmed_done = role == "manager" and raw_st == "done"
        if (
            not manager_confirmed_done
            and len(remaining) >= 2
            and cur_in_prog is not None
            and str(cur_in_prog.get("kind") or "") in {"launch", "input", "navigate"}
            and any(str(s.get("status") or "") == "pending" for s in remaining)
        ):
            raise OutputValidationError(
                f"Cannot emit DONE while PlanStep #{cur_in_prog.get('id')} ({cur_in_prog.get('kind')}) "
                f"is still in_progress with {len(remaining) - 1} pending step(s) left. "
                "Execute the next UI action (e.g. TYPE_TEXT/TAP) or set step_status='done' if all goal requirements are met."
            )
    if raw_act == "DONE" and (role == "manager" or has_plan):
        done_probe = f"{parsed.get('reasoning') or ''} {parsed.get('step_result') or ''}"
        unconf_m = _UNCONFIRMED_DONE_RE.search(done_probe)
        if unconf_m is not None:
            raise OutputValidationError(
                f"Cannot emit DONE while an unconfirmed/unselected page condition remains ({unconf_m.group(0)!r}). "
                "Complete the remaining selection/navigation action on screen first."
            )

    reasoning_limit = 400 if raw_act == "DONE" else 80
    reasoning = re.sub(r"\s+", " ", str(parsed.get("reasoning") or "").strip())[:reasoning_limit]
    mem_items = parse_memory_items(parsed.get("memory"), item_limit=80, max_count=4)

    allow_plan_fields = (role == "manager") or has_plan or (mode == "audit")
    raw_handoff = str(parsed.get("handoff") or "jev").strip().lower()
    handoff = "jev" if raw_act == "DONE" else ("llm" if raw_handoff == "llm" else "jev")
    subgoal = "" if raw_act == "DONE" else str(parsed.get("subgoal") or "").strip()[:60]
    done_when = "" if raw_act == "DONE" else str(parsed.get("done_when") or "").strip()[:60]
    executor_steps: int | None = None
    if allow_plan_fields and parsed.get("executor_steps") not in (None, ""):
        try:
            executor_steps = max(1, min(int(parsed["executor_steps"]), 6))
        except (TypeError, ValueError):
            executor_steps = None
    text_bindings = parse_text_bindings(parsed.get("text_bindings")) if allow_plan_fields else {}
    raw_st = str(parsed.get("step_status") or "").strip().lower() if allow_plan_fields else ""
    step_status = raw_st if raw_st in {"done", "in_progress"} else ""
    step_result = str(parsed.get("step_result") or "").strip()[:100] if allow_plan_fields else ""

    replan_list: list[dict[str, Any]] = []
    if role == "manager" and isinstance(parsed.get("replan"), list):
        for item in parsed["replan"][:8]:
            if isinstance(item, dict) and str(item.get("intent") or "").strip():
                r_intent = str(item.get("intent") or "").strip()
                r_kind = str(item.get("kind") or "navigate").strip().lower()
                r_inp = str(item["input_text"]).strip()[:60] if item.get("input_text") else None
                if r_kind == "input" and is_non_keyboard_selection_step(r_intent, r_inp):
                    norm_item = dict(item)
                    norm_item["kind"] = "navigate"
                    norm_item["input_text"] = None
                    replan_list.append(norm_item)
                else:
                    replan_list.append(item)

    findings = parse_audit_findings(mode, parsed.get("audit_findings"))
    return {
        "action": raw_act,
        "target_index": target_index,
        "tap_xy": tap_xy,
        "tap_xy_normalized": bool(normalized_tap_xy and tap_xy is not None),
        "text": text,
        "bundle_name": bundle_name,
        "submit": bool(parsed.get("submit", False)),
        "reasoning": reasoning,
        "memory": mem_items,
        "subgoal": subgoal,
        "done_when": done_when,
        "executor_steps": executor_steps,
        "text_bindings": text_bindings,
        "step_status": step_status,
        "step_result": step_result,
        "replan": replan_list,
        "handoff": handoff,
        "audit_findings": findings,
    }


__all__ = [
    "DECISION_ACTIONS",
    "PLAN_STEP_KINDS",
    "ROLE_OUTPUT_TOKEN_BUDGETS",
    "OutputValidationError",
    "build_manager_tool",
    "build_mobile_action_tool",
    "extract_valid_screen_indices",
    "resolve_output_token_budget",
    "to_anthropic_tool",
    "to_openai_tool",
    "validate_and_sanitize_decision",
    "validate_and_sanitize_manager_response",
]
