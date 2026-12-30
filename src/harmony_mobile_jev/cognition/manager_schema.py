"""Manager-protocol output schema, shared field parsers, and native tool adapters."""

from __future__ import annotations

import re
from typing import Any

from .planner import is_non_keyboard_selection_step

DECISION_ACTIONS: tuple[str, ...] = (
    "TAP",
    "LONG_PRESS",
    "TYPE_TEXT",
    "PRESS_ENTER",
    "OPEN_APP",
    "SCROLL_DOWN",
    "SCROLL_UP",
    "SWIPE_LEFT",
    "SWIPE_RIGHT",
    "BACK",
    "HOME",
    "WAIT",
    "DONE",
)

PLAN_STEP_KINDS: tuple[str, ...] = ("launch", "navigate", "input", "extract", "loop", "write")
CHECKLIST_STEP_KINDS: tuple[str, ...] = (
    "launch",
    "navigate",
    "input",
    "gesture",
    "wait",
    "extract",
)
CHECKLIST_EXECUTORS: tuple[str, ...] = ("auto", "jev", "llm")

ROLE_OUTPUT_TOKEN_BUDGETS: dict[str, int] = {
    "executor": 256,
    "manager": 400,
    "audit": 480,
    "planner": 512,
}

_INDEX_LINE_RE = re.compile(r"^\s*\[(\d+)\]", re.MULTILINE)


class OutputValidationError(ValueError):
    """Raised when an LLM decision violates schema or semantic constraints."""


def resolve_output_token_budget(
    *,
    mode: str,
    role: str = "manager",
    has_plan: bool = False,
) -> int:
    """Return a tight Mobilerun-aligned `max_tokens` ceiling per agent role."""
    if mode == "audit":
        return ROLE_OUTPUT_TOKEN_BUDGETS["audit"]
    if role == "executor" and not has_plan:
        return ROLE_OUTPUT_TOKEN_BUDGETS["executor"]
    if role == "manager" and not has_plan:
        return 8092
    return ROLE_OUTPUT_TOKEN_BUDGETS["manager"]


def extract_valid_screen_indices(screen_state: str) -> set[int]:
    """Extract all UI element `[idx]` integers present in the formatted CurrentScreen block."""
    if not screen_state:
        return set()
    return {int(m.group(1)) for m in _INDEX_LINE_RE.finditer(screen_state)}


def to_anthropic_tool(tool_spec: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Convert canonical tool spec to Anthropic Messages `tools` + forced `tool_choice`."""
    return [tool_spec], {"type": "tool", "name": tool_spec["name"]}


def to_openai_tool(tool_spec: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert canonical tool spec to OpenAI Chat Completions `tools` + forced `tool_choice`."""
    fn = {
        "type": "function",
        "function": {
            "name": tool_spec["name"],
            "description": tool_spec["description"],
            "parameters": tool_spec["input_schema"],
        },
    }
    choice = {"type": "function", "function": {"name": tool_spec["name"]}}
    return [fn], choice


def parse_int_or_none(val: Any) -> int | None:
    if val is None or isinstance(val, bool) or val == "" or val == []:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        raise OutputValidationError(f"Expected integer or null, got {val!r}.")


def parse_xy_or_none(val: Any) -> tuple[int, int] | None:
    if val is None or val == "" or val == [] or val == {}:
        return None
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise OutputValidationError(f"tap_xy must be a 2-element [x, y] list, got {val!r}.")
    try:
        return (int(val[0]), int(val[1]))
    except (TypeError, ValueError) as exc:
        raise OutputValidationError(f"tap_xy coordinates must be integers, got {val!r}.") from exc


def parse_positive_int_id(raw_id: Any) -> int | None:
    if isinstance(raw_id, int) and not isinstance(raw_id, bool) and raw_id > 0:
        return raw_id
    if isinstance(raw_id, str) and raw_id.strip().isdigit() and int(raw_id.strip()) > 0:
        return int(raw_id.strip())
    return None


def parse_memory_items(raw_mem: Any, *, extra_item: str = "", item_limit: int = 80, max_count: int = 4) -> list[str]:
    if isinstance(raw_mem, str):
        candidates = [raw_mem]
    elif isinstance(raw_mem, list):
        candidates = [str(m) for m in raw_mem]
    else:
        candidates = []
    if extra_item:
        candidates.insert(0, extra_item)
    memory: list[str] = []
    for item in candidates:
        clean = item.strip()[:item_limit]
        if clean and clean not in memory:
            memory.append(clean)
        if len(memory) >= max_count:
            break
    return memory


def parse_text_bindings(raw_bindings: Any) -> dict[str, str]:
    bindings: dict[str, str] = {}
    if isinstance(raw_bindings, dict):
        iterable = [{"slot": k, "value": v} for k, v in raw_bindings.items()]
    elif isinstance(raw_bindings, list):
        iterable = raw_bindings
    else:
        iterable = []
    for item in iterable[:4]:
        if not isinstance(item, dict):
            continue
        sk = str(item.get("slot") or item.get("key") or "").strip()[:28]
        sv = str(item.get("value") or item.get("text") or "").strip()[:120]
        if sk and sv:
            bindings[sk] = sv
    return bindings


def parse_audit_findings(mode: str, raw_findings: Any) -> list[dict[str, Any]]:
    if mode != "audit" or not isinstance(raw_findings, list):
        return []
    findings: list[dict[str, Any]] = []
    for f in raw_findings[:6]:
        if isinstance(f, dict) and f.get("category"):
            findings.append({
                "category": str(f.get("category"))[:60],
                "severity": str(f.get("severity") or "MEDIUM").upper()[:12],
                "evidence": str(f.get("evidence") or "")[:120],
                "rule_ref": str(f.get("rule_ref") or "")[:60],
            })
    return findings


def build_manager_tool(
    checklist_mode: bool = False,
    *,
    allow_tap_xy: bool = True,
) -> dict[str, Any]:
    """Build native tool schema for the Mobilerun-aligned Manager protocol."""
    props: dict[str, Any] = {
        "reasoning": {"type": "string", "description": "One short thought for this turn."},
        "plan": {
            "type": "string",
            "description": (
                "Rolling ordered plan lines. Line 1 is the next atomic single-action subgoal "
                "locatable on the current screen (literal/spatial cues)."
            ),
        },
        "current_subgoal": {"type": "string", "description": "Optional override of plan line 1."},
        "action": {"type": "string", "enum": list(DECISION_ACTIONS)},
        "target_index": {"type": ["integer", "null"]},
        "text": {"type": ["string", "null"]},
        "submit": {"type": "boolean"},
        "bundle_name": {"type": ["string", "null"]},
        "input_text": {"type": ["string", "null"], "description": "Literal text to type for the current subgoal."},
        "memory": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
        "add_memory": {"type": "string"},
        "progress_summary": {"type": "string"},
        "text_bindings": {
            "type": "array",
            "maxItems": 4,
            "items": {
                "type": "object",
                "properties": {"slot": {"type": "string"}, "value": {"type": "string"}},
                "required": ["slot", "value"],
            },
        },
        "request_accomplished": {"type": "boolean"},
        "answer": {"type": "string"},
    }
    if allow_tap_xy:
        props["tap_xy"] = {
            "type": ["array", "null"],
            "items": {"type": "integer"},
            "minItems": 2,
            "maxItems": 2,
            "description": "Normalized [x, y] in 0..1000 (top-left [0,0], bottom-right [1000,1000]) when screenshot is attached.",
        }
    if checklist_mode:
        props["checklist"] = {
            "type": "array",
            "maxItems": 8,
            "description": (
                "Full remaining checklist entries (keep id + structured fields of retained entries; "
                "omit completed entries). Omit field to leave the checklist unchanged."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": ["integer", "null"]},
                    "intent": {"type": "string"},
                    "kind": {
                        "type": "string",
                        "enum": list(CHECKLIST_STEP_KINDS),
                        "description": (
                            "Step kind: launch (open target_app via driver), navigate (Jev UI tap/scroll/back), "
                            "input (type input_text), gesture (long_press/select_all/copy/clipboard/drag -> LLM), "
                            "wait (passive stay/observe -> WAIT), extract (read/verify -> LLM)."
                        ),
                    },
                    "executor": {
                        "type": "string",
                        "enum": list(CHECKLIST_EXECUTORS),
                        "description": "Explicit routing override: llm (complex/gesture/verify), jev (tap/scroll/type), or auto.",
                    },
                    "target_app": {
                        "type": ["string", "null"],
                        "description": "App display name or bundle when kind=launch (e.g. '淘宝' or 'com.taobao.taobao4hmos').",
                    },
                    "input_text": {
                        "type": ["string", "null"],
                        "description": "Exact text to type when kind=input.",
                    },
                    "tick_rule": {
                        "type": ["object", "null"],
                        "properties": {
                            "type": {
                                "type": "string",
                                "enum": [
                                    "text_visible",
                                    "state_flag",
                                    "input_filled",
                                    "app_visited",
                                    "left_screen",
                                ],
                            },
                            "text": {"type": ["string", "null"]},
                            "flag": {"type": ["string", "null"]},
                            "bundle": {"type": ["string", "null"]},
                        },
                        "required": ["type"],
                        "additionalProperties": False,
                    },
                },
                "required": ["intent"],
                "additionalProperties": False,
            },
        }
        props["reopen_ids"] = {
            "type": "array",
            "maxItems": 8,
            "items": {"type": "integer"},
            "description": "IDs of done entries whose tick rule was wrong; they are reopened for review.",
        }
    return {
        "name": "emit_manager_decision",
        "description": (
            "Emit the Manager decision: rolling plan with an atomic subgoal for the executor, "
            "a direct action, or final task completion with evidence."
        ),
        "input_schema": {
            "type": "object",
            "properties": props,
            "required": ["reasoning"],
            "additionalProperties": False,
        },
    }


def build_final_review_tool(*, allow_tap_xy: bool = False) -> dict[str, Any]:
    """Build compact native tool schema for final_review verification only."""
    props: dict[str, Any] = {
        "reasoning": {"type": "string", "description": "Short verdict (<=30 chars)."},
        "request_accomplished": {"type": "boolean"},
        "answer": {"type": "string"},
        "action": {"type": "string", "enum": list(DECISION_ACTIONS)},
        "target_index": {"type": ["integer", "null"]},
        "text": {"type": ["string", "null"]},
        "submit": {"type": "boolean"},
        "bundle_name": {"type": ["string", "null"]},
        "reopen_ids": {
            "type": "array",
            "maxItems": 8,
            "items": {"type": "integer"},
        },
    }
    if allow_tap_xy:
        props["tap_xy"] = {
            "type": ["array", "null"],
            "items": {"type": "integer"},
            "minItems": 2,
            "maxItems": 2,
            "description": "Normalized [x, y] in 0..1000 (top-left [0,0], bottom-right [1000,1000]) when screenshot is attached.",
        }
    return {
        "name": "emit_final_review",
        "description": (
            "Verify goal completion against Checklist and CurrentScreen; return "
            "request_accomplished=true with answer, or a corrective action / reopen_ids."
        ),
        "input_schema": {
            "type": "object",
            "properties": props,
            "required": ["reasoning"],
            "additionalProperties": False,
        },
    }


def validate_and_sanitize_manager_response(
    parsed: dict[str, Any],
    *,
    valid_indices: set[int] | None = None,
    allow_tap_xy: bool = True,
    mode: str = "goal",
    checklist_mode: bool = False,
    normalized_tap_xy: bool = False,
) -> dict[str, Any]:
    """Validate the Manager protocol response; returns a normalized dict."""
    if not isinstance(parsed, dict):
        raise OutputValidationError("Response must be a JSON object.")

    reasoning = re.sub(r"\s+", " ", str(parsed.get("reasoning") or parsed.get("thought") or "").strip())
    plan = str(parsed.get("plan") or "").strip()[:1600]
    subgoal = re.sub(r"\s+", " ", str(parsed.get("current_subgoal") or "").strip())[:160]
    if not subgoal and plan:
        first_line = next((ln.strip() for ln in plan.splitlines() if ln.strip()), "")
        if first_line.lower().startswith("<script>"):
            first_line = first_line[len("<script>"):].split("</script>")[0].strip()
        subgoal = first_line[:160]
    raw_inp = parsed.get("input_text")
    input_text = str(raw_inp).strip()[:300] if raw_inp not in (None, "") else None

    checklist: list[dict[str, Any]] | None = None
    reopen_ids: list[int] = []
    if checklist_mode:
        raw_checklist = parsed.get("checklist")
        if isinstance(raw_checklist, list):
            checklist = []
            for entry in raw_checklist[:8]:
                if not isinstance(entry, dict):
                    continue
                raw_rule = entry.get("tick_rule")
                raw_kind = str(entry.get("kind") or "").strip().lower()
                kind = raw_kind if raw_kind in CHECKLIST_STEP_KINDS else None
                raw_exec = str(entry.get("executor") or "").strip().lower()
                executor = raw_exec if raw_exec in CHECKLIST_EXECUTORS else None
                item_intent = re.sub(r"\s+", " ", str(entry.get("intent") or "").strip())[:140]
                raw_tapp = entry.get("target_app")
                target_app = str(raw_tapp).strip()[:80] if raw_tapp not in (None, "") else None
                raw_itext = entry.get("input_text")
                item_input_text = str(raw_itext).strip()[:160] if raw_itext not in (None, "") else None
                if kind == "input" and is_non_keyboard_selection_step(item_intent, item_input_text):
                    kind = "navigate"
                    item_input_text = None
                normalized_entry: dict[str, Any] = {
                    "id": parse_positive_int_id(entry.get("id")),
                    "intent": item_intent,
                    "tick_rule": dict(raw_rule) if isinstance(raw_rule, dict) else None,
                }
                if kind is not None:
                    normalized_entry["kind"] = kind
                if executor is not None:
                    normalized_entry["executor"] = executor
                if target_app is not None:
                    normalized_entry["target_app"] = target_app
                if item_input_text is not None:
                    normalized_entry["input_text"] = item_input_text
                checklist.append(normalized_entry)
        raw_reopen = parsed.get("reopen_ids")
        if isinstance(raw_reopen, list):
            for v in raw_reopen[:8]:
                rid = parse_positive_int_id(v)
                if rid is not None and rid not in reopen_ids:
                    reopen_ids.append(rid)

    raw_act = str(parsed.get("action") or "").strip().upper()
    action: str | None = None
    target_index: int | None = None
    tap_xy: tuple[int, int] | None = None
    text = str(parsed.get("text")) if parsed.get("text") is not None else None
    submit = bool(parsed.get("submit", False))
    bundle_name = str(parsed.get("bundle_name")).strip() if parsed.get("bundle_name") else None
    if raw_act:
        if raw_act not in DECISION_ACTIONS:
            raise OutputValidationError(
                f"Unsupported action {raw_act!r}. Must be one of {', '.join(DECISION_ACTIONS)}."
            )
        action = raw_act
        if raw_act != "DONE":
            target_index = parse_int_or_none(parsed.get("target_index"))
            tap_xy = parse_xy_or_none(parsed.get("tap_xy"))
            if not allow_tap_xy:
                tap_xy = None
            if tap_xy is not None and normalized_tap_xy and not (
                0 <= tap_xy[0] <= 1000 and 0 <= tap_xy[1] <= 1000
            ):
                raise OutputValidationError(
                    f"tap_xy={list(tap_xy)} must be within normalized 0..1000 range."
                )
            if target_index is not None and valid_indices is not None and target_index not in valid_indices:
                raise OutputValidationError(
                    f"target_index={target_index} is not in CurrentScreen elements {sorted(valid_indices)[:15]}."
                )
            if raw_act in {"TAP", "LONG_PRESS"} and target_index is None and tap_xy is None:
                raise OutputValidationError(f"{raw_act} requires target_index or tap_xy.")
            if raw_act == "TYPE_TEXT":
                if not (text and text.strip()):
                    raise OutputValidationError("TYPE_TEXT requires non-empty text.")
                if target_index is None and tap_xy is None:
                    raise OutputValidationError("TYPE_TEXT requires target_index or tap_xy.")
            if raw_act == "OPEN_APP" and not bundle_name:
                raise OutputValidationError("OPEN_APP requires non-empty bundle_name.")

    accomplished = bool(parsed.get("request_accomplished", False)) or raw_act == "DONE"
    answer = str(parsed.get("answer") or (reasoning if accomplished else "")).strip()[:800]
    has_checklist_update = bool(checklist) or bool(reopen_ids)
    if not accomplished and action is None and not subgoal and not (checklist_mode and has_checklist_update):
        raise OutputValidationError(
            "Manager must provide either a plan/current_subgoal for the executor, "
            "a direct action, or request_accomplished=true."
        )

    add_mem = str(parsed.get("add_memory") or "").strip()
    memory = parse_memory_items(parsed.get("memory"), extra_item=add_mem, item_limit=120, max_count=4)
    bindings = parse_text_bindings(parsed.get("text_bindings"))
    progress = str(parsed.get("progress_summary") or "").strip()[:300]
    findings = parse_audit_findings(mode, parsed.get("audit_findings"))

    return {
        "action": action,
        "target_index": target_index,
        "tap_xy": tap_xy,
        "tap_xy_normalized": bool(normalized_tap_xy and tap_xy is not None),
        "text": text,
        "bundle_name": bundle_name,
        "submit": submit,
        "reasoning": reasoning[:400],
        "plan": plan,
        "subgoal": subgoal,
        "input_text": input_text,
        "memory": memory,
        "progress_summary": progress,
        "text_bindings": bindings,
        "request_accomplished": accomplished,
        "answer": answer,
        "audit_findings": findings,
        "checklist": checklist if checklist_mode else None,
        "reopen_ids": reopen_ids if checklist_mode else [],
    }
