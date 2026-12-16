"""Mobilerun-aligned LLM output constraints: typed tool schemas, validation, and error-repair rules.

Enforces protocol-level structured outputs (`tools` + `tool_choice` with automatic fallback),
role-scoped output token budgets (`executor` vs `manager` vs `planner`), field whitelisting
and length clamping, and actionable targeted repair hints on malformed/invalid outputs.
"""

from __future__ import annotations

import re
from typing import Any

from .planner import is_non_keyboard_selection_step

_UNCONFIRMED_DONE_RE = re.compile(
    r"(?:"
    r"(?:尚未|还未|仍未|未(?:能)?)(?:确认|选择|选中|勾选|设置|修改|切换|完成|满足)"
    r"|需(?:先|要)?(?:在|点|去)[^\n。；;]{1,24}(?:选|改|设|点|切)"
    r"|(?:not\s+yet\s+(?:selected|set|confirmed|filtered)|unconfirmed|remaining\s+condition)"
    r")",
    re.IGNORECASE,
)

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

GRID_ACTIONS: tuple[str, ...] = (
    "TAP",
    "TYPE_TEXT",
    "SCROLL_DOWN",
    "SCROLL_UP",
    "BACK",
    "HOME",
    "WAIT",
    "DONE",
)

PLAN_STEP_KINDS: tuple[str, ...] = ("launch", "navigate", "input", "extract", "loop", "write")

ROLE_OUTPUT_TOKEN_BUDGETS: dict[str, int] = {
    "executor": 256,
    "manager": 400,
    "audit": 480,
    "grid": 240,
    "planner": 512,
}

_GRID_CELL_RE = re.compile(r"^[A-F](?:[1-9]|1[0-2])(?:\.(?:T|B|L|R|TL|TR|BL|BR))?$", re.IGNORECASE)
_INDEX_LINE_RE = re.compile(r"^\s*\[(\d+)\]", re.MULTILINE)


class OutputValidationError(ValueError):
    """Raised when an LLM decision or plan violates Mobilerun schema/semantic constraints."""


def resolve_output_token_budget(
    *,
    mode: str,
    role: str = "manager",
    has_plan: bool = False,
    grid_mode: bool = False,
) -> int:
    """Return a tight Mobilerun-aligned `max_tokens` ceiling per agent role."""
    if grid_mode:
        return ROLE_OUTPUT_TOKEN_BUDGETS["grid"]
    if mode == "audit":
        return ROLE_OUTPUT_TOKEN_BUDGETS["audit"]
    if role == "executor" and not has_plan:
        return ROLE_OUTPUT_TOKEN_BUDGETS["executor"]
    if role == "manager" and not has_plan:
        return 900
    return ROLE_OUTPUT_TOKEN_BUDGETS["manager"]


def extract_valid_screen_indices(screen_state: str) -> set[int]:
    """Extract all UI element `[idx]` integers present in the formatted CurrentScreen block."""
    if not screen_state:
        return set()
    return {int(m.group(1)) for m in _INDEX_LINE_RE.finditer(screen_state)}


def build_manager_tool(checklist_mode: bool = False) -> dict[str, Any]:
    """Build native tool schema for the Mobilerun-aligned Manager protocol.

    Manager owns the rolling plan + finish decision and optionally emits a direct action.
    Jev (Executor) never receives this tool; only Manager can finish the run.
    """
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
        "tap_xy": {
            "type": ["array", "null"],
            "items": {"type": "integer"},
            "minItems": 2,
            "maxItems": 2,
        },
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
    if checklist_mode:
        props["checklist"] = {
            "type": "array",
            "maxItems": 8,
            "description": (
                "Full remaining checklist entries (keep id + tick_rule of retained entries; "
                "omit completed entries). Omit field to leave the checklist unchanged."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": ["integer", "null"]},
                    "intent": {"type": "string"},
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


def validate_and_sanitize_manager_response(
    parsed: dict[str, Any],
    *,
    valid_indices: set[int] | None = None,
    allow_tap_xy: bool = True,
    mode: str = "goal",
    checklist_mode: bool = False,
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
    input_text = parsed.get("input_text")
    input_text = str(input_text).strip()[:300] if input_text not in (None, "") else None

    checklist: list[dict[str, Any]] | None = None
    reopen_ids: list[int] = []
    if checklist_mode:
        raw_checklist = parsed.get("checklist")
        if isinstance(raw_checklist, list):
            checklist = []
            for entry in raw_checklist[:8]:
                if not isinstance(entry, dict):
                    continue
                cleaned_entry: dict[str, Any] = {}
                raw_id = entry.get("id")
                eid: int | None = None
                if isinstance(raw_id, int) and not isinstance(raw_id, bool) and raw_id > 0:
                    eid = raw_id
                elif isinstance(raw_id, str) and raw_id.strip().isdigit() and int(raw_id.strip()) > 0:
                    eid = int(raw_id.strip())
                cleaned_entry["id"] = eid
                cleaned_entry["intent"] = re.sub(r"\s+", " ", str(entry.get("intent") or "").strip())[:140]
                raw_rule = entry.get("tick_rule")
                cleaned_entry["tick_rule"] = dict(raw_rule) if isinstance(raw_rule, dict) else None
                checklist.append(cleaned_entry)
        raw_reopen = parsed.get("reopen_ids")
        if isinstance(raw_reopen, list):
            for v in raw_reopen[:8]:
                rid: int | None = None
                if isinstance(v, int) and not isinstance(v, bool) and v > 0:
                    rid = v
                elif isinstance(v, str) and v.strip().isdigit() and int(v.strip()) > 0:
                    rid = int(v.strip())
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
            target_index = _parse_int_or_none(parsed.get("target_index"))
            tap_xy = _parse_xy_or_none(parsed.get("tap_xy"))
            if not allow_tap_xy:
                tap_xy = None
            if target_index is not None and valid_indices and target_index not in valid_indices:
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

    memory: list[str] = []
    raw_mem = parsed.get("memory")
    if isinstance(raw_mem, str):
        mem_candidates = [raw_mem]
    elif isinstance(raw_mem, list):
        mem_candidates = [str(m) for m in raw_mem]
    else:
        mem_candidates = []
    add_mem = str(parsed.get("add_memory") or "").strip()
    if add_mem:
        mem_candidates.insert(0, add_mem)
    for item in mem_candidates:
        clean = item.strip()[:120]
        if clean and clean not in memory:
            memory.append(clean)
        if len(memory) >= 4:
            break

    bindings: dict[str, str] = {}
    raw_bindings = parsed.get("text_bindings")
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

    progress = str(parsed.get("progress_summary") or "").strip()[:300]
    findings: list[dict[str, Any]] = []
    if mode == "audit" and isinstance(parsed.get("audit_findings"), list):
        for f in parsed["audit_findings"][:6]:
            if isinstance(f, dict) and f.get("category"):
                findings.append({
                    "category": str(f.get("category"))[:60],
                    "severity": str(f.get("severity") or "MEDIUM").upper()[:12],
                    "evidence": str(f.get("evidence") or "")[:120],
                    "rule_ref": str(f.get("rule_ref") or "")[:60],
                })

    return {
        "action": action,
        "target_index": target_index,
        "tap_xy": tap_xy,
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


def build_mobile_action_tool(
    *,
    mode: str,
    role: str = "manager",
    has_plan: bool = True,
    grid_mode: bool = False,
    allow_tap_xy: bool = True,
    allow_app_launch: bool = True,
) -> dict[str, Any]:
    """Build a compact role-scoped JSON Schema tool definition for native tool-calling."""
    actions = list(GRID_ACTIONS if grid_mode else DECISION_ACTIONS)
    props: dict[str, Any] = {
        "action": {"type": "string", "enum": actions},
        "reasoning": {"type": "string", "description": "Concise 1-sentence reason (or full answer if DONE)."},
    }
    required = ["action", "reasoning"]

    if grid_mode:
        props["grid_cell"] = {"type": ["string", "null"], "description": "Grid badge e.g. C4 or C1.B."}
        props["text"] = {"type": ["string", "null"]}
    else:
        props["target_index"] = {"type": ["integer", "null"]}
        if allow_tap_xy:
            props["tap_xy"] = {
                "type": ["array", "null"],
                "items": {"type": "integer"},
                "minItems": 2,
                "maxItems": 2,
            }
        props["text"] = {"type": ["string", "null"]}
        props["submit"] = {"type": "boolean"}
        if allow_app_launch or role == "manager":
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
                    "properties": {
                        "slot": {"type": "string"},
                        "value": {"type": "string"},
                    },
                    "required": ["slot", "value"],
                },
            }
            props["step_status"] = {"type": "string", "enum": ["in_progress", "done"]}
            props["step_result"] = {"type": "string"}
        else:
            # Executor scope omits step_status/step_result/replan to shrink output budget.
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


def build_planner_tool() -> dict[str, Any]:
    """Build native tool schema for upfront Stage 0 Plan-and-Execute decomposition."""
    return {
        "name": "submit_task_plan",
        "description": "Decompose the user goal into 2..8 minimal atomic PlanSteps.",
        "input_schema": {
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "minItems": 1,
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
            },
            "required": ["steps"],
            "additionalProperties": False,
        },
    }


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


def _parse_int_or_none(val: Any) -> int | None:
    if val is None or isinstance(val, bool) or val == "" or val == []:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        raise OutputValidationError(f"Expected integer or null, got {val!r}.")


def _parse_xy_or_none(val: Any) -> tuple[int, int] | None:
    # Coerce empty semantic containers (`[]`, `""`, `{}`) emitted by tool-calling LLMs to None.
    if val is None or val == "" or val == [] or val == {}:
        return None
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise OutputValidationError(f"tap_xy must be a 2-element [x, y] list, got {val!r}.")
    try:
        return (int(val[0]), int(val[1]))
    except (TypeError, ValueError) as exc:
        raise OutputValidationError(f"tap_xy coordinates must be integers, got {val!r}.") from exc


def validate_and_sanitize_decision(
    parsed: dict[str, Any],
    *,
    mode: str,
    role: str = "manager",
    has_plan: bool = True,
    grid_mode: bool = False,
    valid_indices: set[int] | None = None,
    plan_steps: list[dict[str, Any]] | None = None,
    allow_tap_xy: bool = True,
) -> dict[str, Any]:
    """Validate required fields, indices, and terminal gates; clamp all string/list lengths."""
    if not isinstance(parsed, dict):
        raise OutputValidationError("Response must be a JSON object.")

    allowed_actions = GRID_ACTIONS if grid_mode else DECISION_ACTIONS
    raw_act = str(parsed.get("action") or "").strip().upper()
    if raw_act not in allowed_actions:
        raise OutputValidationError(
            f"Unsupported action {raw_act!r}. Must be one of {', '.join(allowed_actions)}."
        )

    target_index = _parse_int_or_none(parsed.get("target_index"))
    tap_xy = _parse_xy_or_none(parsed.get("tap_xy"))
    raw_grid = parsed.get("grid_cell")
    grid_cell = str(raw_grid).strip().upper() if raw_grid is not None and str(raw_grid).strip() else None
    raw_text = parsed.get("text")
    text = str(raw_text) if raw_text is not None else None
    raw_bundle = parsed.get("bundle_name")
    bundle_name = str(raw_bundle).strip() if raw_bundle is not None and str(raw_bundle).strip() else None

    if grid_mode:
        if grid_cell is not None and not _GRID_CELL_RE.match(grid_cell):
            raise OutputValidationError(
                f"Invalid grid_cell {grid_cell!r}. Expected column A..F + row 1..12 (e.g. 'C4' or 'C1.B')."
            )
        if raw_act in {"TAP", "TYPE_TEXT"} and not grid_cell:
            raise OutputValidationError(f"{raw_act} in grid mode requires 'grid_cell' (e.g. 'C4').")
        if raw_act == "TYPE_TEXT" and not (text and text.strip()):
            raise OutputValidationError("TYPE_TEXT requires non-empty string 'text'.")
    else:
        if not allow_tap_xy and tap_xy is not None:
            if target_index is None and raw_act in {"TAP", "LONG_PRESS", "TYPE_TEXT"}:
                raise OutputValidationError(
                    "tap_xy is disabled without a screenshot; use a visible 'target_index' or BACK/HOME/OPEN_APP/SCROLL/WAIT."
                )
            tap_xy = None
        if target_index is not None and valid_indices and target_index not in valid_indices:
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
                raise OutputValidationError(
                    "TYPE_TEXT requires 'target_index' (or 'tap_xy') of the input field."
                )
        if raw_act == "OPEN_APP" and not bundle_name:
            raise OutputValidationError("OPEN_APP requires non-empty 'bundle_name'.")

    raw_st = str(parsed.get("step_status") or "").strip().lower()
    if raw_act == "DONE" and plan_steps:
        remaining = [
            s for s in plan_steps
            if str(s.get("status") or "") in {"in_progress", "pending"}
        ]
        cur_in_prog = next(
            (s for s in remaining if str(s.get("status") or "") == "in_progress"),
            None,
        )
        manager_confirmed_done = (role == "manager" and raw_st == "done")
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

    # Field scoping & hard length clamping
    reasoning_limit = 400 if raw_act == "DONE" else 80
    reasoning = re.sub(r"\s+", " ", str(parsed.get("reasoning") or "").strip())[:reasoning_limit]

    raw_mem = parsed.get("memory")
    mem_items: list[str] = []
    if isinstance(raw_mem, str):
        candidates = [raw_mem]
    elif isinstance(raw_mem, list):
        candidates = [str(m) for m in raw_mem]
    else:
        candidates = []
    for item in candidates:
        clean = item.strip()
        if clean and clean not in mem_items:
            mem_items.append(clean[:80])
        if len(mem_items) >= 4:
            break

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
    text_bindings: dict[str, str] = {}
    raw_bindings = parsed.get("text_bindings")
    if allow_plan_fields:
        if isinstance(raw_bindings, dict):
            for k, v in raw_bindings.items():
                sk = str(k or "").strip()[:28]
                sv = str(v or "").strip()[:120]
                if sk and sv:
                    text_bindings[sk] = sv
                if len(text_bindings) >= 4:
                    break
        elif isinstance(raw_bindings, list):
            for item in raw_bindings[:4]:
                if not isinstance(item, dict):
                    continue
                sk = str(item.get("slot") or item.get("key") or "").strip()[:28]
                sv = str(item.get("value") or item.get("text") or "").strip()[:120]
                if sk and sv:
                    text_bindings[sk] = sv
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

    findings: list[dict[str, Any]] = []
    if mode == "audit" and isinstance(parsed.get("audit_findings"), list):
        for f in parsed["audit_findings"][:6]:
            if isinstance(f, dict) and f.get("category"):
                findings.append({
                    "category": str(f.get("category"))[:60],
                    "severity": str(f.get("severity") or "MEDIUM").upper()[:12],
                    "evidence": str(f.get("evidence") or "")[:120],
                    "rule_ref": str(f.get("rule_ref") or "")[:60],
                })

    return {
        "action": raw_act,
        "target_index": target_index,
        "tap_xy": tap_xy,
        "grid_cell": grid_cell,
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


def validate_and_sanitize_plan(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate and cap upfront Stage 0 PlanSteps returned by Planner."""
    if not isinstance(parsed, dict) or not isinstance(parsed.get("steps"), list):
        raise OutputValidationError("Planner response must contain a non-empty 'steps' list.")
    clean_steps: list[dict[str, Any]] = []
    for item in parsed["steps"][:8]:
        if not isinstance(item, dict):
            continue
        intent = str(item.get("intent") or "").strip()
        if not intent:
            continue
        kind = str(item.get("kind") or "navigate").strip().lower()
        if kind not in PLAN_STEP_KINDS:
            kind = "navigate"
        raw_input_text = str(item["input_text"]).strip()[:60] if item.get("input_text") else None
        if kind == "input" and is_non_keyboard_selection_step(intent, raw_input_text):
            kind = "navigate"
            raw_input_text = None
        step: dict[str, Any] = {
            "kind": kind,
            "intent": intent[:80],
            "target_app": str(item["target_app"]).strip() if item.get("target_app") else None,
            "input_text": raw_input_text,
        }
        if item.get("target_count") is not None:
            try:
                step["target_count"] = max(1, min(int(item["target_count"]), 20))
            except (TypeError, ValueError):
                pass
        if item.get("wait_sec") is not None:
            try:
                step["wait_sec"] = max(0.2, min(float(item["wait_sec"]), 30.0))
            except (TypeError, ValueError):
                pass
        if item.get("done_when"):
            dw = str(item["done_when"]).strip()[:60]
            if dw:
                step["done_when"] = dw
        clean_steps.append(step)
    if not clean_steps:
        raise OutputValidationError("Planner returned 0 valid steps.")
    return clean_steps
