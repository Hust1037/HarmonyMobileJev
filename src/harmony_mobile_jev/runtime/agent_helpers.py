"""Stateless cognitive-invocation, step-recording, and Jev history formatting helpers."""

from __future__ import annotations

import base64
import io
import json
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..cognition.context_manager import format_action_history_for_llm
from ..cognition.criteria import rank_installed_apps_for_llm, shrink_for_token_budget
from ..cognition.jev_client import JevClientError
from ..cognition.llm_client import LLMDecision
from ..cognition.output_schema import extract_valid_screen_indices
from ..cognition.router import WorkingMemory
from ..core.models import (
    ActionType,
    AgentAction,
    NormalizedScreen,
    StepTrace,
    format_screen_dump_lines,
)
from ..perception.som_overlay import render_som_screenshot, som_enabled
from ..reporting.console import format_tool_output

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent


def env_flag(name: str) -> bool:
    return (os.getenv(name, "") or "").strip().lower() in {"1", "true", "yes", "on"}


def env_int(name: str, default: int, *, lo: int, hi: int) -> int:
    raw = (os.getenv(name, "") or "").strip()
    if not raw:
        return default
    try:
        return max(lo, min(int(raw), hi))
    except ValueError:
        return default


def env_float(name: str, default: float, *, lo: float, hi: float) -> float:
    raw = (os.getenv(name, "") or "").strip()
    if not raw:
        return default
    try:
        return max(lo, min(float(raw), hi))
    except ValueError:
        return default


def encode_shot_for_jev(enabled: bool, shot_path: str | None) -> list[str] | None:
    """Encode screenshot as compact base64 JPEG data URL when Jev vision is enabled."""
    if not enabled or not shot_path:
        return None
    p = Path(shot_path)
    if not p.is_file():
        return None
    try:
        from PIL import Image

        with Image.open(p) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((768, 768))
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=80)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return [f"data:image/jpeg;base64,{b64}"]
    except Exception as exc:
        warnings.warn(
            f"Failed to encode screenshot {shot_path} for Jev: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


def _build_jev_debug_payload(
    resp: Any, state_payload: str | dict[str, Any], questions: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    choices_out: dict[str, Any] = {}
    for k, v in (getattr(resp, "choices", None) or {}).items():
        probs = sorted((getattr(v, "probabilities", None) or {}).items(), key=lambda kv: -float(kv[1]))[:12]
        choices_out[str(k)] = {
            "choice": str(getattr(v, "choice", "")),
            "confidence": round(float(getattr(v, "confidence", 0.0) or 0.0), 4),
            "probabilities": {str(ck): round(float(cv), 4) for ck, cv in probs},
        }
    return {
        "model": str(getattr(resp, "model", "")),
        "input_tokens": int(getattr(resp, "input_tokens", 0) or 0),
        "latency_ms": round(float(getattr(resp, "latency_ms", 0.0) or 0.0), 1),
        "state": state_payload,
        "questions": questions,
        "choices": choices_out,
    }


def call_jev_with_retry(
    agent: HarmonyMobileJevAgent,
    state_payload: str | dict[str, Any],
    questions: dict[str, dict[str, Any]],
    shot_path: str | None,
) -> Any:
    """Call System One Jev client with automatic 32k token-budget shrink fallback."""
    assert agent.jev is not None
    shot_imgs = encode_shot_for_jev(agent.jev_images, shot_path)
    kwargs: dict[str, Any] = {"images": shot_imgs, "enable_images": True} if shot_imgs else {}
    used_state, used_qs = state_payload, questions
    try:
        resp = agent.jev.system_one(used_state, used_qs, **kwargs)
    except JevClientError as exc:
        msg = str(exc)
        if "token_budget_exceeded" not in msg and "32768" not in msg:
            raise
        used_state, used_qs = shrink_for_token_budget(state_payload, questions)
        resp = agent.jev.system_one(used_state, used_qs, **kwargs)
    if getattr(agent, "capture_inspector", False):
        jev_debug = _build_jev_debug_payload(resp, used_state, used_qs)
        buf = getattr(agent, "_step_inspector_buf", None)
        if isinstance(buf, dict):
            buf["jev"] = jev_debug
        agent._emit("jev_prompt_debug", **jev_debug)
    return resp


def execute_and_record_step(
    agent: HarmonyMobileJevAgent,
    *,
    steps: list[StepTrace],
    step_num: int,
    screen: NormalizedScreen,
    action: AgentAction,
    obs_ms: float,
    decide_ms: float = 0.0,
    server_decide_ms: float | None = None,
    jev_in_tok: int = 0,
    llm_in_tok: int = 0,
    llm_out_tok: int = 0,
    jev_nouls: dict[str, float] | None = None,
    shot_path: str | None = None,
    owner: str = "",
) -> StepTrace:
    """Execute `action`, emit decision/tool events, append `StepTrace` & write trace.jsonl."""
    target_el = (
        screen.find_by_index(action.target_index) if action.target_index is not None else None
    )
    agent._emit(
        "decision",
        step=step_num,
        action=action,
        target_element=target_el,
        decide_ms=decide_ms,
        server_decide_ms=server_decide_ms,
        jev_tokens=jev_in_tok,
        llm_tokens=llm_in_tok + llm_out_tok,
    )
    executed, exec_ms, err = agent._execute_action(action, screen, decide_ms=decide_ms)
    target_label = target_el.to_jev_label(max_text_len=24) if target_el is not None else ""
    inspector_snap: dict[str, Any] = {}
    if getattr(agent, "capture_inspector", False):
        raw_buf = getattr(agent, "_step_inspector_buf", None)
        inspector_snap = dict(raw_buf) if isinstance(raw_buf, dict) else {}
        if "som_boxes" not in inspector_snap or "screen_size" not in inspector_snap:
            from ..web.som_data import build_step_inspector_base

            base = build_step_inspector_base(screen)
            inspector_snap.setdefault("screen_size", base["screen_size"])
            inspector_snap.setdefault("som_boxes", base["som_boxes"])
        if target_el is not None:
            inspector_snap["tap_pixel"] = list(target_el.bounds.center)
        elif action.tap_xy is not None:
            inspector_snap["tap_pixel"] = list(action.tap_xy)
        agent._step_inspector_buf = {}
    trace = StepTrace(
        step=step_num,
        timestamp=datetime.now(timezone.utc).isoformat(),
        screen_fingerprint=screen.fingerprint,
        foreground_bundle=screen.foreground_bundle,
        element_count=len(screen.elements),
        action=action,
        executed=executed,
        observe_ms=obs_ms,
        decide_ms=decide_ms,
        server_decide_ms=server_decide_ms,
        execute_ms=exec_ms,
        jev_input_tokens=jev_in_tok,
        llm_input_tokens=llm_in_tok,
        llm_output_tokens=llm_out_tok,
        jev_nouls=jev_nouls or {},
        sanitizer_alerts=list(screen.sanitizer_alerts),
        screenshot_path=shot_path,
        error=err,
        target_label=target_label,
        owner=owner or action.source,
        screen_dump=format_screen_dump_lines(screen),
        inspector=inspector_snap,
    )
    steps.append(trace)
    if agent.trace_dir is not None:
        try:
            agent.trace_dir.mkdir(parents=True, exist_ok=True)
            with (agent.trace_dir / "trace.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(trace.to_dict(), ensure_ascii=False) + "\n")
        except Exception as exc:
            warnings.warn(
                f"Failed to append trace.jsonl step {step_num}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
    agent._emit(
        "tool_result",
        step=step_num,
        step_trace=trace,
        target_element=target_el,
        output=format_tool_output(action, screen, executed, err),
    )
    return trace


def denormalize_tap_xy(
    tap_xy: tuple[int, int], screen_width: int, screen_height: int
) -> tuple[int, int]:
    """Convert normalized 0..1000 `[x, y]` coordinates into device pixel coordinates."""
    w = max(1, int(screen_width or 1260))
    h = max(1, int(screen_height or 2720))
    nx = max(0, min(1000, int(tap_xy[0])))
    ny = max(0, min(1000, int(tap_xy[1])))
    px = min(w - 1, max(0, int(round(nx * w / 1000.0))))
    py = min(h - 1, max(0, int(round(ny * h / 1000.0))))
    return (px, py)


def _compact_hint_for_note(hybrid_hint: str) -> str:
    hint = (hybrid_hint or "").strip()
    if not hint:
        return ""
    if "Escalation reason:" in hint:
        hint = hint.split("Escalation reason:")[-1].strip(" ]")
    else:
        hint = hint.splitlines()[0].strip()
    if len(hint) > 64:
        return f"{hint[:61].rstrip()}..."
    return hint


def decide_with_llm(
    agent: HarmonyMobileJevAgent,
    *,
    mode: str,
    goal: str,
    screen: NormalizedScreen,
    steps: list[StepTrace],
    installed_apps: list[str] | None,
    shot_path: str | None,
    hybrid_hint: str = "",
    working_memory: WorkingMemory | None = None,
    plan_steps: list[dict[str, Any]] | None = None,
    force_vision: bool = False,
    role: str = "executor",
    expected_app_bundles: set[str] | None = None,
    session_summary: str = "",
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
    mutate_memory: bool = True,
) -> tuple[AgentAction, LLMDecision]:
    """Build compacted Mobilerun state, invoke System Two LLM, and optionally mutate memory."""
    assert agent.llm is not None
    app_limit = 80 if role == "manager" else 25
    ranked_apps = (
        rank_installed_apps_for_llm(installed_apps, goal, limit=app_limit)
        if installed_apps and not final_review_mode
        else None
    )
    mem_snap = working_memory.snapshot() if working_memory is not None else None
    if not final_review_mode and working_memory is not None and working_memory.text_bindings:
        mem_snap = list(mem_snap or []) + [
            f"[bind]{k}={v}" for k, v in working_memory.text_bindings.items()
        ]
    mob_state = agent.context_manager.prepare_llm_state(
        mode=mode,
        goal=goal,
        screen=screen,
        steps=steps,
        installed_apps=ranked_apps,
        launcher_bundles=agent.LAUNCHER_BUNDLES,
        expected_app_bundles=expected_app_bundles,
        hybrid_hint="" if final_review_mode else hybrid_hint,
        working_memory=mem_snap,
        plan_steps=plan_steps,
        role=role,
        session_summary="" if final_review_mode else (session_summary or agent._active_session_summary),
    )
    review_actions = (
        format_action_history_for_llm(steps, limit=min(len(steps), 30), current_screen=screen)
        if final_review_mode and len(steps) > 5
        else mob_state.action_history
    )
    effective_shot: Path | None = Path(shot_path) if shot_path else None
    will_use_vision = bool(
        effective_shot is not None
        and effective_shot.is_file()
        and (force_vision or getattr(agent.llm, "enable_vision", False))
    )
    if will_use_vision and som_enabled() and effective_shot is not None:
        allowed_idxs = extract_valid_screen_indices(mob_state.screen_state)
        effective_shot = render_som_screenshot(
            effective_shot,
            screen,
            allowed_indices=allowed_idxs,
            draw_ruler=bool(screen.needs_visual_fallback or len(allowed_idxs) <= 4),
        )
    kwargs: dict[str, Any] = {
        "mode": mob_state.mode,
        "goal": mob_state.goal,
        "screen_state": mob_state.screen_state,
        "recent_actions": review_actions,
        "installed_apps": None if final_review_mode else mob_state.installed_apps,
        "screenshot_path": effective_shot,
        "hybrid_hint": "" if final_review_mode else mob_state.hybrid_hint,
    }
    accepts_var_kw = agent._llm_accepts_var_kw
    params = agent._llm_decide_param_names
    if working_memory is not None and (accepts_var_kw or "working_memory" in params):
        kwargs["working_memory"] = mob_state.working_memory
    if not final_review_mode and mob_state.plan_steps is not None and (accepts_var_kw or "plan_steps" in params):
        kwargs["plan_steps"] = mob_state.plan_steps
    if accepts_var_kw or "force_vision" in params:
        kwargs["force_vision"] = force_vision
    if accepts_var_kw or "role" in params:
        kwargs["role"] = mob_state.role
    if not final_review_mode and mob_state.app_hints and (accepts_var_kw or "app_hints" in params):
        kwargs["app_hints"] = mob_state.app_hints
    if not final_review_mode and mob_state.session_summary and (accepts_var_kw or "session_summary" in params):
        kwargs["session_summary"] = mob_state.session_summary
    if accepts_var_kw or "max_context_chars" in params:
        kwargs["max_context_chars"] = agent.context_manager.max_prompt_chars
    if manager_protocol and (accepts_var_kw or "manager_protocol" in params):
        kwargs["manager_protocol"] = True
        kwargs["plan_text"] = "" if final_review_mode else plan_text
        kwargs["progress_summary"] = "" if final_review_mode else progress_summary
        kwargs["current_subgoal"] = "" if final_review_mode else current_subgoal
        kwargs["device_date"] = device_date
        kwargs["previous_screen_state"] = "" if final_review_mode else previous_screen_state
        kwargs["error_history"] = [] if final_review_mode else (error_history or [])
        kwargs["pending_user_messages"] = pending_user_messages or []
        kwargs["backend_note"] = "" if final_review_mode else backend_note
        if checklist_mode or checklist_text or escalation_note:
            if accepts_var_kw or "checklist_mode" in params:
                kwargs["checklist_mode"] = bool(checklist_mode)
            if accepts_var_kw or "checklist_text" in params:
                kwargs["checklist_text"] = checklist_text
            if accepts_var_kw or "escalation_note" in params:
                kwargs["escalation_note"] = escalation_note
        if final_review_mode and (accepts_var_kw or "final_review_mode" in params):
            kwargs["final_review_mode"] = True

    dec = agent.llm.decide(**kwargs)
    if getattr(agent, "capture_inspector", False):
        raw_dbg = getattr(agent.llm, "_last_prompt_debug", None) or {}
        llm_debug: dict[str, Any] = {
            "role": role,
            "mode": mode,
            "model": dec.model,
            "hybrid_hint": hybrid_hint,
            "used_vision": bool(raw_dbg.get("used_vision", will_use_vision)),
            "som_screenshot_path": str(effective_shot) if (will_use_vision and effective_shot) else None,
            "system_prompt": str(raw_dbg.get("system_prompt") or "")[:6000],
            "user_prompt": str(raw_dbg.get("user_prompt") or mob_state.screen_state)[:10000],
            "reasoning": dec.reasoning,
            "action": dec.action,
            "target_index": dec.target_index,
            "tap_xy": list(dec.tap_xy) if dec.tap_xy else None,
            "tap_xy_normalized": bool(dec.tap_xy_normalized),
            "raw_text": (dec.raw_text or "")[:3000],
            "input_tokens": dec.input_tokens,
            "output_tokens": dec.output_tokens,
            "latency_ms": round(float(dec.latency_ms or 0.0), 1),
        }
        buf = getattr(agent, "_step_inspector_buf", None)
        if isinstance(buf, dict):
            buf["llm"] = llm_debug
        agent._emit("llm_prompt_debug", **llm_debug)
    if dec.tap_xy is not None and getattr(dec, "tap_xy_normalized", False):
        dec.tap_xy = denormalize_tap_xy(dec.tap_xy, screen.screen_width, screen.screen_height)
        dec.tap_xy_normalized = False
    if mutate_memory and working_memory is not None:
        if dec.memory:
            working_memory.update(dec.memory)
        add_mem = getattr(dec, "add_memory", "")
        if add_mem:
            working_memory.update([add_mem])
        dec_bindings = getattr(dec, "text_bindings", None)
        if dec_bindings:
            working_memory.bind_texts(dec_bindings)
        if (
            dec.action == ActionType.TAP.value
            and dec.target_index is None
            and dec.tap_xy is not None
        ):
            working_memory.add_coord_hint(
                screen.foreground_bundle,
                dec.reasoning or "tap_xy",
                dec.tap_xy[0],
                dec.tap_xy[1],
            )
        agent._last_run_memory = working_memory.snapshot()

    act_type = (
        ActionType(dec.action)
        if dec.action in ActionType._value2member_map_
        else ActionType.WAIT
    )
    raw_note = dec.reasoning.strip()
    note = raw_note if act_type == ActionType.DONE else raw_note[:120]
    compact_hint = _compact_hint_for_note(hybrid_hint)
    if compact_hint and not note:
        note = f"[{compact_hint}]"
    elif compact_hint:
        note = f"{note} [{compact_hint}]"
    action = AgentAction(
        action=act_type,
        target_index=dec.target_index,
        tap_xy=dec.tap_xy,
        text=dec.text,
        bundle_name=dec.bundle_name,
        submit=dec.submit,
        confidence=0.90,
        source="llm",
        note=note,
    )
    return action, dec


def unchanged_screen_warning(steps: list[StepTrace], screen: NormalizedScreen) -> str | None:
    if not steps:
        return None
    last = steps[-1]
    if last.screen_fingerprint == screen.fingerprint:
        idx_part = f"#{last.action.target_index}" if last.action.target_index is not None else ""
        return f"No change after {last.action.action.value}{idx_part}; avoid repeat."
    return None


def compact_recent_actions_for_jev(
    steps: list[StepTrace],
    limit: int = 2,
    *,
    current_fingerprint: str = "",
    current_element_count: int | None = None,
    current_bundle: str = "",
) -> list[dict[str, Any]]:
    if not steps or limit <= 0:
        return []
    obs_ids: dict[str, str] = {}

    def _obs_tag(fp: str) -> str:
        if not fp:
            return ""
        if fp not in obs_ids:
            obs_ids[fp] = f"o{len(obs_ids) + 1}"
        return obs_ids[fp]

    for s_all in steps:
        _obs_tag(s_all.screen_fingerprint)
    if current_fingerprint:
        _obs_tag(current_fingerprint)

    out: list[dict[str, Any]] = []
    for i in range(max(0, len(steps) - limit), len(steps)):
        s = steps[i]
        entry: dict[str, Any] = {"src": s.action.source, "action": s.action.action.value}
        if s.action.target_index is not None:
            entry["idx"] = s.action.target_index
        if s.target_label:
            entry["target"] = s.target_label[:14]
        if s.action.action == ActionType.TYPE_TEXT and s.action.text:
            entry["text"] = s.action.text[:12]
        has_next = i + 1 < len(steps)
        next_fp = steps[i + 1].screen_fingerprint if has_next else current_fingerprint
        next_cnt = steps[i + 1].element_count if has_next else current_element_count
        next_bnd = steps[i + 1].foreground_bundle if has_next else current_bundle
        o_prev, o_next = _obs_tag(s.screen_fingerprint), _obs_tag(next_fp)
        if o_prev and o_next:
            entry["obs"] = f"{o_prev}->{o_next}"
        if not s.executed:
            entry["effect"] = "failed"
        elif next_fp and s.action.action != ActionType.WAIT:
            entry["effect"] = "same" if next_fp == s.screen_fingerprint else "changed"
            if next_bnd and s.foreground_bundle and next_bnd != s.foreground_bundle:
                entry["delta"] = f"app:{next_bnd.split('.')[-1]}"
            elif next_cnt is not None and next_fp != s.screen_fingerprint:
                entry["delta"] = f"el:{s.element_count}->{next_cnt}"
        out.append(entry)
    return out
