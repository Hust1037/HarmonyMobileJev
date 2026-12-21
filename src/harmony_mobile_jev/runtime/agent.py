"""HarmonyMobileJevAgent facade coordinating Perception, Cognition, Execution, and Reporting."""

from __future__ import annotations

import base64
import hashlib
import inspect
import io
import json
import os
import tempfile
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..cognition.context_manager import MobileContextManager
from ..cognition.criteria import (
    build_app_criteria,
    build_interactive_criteria,
    is_top_search_candidate,
    rank_installed_apps_for_llm,
    resolve_jev_max_candidates,
    resolve_jev_max_elements,
    shrink_for_token_budget,
)
from ..cognition.jev_client import JevClient, JevClientError
from ..cognition.llm_client import GenerativeLLMClient, LLMClient, LLMDecision
from ..cognition.router import EscalationRouter, WorkingMemory
from ..core.config import DANGER_POLICIES, DEFAULT_DANGER_KEYWORDS
from ..core.intent import (
    BILINGUAL_SYNONYMS,
    GENERIC_NON_APP_TARGETS,
    SYSTEM_APP_HINTS,
    extract_goal_terms,
    extract_input_text_from_goal,
    extract_target_app_name,
    extract_target_app_names,
    goal_relevance_score,
    infer_wait_seconds,
    resolve_target_app_bundle,
)
from ..core.models import (
    ActionType,
    AgentAction,
    NormalizedScreen,
    RunResult,
    StepTrace,
    UIElement,
)
from ..execution.drivers.base import HarmonyDriver
from ..execution.executor import ActionExecutor
from ..execution.guard import parse_danger_keywords
from ..perception.grid_overlay import draw_grid_overlay, grid_cell_to_xy
from ..perception.ocr_extractor import OcrBackend, build_default_ocr_backend, ocr_image_to_screen
from ..perception.ui_normalizer import DEFAULT_MAX_ELEMENTS, normalize_harmony_layout
from ..reporting.console import format_tool_output
from .audit_runner import find_privacy_buttons, run_security_audit_loop
from .goal_runner import run_goal_loop


def _env_flag(name: str) -> bool:
    return (os.getenv(name, "") or "").strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, *, lo: int, hi: int) -> int:
    raw = (os.getenv(name, "") or "").strip()
    if not raw:
        return default
    try:
        return max(lo, min(int(raw), hi))
    except ValueError:
        return default


def _env_float(name: str, default: float, *, lo: float, hi: float) -> float:
    raw = (os.getenv(name, "") or "").strip()
    if not raw:
        return default
    try:
        return max(lo, min(float(raw), hi))
    except ValueError:
        return default


class HarmonyMobileJevAgent:
    """HarmonyOS NEXT GUI agent & dynamic privacy/security compliance auditor."""

    LAUNCHER_BUNDLES = frozenset({
        "com.ohos.sceneboard",
        "com.ohos.launcher",
        "com.huawei.hmos.launcher",
    })
    _SYSTEM_APP_HINTS = SYSTEM_APP_HINTS
    _BILINGUAL_SYNONYMS = BILINGUAL_SYNONYMS
    _GENERIC_NON_APP_TARGETS = GENERIC_NON_APP_TARGETS

    def __init__(
        self,
        driver: HarmonyDriver,
        jev_client: JevClient | None = None,
        *,
        llm_client: LLMClient | None = None,
        ocr_backend: OcrBackend | None = None,
        brain: str = "jev",  # "jev" | "llm" | "hybrid" | "grid_vlm" | "ocr_hybrid"
        hybrid_conf_threshold: float = 0.35,
        grid_cols: int = 6,
        grid_rows: int = 12,
        max_steps: int = 15,
        step_delay_sec: float = 0.25,
        capture_screenshots: bool = False,
        jev_images: bool = False,
        allow_ondemand_screenshots: bool = True,
        trace_dir: Path | None = None,
        noul_threshold: float = 0.75,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        auto_launch_app: bool | None = None,
        context_window: int | None = None,
        cards_dir: Path | None = None,
        app_memory_path: Path | None = None,
        execution_arch: str | None = None,
        jev_min_confidence: float = 0.0,
        checklist_mode: bool | None = None,
        danger_keywords: str | tuple[str, ...] | None = None,
        danger_policy: str | None = None,
    ) -> None:
        if brain not in {"jev", "llm", "hybrid", "grid_vlm", "ocr_hybrid"}:
            raise ValueError(f"Unsupported brain mode: {brain}")
        resolved_arch = (
            execution_arch
            or os.getenv("HMJEV_EXECUTION_ARCH", "").strip().lower()
            or "auto"
        )
        if resolved_arch not in {"auto", "manager", "legacy"}:
            raise ValueError(f"Unsupported execution_arch: {resolved_arch}")
        if brain in {"jev", "hybrid", "ocr_hybrid"} and jev_client is None:
            raise ValueError(f"`jev_client` is required for brain='{brain}'")
        if brain in {"llm", "hybrid", "grid_vlm"} and llm_client is None:
            raise ValueError(f"`llm_client` is required for brain='{brain}'")

        from ..execution.drivers.mock_driver import MockHarmonyDriver

        is_mock_driver = isinstance(driver, MockHarmonyDriver)
        self.driver = driver
        self.jev = jev_client
        self.llm = llm_client
        self.ocr_backend = ocr_backend
        self.brain = brain
        self.hybrid_conf_threshold = hybrid_conf_threshold
        self.grid_cols = grid_cols
        self.grid_rows = grid_rows
        self.max_steps = max_steps
        self.step_delay_sec = step_delay_sec
        self.jev_images = jev_images
        self.capture_screenshots = (
            capture_screenshots or jev_images or (brain in {"grid_vlm", "ocr_hybrid"})
        )
        self.allow_ondemand_screenshots = bool(allow_ondemand_screenshots)
        self.trace_dir = trace_dir
        self.noul_threshold = noul_threshold
        self.on_event = on_event
        if auto_launch_app is None:
            self.auto_launch_app = not is_mock_driver
        else:
            self.auto_launch_app = auto_launch_app
        self._active_goal_wait_sec: float | None = None
        self._active_session_summary: str = ""
        self._last_run_memory: list[str] = []
        self.context_window = context_window
        self.context_manager = MobileContextManager(
            context_window=context_window,
            cards_dir=cards_dir,
            app_memory_path=app_memory_path,
            enable_persistent_memory=(not is_mock_driver) or (app_memory_path is not None),
        )
        self.router = EscalationRouter()
        self.execution_arch = resolved_arch
        env_conf = os.getenv("HMJEV_JEV_MIN_CONF", "").strip()
        if jev_min_confidence and jev_min_confidence > 0:
            resolved_conf = float(jev_min_confidence)
        elif env_conf:
            try:
                resolved_conf = max(0.0, min(float(env_conf), 0.99))
            except ValueError:
                resolved_conf = 0.0
        else:
            resolved_conf = 0.0
        self.jev_min_confidence = resolved_conf
        if checklist_mode is None:
            checklist_env = os.getenv("HMJEV_CHECKLIST_MODE", "").strip().lower()
            self.checklist_mode = checklist_env in {"1", "true", "yes", "on"}
        else:
            self.checklist_mode = bool(checklist_mode)
        if danger_keywords is None:
            self.danger_keywords = parse_danger_keywords(
                os.getenv("HMJEV_DANGER_KEYWORDS"), DEFAULT_DANGER_KEYWORDS
            )
        elif isinstance(danger_keywords, str):
            self.danger_keywords = parse_danger_keywords(danger_keywords, DEFAULT_DANGER_KEYWORDS)
        else:
            self.danger_keywords = tuple(
                str(k).strip() for k in danger_keywords if str(k).strip()
            ) or DEFAULT_DANGER_KEYWORDS
        raw_policy = (
            danger_policy
            if danger_policy is not None
            else (os.getenv("HMJEV_DANGER_POLICY") or "block")
        )
        resolved_policy = str(raw_policy or "block").strip().lower()
        self.danger_policy = resolved_policy if resolved_policy in DANGER_POLICIES else "block"
        # Latency-experiment switches: all default off so an unconfigured run behaves as before.
        self.jev_mismatch_fallback = _env_flag("HMJEV_JEV_MISMATCH_FALLBACK")
        self.jev_reuse = _env_flag("HMJEV_JEV_REUSE")
        # Both consumers read target probabilities out of `raw_action`, which is only populated
        # when the ranking data is on — so a single flag must be enough to run the experiment.
        self.jev_ranking_cache = (
            _env_flag("HMJEV_JEV_RANKING_CACHE")
            or self.jev_mismatch_fallback
            or self.jev_reuse
        )
        self.jev_reuse_max = _env_int("HMJEV_JEV_REUSE_MAX", 2, lo=1, hi=6)
        self.router_enabled = _env_flag("HMJEV_ROUTER")
        self.router_literal_direct = _env_flag("HMJEV_ROUTER_LITERAL_DIRECT")
        self.settle_reobserve_sec = _env_float("HMJEV_SETTLE_REOBSERVE_SEC", 0.0, lo=0.0, hi=5.0)
        self.executor = ActionExecutor(driver, default_step_delay_sec=step_delay_sec)
        self._ondemand_tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._llm_accepts_var_kw, self._llm_decide_param_names = self._inspect_llm_decide_params(
            llm_client
        )

    @staticmethod
    def _inspect_llm_decide_params(llm_client: LLMClient | None) -> tuple[bool, frozenset[str]]:
        if llm_client is None:
            return False, frozenset()
        try:
            params = inspect.signature(llm_client.decide).parameters
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            return accepts_var_kw, frozenset(params.keys())
        except (TypeError, ValueError):
            return False, frozenset()

    # ------------------------------------------------------------------
    # Public Execution Entrypoints
    # ------------------------------------------------------------------
    def run_goal(
        self,
        goal: str,
        start_bundle: str | None = None,
        *,
        initial_memory: list[str] | None = None,
        session_summary: str = "",
    ) -> RunResult:
        wait_sec = infer_wait_seconds(goal)
        self._active_goal_wait_sec = wait_sec
        self._active_session_summary = session_summary
        self._last_run_memory = list(initial_memory or [])
        try:
            if self._should_use_manager_loop():
                from .manager_loop import run_manager_loop

                return run_manager_loop(
                    self,
                    goal=goal,
                    start_bundle=start_bundle,
                    wait_sec=wait_sec,
                    initial_memory=initial_memory,
                    session_summary=session_summary,
                )
            return run_goal_loop(
                self,
                goal=goal,
                start_bundle=start_bundle,
                wait_sec=wait_sec,
                initial_memory=initial_memory,
                session_summary=session_summary,
            )
        finally:
            self._active_goal_wait_sec = None
            self._active_session_summary = ""
            self._cleanup_ondemand_tmp()

    def run_security_audit(
        self,
        bundle_name: str,
        ability_name: str = "EntryAbility",
    ) -> RunResult:
        try:
            return run_security_audit_loop(
                self, bundle_name=bundle_name, ability_name=ability_name
            )
        finally:
            self._cleanup_ondemand_tmp()

    # ------------------------------------------------------------------
    # Observation, Execution, and Telemetry Helpers
    # ------------------------------------------------------------------
    def _emit(self, event_type: str, **payload: Any) -> None:
        if self.on_event is not None:
            self.on_event({"type": event_type, **payload})

    def _emit_event(self, event_type: str, **payload: Any) -> None:
        self._emit(event_type, **payload)

    def _should_use_manager_loop(self) -> bool:
        """Resolve whether goal runs use the Manager–Jev single-action tight loop.

        - `execution_arch="legacy"` keeps the old Jev-first loop.
        - `execution_arch="manager"` forces the new loop whenever an LLM exists.
        - `auto` uses the new loop for `llm` brain and for `hybrid` with the real
          `GenerativeLLMClient`; lightweight custom/mock hybrid LLMs keep the legacy
          loop for backward compatibility (tests / custom embeddings) unless opted in.
        """
        if self.llm is None or self.brain not in {"hybrid", "llm"}:
            return False
        if self.execution_arch == "legacy":
            return False
        if self.execution_arch == "manager":
            return True
        if self.brain == "llm":
            return True
        return isinstance(self.llm, GenerativeLLMClient)

    def _observe_timed(self) -> tuple[NormalizedScreen, float, float, float]:
        """Observe with device-dump and normalization timed separately.

        Returns `(screen, total_ms, dump_ms, normalize_ms)`.
        """
        t0 = time.perf_counter()
        observe_fn = getattr(self.driver, "observe_snapshot", None)
        if callable(observe_fn):
            fg_bundle, fg_ability, raw_layout = observe_fn()
        else:
            fg_bundle, fg_ability = self.driver.get_foreground_app()
            raw_layout = self.driver.dump_layout()
        t1 = time.perf_counter()
        norm_max_elements = max(
            DEFAULT_MAX_ELEMENTS,
            resolve_jev_max_candidates(),
            resolve_jev_max_elements(),
        )
        screen = normalize_harmony_layout(
            raw_layout,
            foreground_bundle=fg_bundle,
            foreground_ability=fg_ability,
            max_elements=norm_max_elements,
        )
        t2 = time.perf_counter()
        return screen, (t2 - t0) * 1000.0, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

    def _observe(self) -> tuple[NormalizedScreen, float]:
        screen, total_ms, _dump_ms, _normalize_ms = self._observe_timed()
        return screen, total_ms

    def _observe_ocr_only(self, step: int) -> tuple[NormalizedScreen, str, float]:
        t0 = time.perf_counter()
        base_dir = self.trace_dir or Path("traces") / "ocr_tmp"
        raw_shot = base_dir / "screenshots" / f"step_{step:02d}.png"
        saved = self.driver.screenshot(raw_shot)
        if not saved or not saved.is_file():
            raise RuntimeError("ocr_hybrid mode requires device screenshot, but screenshot() returned None")
        if self.ocr_backend is None:
            self.ocr_backend = build_default_ocr_backend()
        screen = ocr_image_to_screen(saved, self.ocr_backend)
        return screen, str(saved), (time.perf_counter() - t0) * 1000.0

    def _observe_grid_only(self, step: int) -> tuple[NormalizedScreen, str, float]:
        t0 = time.perf_counter()
        base_dir = self.trace_dir or Path("traces") / "grid_tmp"
        raw_shot = base_dir / "screenshots" / f"step_{step:02d}.png"
        saved = self.driver.screenshot(raw_shot)
        if not saved or not saved.is_file():
            raise RuntimeError("grid_vlm mode requires device screenshot, but screenshot() returned None")
        grid_shot = base_dir / "screenshots" / f"step_{step:02d}_grid.jpg"
        _, orig_w, orig_h = draw_grid_overlay(
            saved, grid_shot, cols=self.grid_cols, rows=self.grid_rows
        )
        fp = hashlib.sha256(saved.read_bytes()).hexdigest()[:16]
        screen = NormalizedScreen(
            elements=[],
            fingerprint=fp,
            foreground_bundle="visual_only",
            foreground_ability="",
            screen_width=orig_w,
            screen_height=orig_h,
        )
        return screen, str(grid_shot), (time.perf_counter() - t0) * 1000.0

    def _save_step_screenshot(self, step: int) -> str | None:
        if not self.capture_screenshots or self.trace_dir is None:
            return None
        path = self.trace_dir / "screenshots" / f"step_{step:02d}.png"
        saved = self.driver.screenshot(path)
        return str(saved) if saved else None

    def _cleanup_ondemand_tmp(self) -> None:
        if self._ondemand_tmp_dir is not None:
            try:
                self._ondemand_tmp_dir.cleanup()
            except Exception:
                pass
            self._ondemand_tmp_dir = None

    def _capture_ondemand_screenshot(self, step: int) -> str | None:
        if not self.allow_ondemand_screenshots and not self.capture_screenshots:
            return None
        if self.trace_dir is not None:
            path = self.trace_dir / "screenshots" / f"step_{step:02d}_fallback.png"
        else:
            if self._ondemand_tmp_dir is None:
                self._ondemand_tmp_dir = tempfile.TemporaryDirectory(prefix="hmjev_vis_")
            path = Path(self._ondemand_tmp_dir.name) / f"step_{step:02d}_fallback.png"
        try:
            saved = self.driver.screenshot(path)
            return str(saved) if saved else None
        except Exception:
            return None

    def _execute_action(
        self,
        action: AgentAction,
        screen: NormalizedScreen,
    ) -> tuple[bool, float, str | None]:
        return self.executor.execute(
            action, screen, active_goal_wait_sec=self._active_goal_wait_sec
        )

    def _execute_and_record_step(
        self,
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
    ) -> StepTrace:
        target_el = (
            screen.find_by_index(action.target_index)
            if action.target_index is not None
            else None
        )
        self._emit(
            "decision",
            step=step_num,
            action=action,
            target_element=target_el,
            decide_ms=decide_ms,
            server_decide_ms=server_decide_ms,
            jev_tokens=jev_in_tok,
            llm_tokens=llm_in_tok + llm_out_tok,
        )
        executed, exec_ms, err = self._execute_action(action, screen)
        target_label = target_el.to_jev_label(max_text_len=14) if target_el is not None else ""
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
        )
        steps.append(trace)
        if self.trace_dir is not None:
            try:
                self.trace_dir.mkdir(parents=True, exist_ok=True)
                with (self.trace_dir / "trace.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(trace.to_dict(), ensure_ascii=False) + "\n")
            except Exception as exc:
                warnings.warn(f"Failed to append trace.jsonl step {step_num}: {exc}", RuntimeWarning, stacklevel=2)
        self._emit(
            "tool_result",
            step=step_num,
            step_trace=trace,
            target_element=target_el,
            output=format_tool_output(action, screen, executed, err),
        )
        return trace

    # ------------------------------------------------------------------
    # Cognitive Invocation Helpers (System One & System Two)
    # ------------------------------------------------------------------
    def _encode_shot_for_jev(self, shot_path: str | None) -> list[str] | None:
        if not self.jev_images or not shot_path:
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
            warnings.warn(f"Failed to encode screenshot {shot_path} for Jev: {exc}", RuntimeWarning, stacklevel=2)
            return None

    def _call_jev(
        self,
        state_payload: str | dict[str, Any],
        questions: dict[str, dict[str, Any]],
        shot_path: str | None,
    ) -> Any:
        assert self.jev is not None
        shot_imgs = self._encode_shot_for_jev(shot_path)
        kwargs: dict[str, Any] = (
            {"images": shot_imgs, "enable_images": True} if shot_imgs else {}
        )
        try:
            return self.jev.system_one(state_payload, questions, **kwargs)
        except JevClientError as exc:
            msg = str(exc)
            if "token_budget_exceeded" not in msg and "32768" not in msg:
                raise
            compact_state, compact_qs = shrink_for_token_budget(state_payload, questions)
            return self.jev.system_one(compact_state, compact_qs, **kwargs)

    def _decide_with_llm(
        self,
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
    ) -> tuple[AgentAction, LLMDecision]:
        assert self.llm is not None
        ranked_apps = (
            rank_installed_apps_for_llm(installed_apps, goal, limit=25)
            if installed_apps
            else None
        )
        mem_snap = working_memory.snapshot() if working_memory is not None else None
        if working_memory is not None and working_memory.text_bindings:
            mem_snap = list(mem_snap or []) + [
                f"[bind]{k}={v}" for k, v in working_memory.text_bindings.items()
            ]
        mob_state = self.context_manager.prepare_llm_state(
            mode=mode,
            goal=goal,
            screen=screen,
            steps=steps,
            installed_apps=ranked_apps,
            launcher_bundles=self.LAUNCHER_BUNDLES,
            expected_app_bundles=expected_app_bundles,
            hybrid_hint=hybrid_hint,
            working_memory=mem_snap,
            plan_steps=plan_steps,
            role=role,
            session_summary=session_summary or self._active_session_summary,
        )
        kwargs: dict[str, Any] = {
            "mode": mob_state.mode,
            "goal": mob_state.goal,
            "screen_state": mob_state.screen_state,
            "recent_actions": mob_state.action_history,
            "installed_apps": mob_state.installed_apps,
            "screenshot_path": Path(shot_path) if shot_path else None,
            "hybrid_hint": mob_state.hybrid_hint,
        }
        accepts_var_kw = self._llm_accepts_var_kw
        params = self._llm_decide_param_names
        if working_memory is not None and (accepts_var_kw or "working_memory" in params):
            kwargs["working_memory"] = mob_state.working_memory
        if mob_state.plan_steps is not None and (accepts_var_kw or "plan_steps" in params):
            kwargs["plan_steps"] = mob_state.plan_steps
        if accepts_var_kw or "force_vision" in params:
            kwargs["force_vision"] = force_vision
        if accepts_var_kw or "role" in params:
            kwargs["role"] = mob_state.role
        if mob_state.app_hints and (accepts_var_kw or "app_hints" in params):
            kwargs["app_hints"] = mob_state.app_hints
        if mob_state.session_summary and (accepts_var_kw or "session_summary" in params):
            kwargs["session_summary"] = mob_state.session_summary
        if accepts_var_kw or "max_context_chars" in params:
            kwargs["max_context_chars"] = self.context_manager.max_prompt_chars
        if manager_protocol and (accepts_var_kw or "manager_protocol" in params):
            kwargs["manager_protocol"] = True
            kwargs["plan_text"] = plan_text
            kwargs["progress_summary"] = progress_summary
            kwargs["current_subgoal"] = current_subgoal
            kwargs["device_date"] = device_date
            kwargs["previous_screen_state"] = previous_screen_state
            kwargs["error_history"] = error_history or []
            kwargs["pending_user_messages"] = pending_user_messages or []
            kwargs["backend_note"] = backend_note
            if checklist_mode or checklist_text or escalation_note:
                if accepts_var_kw or "checklist_mode" in params:
                    kwargs["checklist_mode"] = bool(checklist_mode)
                if accepts_var_kw or "checklist_text" in params:
                    kwargs["checklist_text"] = checklist_text
                if accepts_var_kw or "escalation_note" in params:
                    kwargs["escalation_note"] = escalation_note

        dec = self.llm.decide(**kwargs)
        if working_memory is not None and dec.memory:
            working_memory.update(dec.memory)
        add_mem = getattr(dec, "add_memory", "")
        if working_memory is not None and add_mem:
            working_memory.update([add_mem])
        dec_bindings = getattr(dec, "text_bindings", None)
        if working_memory is not None and dec_bindings:
            working_memory.bind_texts(dec_bindings)
        if (
            working_memory is not None
            and dec.action == ActionType.TAP.value
            and dec.target_index is None
            and dec.tap_xy is not None
        ):
            working_memory.add_coord_hint(
                screen.foreground_bundle,
                dec.reasoning or "tap_xy",
                dec.tap_xy[0],
                dec.tap_xy[1],
            )
        if working_memory is not None:
            self._last_run_memory = working_memory.snapshot()

        act_type = (
            ActionType(dec.action)
            if dec.action in ActionType._value2member_map_
            else ActionType.WAIT
        )
        note = dec.reasoning.strip()
        if hybrid_hint and not note:
            note = f"[{hybrid_hint}]"
        elif hybrid_hint:
            note = f"{note} [{hybrid_hint}]"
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

    def _decide_with_grid_vlm(
        self,
        *,
        mode: str,
        goal: str,
        screen: NormalizedScreen,
        steps: list[StepTrace],
        grid_shot_path: str,
    ) -> tuple[AgentAction, LLMDecision]:
        assert self.llm is not None
        dec = self.llm.decide(
            mode=mode,
            goal=goal,
            screen_state=(
                f"Pure-Vision Grid Mode (NO accessibility tree). "
                f"Screen: {screen.screen_width}x{screen.screen_height}, "
                f"Grid: {self.grid_cols} cols (A..F) x {self.grid_rows} rows (1..{self.grid_rows})."
            ),
            recent_actions=[s.action.to_dict() for s in steps[-4:]],
            installed_apps=None,
            screenshot_path=Path(grid_shot_path),
            grid_mode=True,
        )
        act_type = (
            ActionType(dec.action)
            if dec.action in ActionType._value2member_map_
            else ActionType.WAIT
        )
        tap_xy = dec.tap_xy
        if act_type in {ActionType.TAP, ActionType.TYPE_TEXT} and dec.grid_cell:
            tap_xy = grid_cell_to_xy(
                dec.grid_cell,
                screen.screen_width,
                screen.screen_height,
                cols=self.grid_cols,
                rows=self.grid_rows,
            )
        action = AgentAction(
            action=act_type,
            tap_xy=tap_xy,
            grid_cell=dec.grid_cell,
            text=dec.text,
            confidence=0.90,
            source="grid_vlm",
            note=dec.reasoning,
        )
        return action, dec

    # ------------------------------------------------------------------
    # Thin Delegating Methods (Preserving Compatibility with Direct Unit Tests)
    # ------------------------------------------------------------------
    @staticmethod
    def _unchanged_screen_warning(
        steps: list[StepTrace], screen: NormalizedScreen
    ) -> str | None:
        if not steps:
            return None
        last = steps[-1]
        if last.screen_fingerprint == screen.fingerprint:
            idx_part = f"#{last.action.target_index}" if last.action.target_index is not None else ""
            return f"No change after {last.action.action.value}{idx_part}; avoid repeat."
        return None

    @staticmethod
    def _compact_recent_actions_for_jev(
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

        start_idx = max(0, len(steps) - limit)
        out: list[dict[str, Any]] = []
        for i in range(start_idx, len(steps)):
            s = steps[i]
            entry: dict[str, Any] = {
                "src": s.action.source,
                "action": s.action.action.value,
            }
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
            o_prev = _obs_tag(s.screen_fingerprint)
            o_next = _obs_tag(next_fp)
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

    @staticmethod
    def _extract_input_text_from_goal(goal: str) -> str | None:
        return extract_input_text_from_goal(goal)

    @classmethod
    def _extract_target_app_names(cls, goal: str) -> list[str]:
        return extract_target_app_names(goal)

    @classmethod
    def _extract_target_app_name(cls, goal: str) -> str | None:
        return extract_target_app_name(goal)

    def _resolve_target_app_bundle(
        self, app_query: str, installed_apps: list[str]
    ) -> str | None:
        return resolve_target_app_bundle(self.driver, app_query, installed_apps)

    @classmethod
    def _extract_goal_terms(cls, goal: str) -> set[str]:
        return extract_goal_terms(goal)

    @staticmethod
    def _goal_relevance_score(text: str, terms: set[str]) -> int:
        return goal_relevance_score(text, terms)

    @staticmethod
    def _is_top_search_candidate(el: UIElement, screen: NormalizedScreen) -> bool:
        return is_top_search_candidate(el, screen)

    def _build_interactive_criteria(self, *args: Any, **kwargs: Any) -> dict[str, str]:
        return build_interactive_criteria(*args, **kwargs)

    def _build_app_criteria(self, *args: Any, **kwargs: Any) -> dict[str, str]:
        return build_app_criteria(*args, **kwargs)

    def _rank_installed_apps_for_llm(
        self, installed_apps: list[str] | None, goal: str, limit: int = 30
    ) -> list[str] | None:
        return rank_installed_apps_for_llm(installed_apps, goal, limit=limit)

    @staticmethod
    def _shrink_for_token_budget(
        state_payload: str | dict[str, Any],
        questions: dict[str, dict[str, Any]],
    ) -> tuple[str | dict[str, Any], dict[str, dict[str, Any]]]:
        return shrink_for_token_budget(state_payload, questions)

    def _find_privacy_buttons(
        self, screen: NormalizedScreen
    ) -> tuple[bool, UIElement | None, UIElement | None]:
        return find_privacy_buttons(screen)
