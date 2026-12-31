"""HarmonyMobileJevAgent facade coordinating Perception, Cognition, Execution, and Reporting."""

from __future__ import annotations

import inspect
import os
import tempfile
import time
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
from ..cognition.jev_client import JevClient
from ..cognition.llm_client import LLMClient, LLMDecision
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
from ..core.models import AgentAction, NormalizedScreen, RunResult, StepTrace, UIElement
from ..execution.drivers.base import HarmonyDriver
from ..execution.executor import ActionExecutor
from ..execution.guard import parse_danger_keywords
from ..perception.ui_normalizer import DEFAULT_MAX_ELEMENTS, normalize_harmony_layout
from .agent_helpers import (
    call_jev_with_retry,
    compact_recent_actions_for_jev,
    decide_with_llm,
    encode_shot_for_jev,
    env_flag as _env_flag,
    env_float as _env_float,
    env_int as _env_int,
    execute_and_record_step,
    unchanged_screen_warning,
)
from .audit_runner import find_privacy_buttons, run_security_audit_loop
from .jev_loop import run_jev_loop
from .manager_loop import run_manager_loop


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
        brain: str = "jev",  # "jev" | "llm" | "hybrid"
        hybrid_conf_threshold: float = 0.35,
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
        jev_min_confidence: float = 0.0,
        checklist_mode: bool | None = None,
        speculative_mode: bool | None = None,
        speculative_max_steps: int | None = None,
        danger_keywords: str | tuple[str, ...] | None = None,
        danger_policy: str | None = None,
        jev_single_choice: bool | None = None,
        capture_inspector: bool = False,
        stop_event: Any | None = None,
    ) -> None:
        if brain not in {"jev", "llm", "hybrid"}:
            raise ValueError(f"Unsupported brain mode: {brain}")
        if brain in {"jev", "hybrid"} and jev_client is None:
            raise ValueError(f"`jev_client` is required for brain='{brain}'")
        if brain in {"llm", "hybrid"} and llm_client is None:
            raise ValueError(f"`llm_client` is required for brain='{brain}'")

        from ..execution.drivers.mock_driver import MockHarmonyDriver

        is_mock_driver = isinstance(driver, MockHarmonyDriver)
        self.driver = driver
        self.jev = jev_client
        self.llm = llm_client
        self.brain = brain
        self.hybrid_conf_threshold = hybrid_conf_threshold
        self.max_steps = max_steps
        self.step_delay_sec = step_delay_sec
        self.jev_images = jev_images
        self.capture_screenshots = capture_screenshots or jev_images
        self.allow_ondemand_screenshots = bool(allow_ondemand_screenshots)
        self.capture_inspector = bool(capture_inspector) or _env_flag("HMJEV_WEB_INSPECTOR")
        self.stop_event = stop_event
        self._step_inspector_buf: dict[str, Any] = {}
        self.trace_dir = trace_dir
        self.noul_threshold = noul_threshold
        self.on_event = on_event
        self.auto_launch_app = (not is_mock_driver) if auto_launch_app is None else auto_launch_app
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
        self.jev_min_confidence = (
            float(jev_min_confidence)
            if jev_min_confidence and jev_min_confidence > 0
            else _env_float("HMJEV_JEV_MIN_CONF", 0.0, lo=0.0, hi=0.99)
        )
        self.checklist_mode = (
            _env_flag("HMJEV_CHECKLIST_MODE") if checklist_mode is None else bool(checklist_mode)
        )
        self.speculative_mode = (
            _env_flag("HMJEV_SPECULATIVE") if speculative_mode is None else bool(speculative_mode)
        )
        self.speculative_max_steps = (
            max(1, min(int(speculative_max_steps), 6))
            if speculative_max_steps is not None
            else _env_int("HMJEV_SPECULATIVE_MAX_STEPS", 3, lo=1, hi=6)
        )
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
        raw_policy = danger_policy if danger_policy is not None else (os.getenv("HMJEV_DANGER_POLICY") or "block")
        resolved_policy = str(raw_policy or "block").strip().lower()
        self.danger_policy = resolved_policy if resolved_policy in DANGER_POLICIES else "block"
        self.jev_mismatch_fallback = _env_flag("HMJEV_JEV_MISMATCH_FALLBACK")
        self.jev_reuse = _env_flag("HMJEV_JEV_REUSE")
        self.jev_single_choice = (
            _env_flag("HMJEV_JEV_SINGLE_CHOICE")
            if jev_single_choice is None
            else bool(jev_single_choice)
        )
        self.jev_ranking_cache = (
            _env_flag("HMJEV_JEV_RANKING_CACHE") or self.jev_mismatch_fallback or self.jev_reuse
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
            if self.brain == "jev" or self.llm is None:
                return run_jev_loop(
                    self,
                    goal=goal,
                    start_bundle=start_bundle,
                    wait_sec=wait_sec,
                    initial_memory=initial_memory,
                    session_summary=session_summary,
                )
            return run_manager_loop(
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
        *,
        focus: str | None = None,
        time_budget_sec: float | None = None,
        scenario: str = "general",
        scenario_prompt: str | None = None,
    ) -> RunResult:
        try:
            return run_security_audit_loop(
                self,
                bundle_name=bundle_name,
                ability_name=ability_name,
                focus=focus,
                time_budget_sec=time_budget_sec,
                scenario=scenario,
                scenario_prompt=scenario_prompt,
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

    def _observe_timed(self) -> tuple[NormalizedScreen, float, float, float]:
        t0 = time.perf_counter()
        observe_fn = getattr(self.driver, "observe_snapshot", None)
        if callable(observe_fn):
            fg_bundle, fg_ability, raw_layout = observe_fn()
        else:
            fg_bundle, fg_ability = self.driver.get_foreground_app()
            raw_layout = self.driver.dump_layout()
        t1 = time.perf_counter()
        norm_max_elements = max(
            DEFAULT_MAX_ELEMENTS, resolve_jev_max_candidates(), resolve_jev_max_elements()
        )
        screen = normalize_harmony_layout(
            raw_layout,
            foreground_bundle=fg_bundle,
            foreground_ability=fg_ability,
            max_elements=norm_max_elements,
        )
        if self.capture_inspector:
            from ..web.som_data import build_step_inspector_base

            self._step_inspector_buf = build_step_inspector_base(screen)
        t2 = time.perf_counter()
        return screen, (t2 - t0) * 1000.0, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

    def _observe(self) -> tuple[NormalizedScreen, float]:
        screen, total_ms, _dump_ms, _normalize_ms = self._observe_timed()
        return screen, total_ms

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
        self, action: AgentAction, screen: NormalizedScreen, *, decide_ms: float = 0.0
    ) -> tuple[bool, float, str | None]:
        return self.executor.execute(
            action,
            screen,
            active_goal_wait_sec=self._active_goal_wait_sec,
            decide_ms=decide_ms,
            installed_apps=getattr(self, "_installed_apps", None),
        )

    def _execute_and_record_step(self, **kwargs: Any) -> StepTrace:
        return execute_and_record_step(self, **kwargs)

    # ------------------------------------------------------------------
    # Thin Delegating Methods
    # ------------------------------------------------------------------
    def _encode_shot_for_jev(self, shot_path: str | None) -> list[str] | None:
        return encode_shot_for_jev(self.jev_images, shot_path)

    def _call_jev(
        self, state_payload: str | dict[str, Any], questions: dict[str, dict[str, Any]], shot_path: str | None
    ) -> Any:
        return call_jev_with_retry(self, state_payload, questions, shot_path)

    def _decide_with_llm(self, **kwargs: Any) -> tuple[AgentAction, LLMDecision]:
        return decide_with_llm(self, **kwargs)

    @staticmethod
    def _unchanged_screen_warning(steps: list[StepTrace], screen: NormalizedScreen) -> str | None:
        return unchanged_screen_warning(steps, screen)

    @staticmethod
    def _compact_recent_actions_for_jev(
        steps: list[StepTrace], limit: int = 2, *, current_fingerprint: str = "",
        current_element_count: int | None = None, current_bundle: str = "",
    ) -> list[dict[str, Any]]:
        return compact_recent_actions_for_jev(
            steps, limit=limit, current_fingerprint=current_fingerprint,
            current_element_count=current_element_count, current_bundle=current_bundle,
        )

    @staticmethod
    def _extract_input_text_from_goal(goal: str) -> str | None:
        return extract_input_text_from_goal(goal)

    @classmethod
    def _extract_target_app_names(cls, goal: str) -> list[str]:
        return extract_target_app_names(goal)

    @classmethod
    def _extract_target_app_name(cls, goal: str) -> str | None:
        return extract_target_app_name(goal)

    def _resolve_target_app_bundle(self, app_query: str, installed_apps: list[str]) -> str | None:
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
        state_payload: str | dict[str, Any], questions: dict[str, dict[str, Any]]
    ) -> tuple[str | dict[str, Any], dict[str, dict[str, Any]]]:
        return shrink_for_token_budget(state_payload, questions)

    def _find_privacy_buttons(self, screen: NormalizedScreen) -> tuple[bool, UIElement | None, UIElement | None]:
        return find_privacy_buttons(screen)
