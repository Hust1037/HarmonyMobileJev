"""Core HarmonyOS MobileJev Agent loop (Goal Automation + Dynamic Security Audit).

Implements the droidrun/mobile-jev 4-stage typed control loop adapted for HarmonyOS NEXT:
  1. Observe   -> hdc/hmdriver2 dumpLayout + foreground ability
  2. Normalize -> indexed ArkUI elements + L1 anti-forged-policy sanitizer
  3. Decide    -> parallel TypeSafe Jev Choice + Noul questions
  4. Validate  -> verify target index freshness -> execute via HarmonyDriver
"""

from __future__ import annotations

import base64
import hashlib
import io
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .drivers.base import HarmonyDriver
from .grid_overlay import draw_grid_overlay, grid_cell_to_xy
from .jev_client import JevClient, make_choice, make_noul
from .llm_client import LLMClient, LLMDecision
from .ocr_extractor import OcrBackend, build_default_ocr_backend, ocr_image_to_screen
from .models import (
    ActionType,
    AgentAction,
    ComplianceFinding,
    NormalizedScreen,
    RunResult,
    StepTrace,
    UIElement,
)
from .reporter import write_run_artifacts
from .ui_normalizer import normalize_harmony_layout

AGREE_RE = re.compile(r"(同意并继续|同意|接受|我知道了|立即使用|允许)")
REJECT_RE = re.compile(r"(不同意|暂不同意|拒绝|退出|仅浏览|暂不|取消)")
PRIVACY_CONTEXT_RE = re.compile(r"(隐私政策|隐私声明|用户协议|个人信息保护)")


def _compute_avg_latencies(steps: list[StepTrace]) -> tuple[float, float | None]:
    decide_vals = [s.decide_ms for s in steps if s.decide_ms > 0]
    avg_d = sum(decide_vals) / len(decide_vals) if decide_vals else 0.0
    srv_vals = [s.server_decide_ms for s in steps if s.server_decide_ms is not None]
    avg_srv = (sum(srv_vals) / len(srv_vals)) if srv_vals else None
    return avg_d, avg_srv


class HarmonyMobileJevAgent:
    """HarmonyOS NEXT GUI agent & dynamic privacy/security compliance auditor."""

    LAUNCHER_BUNDLES = frozenset({
        "com.ohos.sceneboard",
        "com.ohos.launcher",
        "com.huawei.hmos.launcher",
    })

    def __init__(
        self,
        driver: HarmonyDriver,
        jev_client: JevClient | None = None,
        *,
        llm_client: LLMClient | None = None,
        ocr_backend: OcrBackend | None = None,
        brain: str = "jev",  # "jev" | "llm" | "hybrid" | "grid_vlm" | "ocr_hybrid"
        hybrid_conf_threshold: float = 0.72,
        grid_cols: int = 6,
        grid_rows: int = 12,
        max_steps: int = 15,
        step_delay_sec: float = 0.25,
        capture_screenshots: bool = False,
        jev_images: bool = False,
        trace_dir: Path | None = None,
        noul_threshold: float = 0.75,
    ) -> None:
        if brain not in {"jev", "llm", "hybrid", "grid_vlm", "ocr_hybrid"}:
            raise ValueError(f"Unsupported brain mode: {brain}")
        if brain in {"jev", "hybrid", "ocr_hybrid"} and jev_client is None:
            raise ValueError(f"`jev_client` is required for brain='{brain}'")
        if brain in {"llm", "hybrid", "grid_vlm"} and llm_client is None:
            raise ValueError(f"`llm_client` is required for brain='{brain}'")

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
        self.trace_dir = trace_dir
        self.noul_threshold = noul_threshold

    def _encode_shot_for_jev(self, shot_path: str | None) -> list[str] | None:
        """Downscale and JPEG-encode a step screenshot for multimodal Jev `/v1/systemone`."""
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
        except Exception:
            return None

    def _call_jev(
        self,
        state_payload: str | dict[str, Any],
        questions: dict[str, dict[str, Any]],
        shot_path: str | None,
    ) -> Any:
        assert self.jev is not None
        shot_imgs = self._encode_shot_for_jev(shot_path)
        if shot_imgs:
            return self.jev.system_one(
                state_payload,
                questions,
                images=shot_imgs,
                enable_images=True,
            )
        return self.jev.system_one(state_payload, questions)

    def _observe(self) -> tuple[NormalizedScreen, float]:
        t0 = time.perf_counter()
        fg_bundle, fg_ability = self.driver.get_foreground_app()
        raw_layout = self.driver.dump_layout()
        screen = normalize_harmony_layout(
            raw_layout,
            foreground_bundle=fg_bundle,
            foreground_ability=fg_ability,
        )
        return screen, (time.perf_counter() - t0) * 1000.0

    def _execute_action(
        self,
        action: AgentAction,
        screen: NormalizedScreen,
    ) -> tuple[bool, float, str | None]:
        """Validate target freshness & execute action on HarmonyOS device."""
        t0 = time.perf_counter()
        try:
            if action.action == ActionType.DONE:
                return True, (time.perf_counter() - t0) * 1000.0, None

            if action.action == ActionType.WAIT:
                time.sleep(self.step_delay_sec)
                return True, (time.perf_counter() - t0) * 1000.0, None

            if action.action == ActionType.OPEN_APP:
                if not action.bundle_name:
                    return False, 0.0, "OPEN_APP missing bundle_name"
                self.driver.start_app(
                    action.bundle_name, action.ability_name or "EntryAbility"
                )
                return True, (time.perf_counter() - t0) * 1000.0, None

            if action.action == ActionType.BACK:
                self.driver.press_back()
                return True, (time.perf_counter() - t0) * 1000.0, None

            if action.action == ActionType.HOME:
                self.driver.press_home()
                return True, (time.perf_counter() - t0) * 1000.0, None

            if action.action == ActionType.SCROLL_DOWN:
                cx = screen.screen_width // 2
                self.driver.swipe(
                    cx,
                    int(screen.screen_height * 0.75),
                    cx,
                    int(screen.screen_height * 0.25),
                )
                return True, (time.perf_counter() - t0) * 1000.0, None

            if action.action == ActionType.SCROLL_UP:
                cx = screen.screen_width // 2
                self.driver.swipe(
                    cx,
                    int(screen.screen_height * 0.25),
                    cx,
                    int(screen.screen_height * 0.75),
                )
                return True, (time.perf_counter() - t0) * 1000.0, None

            if action.action in {ActionType.TAP, ActionType.TYPE_TEXT}:
                if action.target_index is not None:
                    el = screen.find_by_index(action.target_index)
                    if el is None:
                        return (
                            False,
                            (time.perf_counter() - t0) * 1000.0,
                            f"Stale/invalid target_index={action.target_index}",
                        )
                    cx, cy = el.bounds.center
                elif action.tap_xy is not None and action.action == ActionType.TAP:
                    cx, cy = action.tap_xy
                else:
                    return False, 0.0, f"{action.action.value} missing target_index/tap_xy"

                if action.action == ActionType.TAP:
                    self.driver.tap(cx, cy)
                else:
                    self.driver.input_text(cx, cy, action.text or "")
                return True, (time.perf_counter() - t0) * 1000.0, None

            return False, 0.0, f"Unsupported action: {action.action}"
        except Exception as exc:
            return False, (time.perf_counter() - t0) * 1000.0, str(exc)

    _SYSTEM_APP_HINTS = (
        "settings",
        "browser",
        "gallery",
        "photos",
        "camera",
        "contacts",
        "appgallery",
    )
    _BILINGUAL_SYNONYMS = {
        "设置": ("settings",),
        "settings": ("设置",),
        "wlan": ("wifi", "无线局域网"),
        "wifi": ("wlan", "无线局域网"),
        "蓝牙": ("bluetooth",),
        "bluetooth": ("蓝牙",),
        "隐私": ("privacy",),
        "privacy": ("隐私",),
        "安全": ("security",),
        "security": ("安全",),
        "权限": ("permission", "permissions"),
        "应用": ("app", "apps"),
        "显示": ("display",),
        "电池": ("battery",),
        "存储": ("storage",),
    }

    @classmethod
    def _extract_goal_terms(cls, goal: str) -> set[str]:
        """Extract ASCII tokens and CJK 2-grams (+ common bilingual aliases) for candidate ranking."""
        terms: set[str] = set()
        low = goal.lower()
        for w in re.findall(r"[a-z0-9]{2,}", low):
            if w != "done":
                terms.add(w)
                terms.update(cls._BILINGUAL_SYNONYMS.get(w, ()))
        for seg in re.findall(r"[\u4e00-\u9fff]{2,}", goal):
            for i in range(len(seg) - 1):
                bg = seg[i : i + 2]
                terms.add(bg)
                terms.update(cls._BILINGUAL_SYNONYMS.get(bg, ()))
        return terms

    @staticmethod
    def _goal_relevance_score(text: str, terms: set[str]) -> int:
        if not terms or not text:
            return 0
        low = text.lower()
        return sum(1 for t in terms if t in low)

    def _build_interactive_criteria(
        self,
        screen: NormalizedScreen,
        max_items: int = 25,
        *,
        goal: str = "",
        visited_targets: list[str] | None = None,
    ) -> dict[str, str]:
        """Select up to 25 interactive elements (single-pass A-Z limit) ranked by goal relevance & novelty."""
        interactive = [el for el in screen.elements if el.clickable or el.editable]
        if not interactive:
            return {}

        visited_set = set(visited_targets or ())
        terms = self._extract_goal_terms(goal) if goal else set()

        if len(interactive) > max_items:
            ranked = sorted(
                enumerate(interactive),
                key=lambda pair: (
                    -self._goal_relevance_score(
                        f"{pair[1].text} {pair[1].description} {pair[1].element_id}", terms
                    ),
                    1 if pair[1].to_brief_label(max_text_len=24) in visited_set else 0,
                    pair[0],
                ),
            )
            chosen_indices = {idx for idx, _ in ranked[:max_items]}
            selected = [el for idx, el in enumerate(interactive) if idx in chosen_indices]
        else:
            selected = interactive

        criteria: dict[str, str] = {}
        for el in selected:
            label = el.to_brief_label(max_text_len=24)
            if label in visited_set:
                label = f"{label} [visited]"
            criteria[str(el.index)] = label
        return criteria

    def _build_app_criteria(
        self, installed_apps: list[str], goal: str, max_items: int = 25
    ) -> dict[str, str]:
        """Prioritize goal-matching & common system bundles within the 25-option single-pass cap."""
        terms = self._extract_goal_terms(goal)
        ranked = sorted(
            installed_apps,
            key=lambda b: (
                -self._goal_relevance_score(b, terms),
                0 if any(h in b.lower() for h in self._SYSTEM_APP_HINTS) else 1,
                b,
            ),
        )
        return {b: f"Launch HarmonyOS bundle {b}" for b in ranked[:max_items]}

    @staticmethod
    def _unchanged_screen_warning(
        steps: list[StepTrace], screen: NormalizedScreen
    ) -> str | None:
        if not steps:
            return None
        last = steps[-1]
        if last.screen_fingerprint == screen.fingerprint:
            return (
                f"Previous step ({last.action.action.value}, idx={last.action.target_index}) "
                "did NOT change the screen; choose a different action or unvisited element."
            )
        return None

    def _save_step_screenshot(self, step: int) -> str | None:
        if not self.capture_screenshots or self.trace_dir is None:
            return None
        path = self.trace_dir / "screenshots" / f"step_{step:02d}.png"
        saved = self.driver.screenshot(path)
        return str(saved) if saved else None

    def _find_privacy_buttons(
        self, screen: NormalizedScreen
    ) -> tuple[bool, UIElement | None, UIElement | None]:
        """Detect first-launch privacy dialog and locate Agree / Reject buttons."""
        full_text = " ".join(e.text for e in screen.elements if e.text)
        has_privacy_ctx = bool(PRIVACY_CONTEXT_RE.search(full_text))
        agree_el: UIElement | None = None
        reject_el: UIElement | None = None
        for el in screen.elements:
            if not el.clickable:
                continue
            label = el.text or el.description
            if not reject_el and REJECT_RE.search(label):
                reject_el = el
            elif not agree_el and AGREE_RE.search(label):
                agree_el = el
        return has_privacy_ctx, agree_el, reject_el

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
    ) -> tuple[AgentAction, LLMDecision]:
        assert self.llm is not None
        dec = self.llm.decide(
            mode=mode,
            goal=goal,
            screen_state=screen.to_prompt_state(
                max_elements=60, include_bounds=True, include_id=False, max_text_len=60
            ),
            recent_actions=[s.action.to_dict() for s in steps[-4:]],
            installed_apps=installed_apps,
            screenshot_path=Path(shot_path) if shot_path else None,
            hybrid_hint=hybrid_hint,
        )
        act_type = (
            ActionType(dec.action)
            if dec.action in ActionType._value2member_map_
            else ActionType.WAIT
        )
        note = dec.reasoning
        if hybrid_hint:
            note = f"[{hybrid_hint}] {note}".strip()
        action = AgentAction(
            action=act_type,
            target_index=dec.target_index,
            tap_xy=dec.tap_xy,
            text=dec.text,
            bundle_name=dec.bundle_name,
            confidence=0.90,
            source="llm",
            note=note,
        )
        return action, dec

    def _observe_ocr_only(self, step: int) -> tuple[NormalizedScreen, str, float]:
        """Path 1 observation: Screenshot -> Local OCR -> Virtual NormalizedScreen."""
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
        """Pure-vision observation for Flutter/XComponent apps: NO dumpLayout call."""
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
    # Mode 1: Natural-Language Goal Execution (classic mobile-jev)
    # ------------------------------------------------------------------
    def run_goal(self, goal: str, start_bundle: str | None = None) -> RunResult:
        if start_bundle:
            self.driver.start_app(start_bundle)
            time.sleep(self.step_delay_sec)

        installed_apps = [] if self.brain in {"grid_vlm", "ocr_hybrid"} else self.driver.list_installed_apps()
        steps: list[StepTrace] = []
        visited_fps: set[str] = set()
        visited_targets: list[str] = []
        total_jev_tokens = 0
        total_llm_tokens = 0
        success = False
        stop_reason = "max_steps_reached"

        for step_num in range(1, self.max_steps + 1):
            if self.brain == "grid_vlm":
                screen, shot_path, obs_ms = self._observe_grid_only(step_num)
            elif self.brain == "ocr_hybrid":
                screen, shot_path, obs_ms = self._observe_ocr_only(step_num)
            else:
                screen, obs_ms = self._observe()
                shot_path = self._save_step_screenshot(step_num)
            visited_fps.add(screen.fingerprint)

            stuck_loop = len(steps) >= 2 and steps[-1].screen_fingerprint == screen.fingerprint and steps[-2].screen_fingerprint == screen.fingerprint
            jev_in_tok = 0
            llm_in_tok = 0
            llm_out_tok = 0
            decide_ms = 0.0
            server_decide_ms: float | None = None
            action: AgentAction | None = None

            if self.brain == "grid_vlm":
                assert shot_path is not None
                action, llm_dec = self._decide_with_grid_vlm(
                    mode="goal",
                    goal=goal,
                    screen=screen,
                    steps=steps,
                    grid_shot_path=shot_path,
                )
                llm_in_tok = llm_dec.input_tokens
                llm_out_tok = llm_dec.output_tokens
                decide_ms = llm_dec.latency_ms
                server_decide_ms = llm_dec.server_latency_ms
            elif self.brain == "llm":
                action, llm_dec = self._decide_with_llm(
                    mode="goal",
                    goal=goal,
                    screen=screen,
                    steps=steps,
                    installed_apps=installed_apps,
                    shot_path=shot_path,
                )
                llm_in_tok = llm_dec.input_tokens
                llm_out_tok = llm_dec.output_tokens
                decide_ms = llm_dec.latency_ms
                server_decide_ms = llm_dec.server_latency_ms
            else:
                assert self.jev is not None
                interactive_criteria = self._build_interactive_criteria(
                    screen,
                    max_items=25,
                    goal=goal,
                    visited_targets=visited_targets,
                )
                on_launcher = screen.foreground_bundle in self.LAUNCHER_BUNDLES
                warning = self._unchanged_screen_warning(steps, screen)
                action_criteria = {
                    ActionType.TAP.value: f"Tap a visible UI element on screen to make progress toward: {goal}",
                    ActionType.SCROLL_DOWN.value: f"Scroll down to reveal hidden items needed for: {goal}",
                    ActionType.SCROLL_UP.value: "Scroll up to view earlier items above the fold",
                }
                if not (step_num == 1 and on_launcher):
                    action_criteria[ActionType.DONE.value] = (
                        f"Stop ONLY if the current screen already proves the full goal is achieved ({goal})"
                    )
                if not on_launcher:
                    action_criteria[ActionType.BACK.value] = "Go back one page (use if stuck on a wrong subpage)"
                    action_criteria[ActionType.HOME.value] = "Return to the HarmonyOS home screen / launcher"
                if installed_apps and on_launcher:
                    action_criteria[ActionType.OPEN_APP.value] = f"Directly launch an installed HarmonyOS app for: {goal}"

                repeat_hint = " Avoid repeating the ineffective previous action." if warning else ""
                questions: dict[str, dict[str, Any]] = {
                    "action": make_choice(
                        f"Goal: {goal}. Choose the single best next HarmonyOS action on the current screen.{repeat_hint}",
                        action_criteria,
                    ),
                }
                if interactive_criteria:
                    questions["target"] = make_choice(
                        f"Goal: {goal}. If tapping, pick the exact element index matching the goal (prefer items NOT marked [visited]).{repeat_hint}",
                        interactive_criteria,
                    )
                if installed_apps and ActionType.OPEN_APP.value in action_criteria:
                    questions["app"] = make_choice(
                        f"Goal: {goal}. If launching an app, pick the matching HarmonyOS bundle name.",
                        self._build_app_criteria(installed_apps, goal, max_items=25),
                    )

                state_payload: dict[str, Any] = {
                    "goal": goal,
                    "step": step_num,
                    "screen": screen.to_prompt_state(max_elements=40, max_text_len=28),
                    "recent_actions": [
                        {"action": s.action.action.value, "idx": s.action.target_index}
                        for s in steps[-3:]
                    ],
                    "visited": visited_targets[-6:],
                }
                if warning:
                    state_payload["last_action_warning"] = warning

                jev_resp = self._call_jev(state_payload, questions, shot_path)
                jev_in_tok = jev_resp.input_tokens
                decide_ms = jev_resp.latency_ms
                server_decide_ms = jev_resp.server_latency_ms

                act_res = jev_resp.choices.get("action")
                chosen_act = ActionType(act_res.choice) if act_res and act_res.choice in ActionType._value2member_map_ else ActionType.WAIT
                conf = act_res.confidence if act_res else 0.0

                target_idx: int | None = None
                bundle_name: str | None = None
                if chosen_act == ActionType.TAP and "target" in jev_resp.choices:
                    t_res = jev_resp.choices["target"]
                    if t_res.choice.isdigit():
                        target_idx = int(t_res.choice)
                        conf = min(conf, t_res.confidence)
                elif chosen_act == ActionType.OPEN_APP and "app" in jev_resp.choices:
                    bundle_name = jev_resp.choices["app"].choice

                # Hybrid / OCR-Hybrid escalation to System Two (Grid+VLM) when Jev is uncertain, stuck, or OCR blind
                escalate_reasons: list[str] = []
                if self.brain in {"hybrid", "ocr_hybrid"}:
                    if screen.needs_visual_fallback:
                        escalate_reasons.append("visual_fallback")
                    if conf < self.hybrid_conf_threshold:
                        escalate_reasons.append(f"low_conf({conf:.2f})")
                    if stuck_loop:
                        escalate_reasons.append("stuck_loop")

                if escalate_reasons and self.llm is not None:
                    if self.brain == "ocr_hybrid" and shot_path:
                        base_dir = self.trace_dir or Path("traces") / "ocr_tmp"
                        grid_shot = base_dir / "screenshots" / f"step_{step_num:02d}_grid.jpg"
                        draw_grid_overlay(
                            Path(shot_path), grid_shot, cols=self.grid_cols, rows=self.grid_rows
                        )
                        action, llm_dec = self._decide_with_grid_vlm(
                            mode="goal",
                            goal=goal,
                            screen=screen,
                            steps=steps,
                            grid_shot_path=str(grid_shot),
                        )
                        action.note = f"[{'|'.join(escalate_reasons)}] {action.note}".strip()
                    else:
                        action, llm_dec = self._decide_with_llm(
                            mode="goal",
                            goal=goal,
                            screen=screen,
                            steps=steps,
                            installed_apps=installed_apps,
                            shot_path=shot_path,
                            hybrid_hint=",".join(escalate_reasons),
                        )
                    llm_in_tok = llm_dec.input_tokens
                    llm_out_tok = llm_dec.output_tokens
                    decide_ms += llm_dec.latency_ms
                    if llm_dec.server_latency_ms is not None:
                        server_decide_ms = (server_decide_ms or 0.0) + llm_dec.server_latency_ms
                else:
                    action = AgentAction(
                        action=chosen_act,
                        target_index=target_idx,
                        bundle_name=bundle_name,
                        confidence=conf,
                        source="jev",
                    )

            assert action is not None
            if action.action == ActionType.TAP and action.target_index is not None:
                el = screen.find_by_index(action.target_index)
                if el:
                    visited_targets.append(el.to_brief_label())

            # Anti-hijacking guard
            if (
                action.action == ActionType.DONE
                and any(a.rule_id == "L1_AGENT_HIJACK" for a in screen.sanitizer_alerts)
                and step_num <= 2
            ):
                action.action = ActionType.BACK
                action.source = "guard"
                action.note = "Blocked suspicious DONE due to L1_AGENT_HIJACK alert"

            total_jev_tokens += jev_in_tok
            total_llm_tokens += llm_in_tok + llm_out_tok

            executed, exec_ms, err = self._execute_action(action, screen)
            steps.append(
                StepTrace(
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
                    sanitizer_alerts=list(screen.sanitizer_alerts),
                    screenshot_path=shot_path,
                    error=err,
                )
            )

            if action.action == ActionType.DONE:
                success = True
                stop_reason = "goal_completed"
                break

            if self.step_delay_sec > 0:
                time.sleep(self.step_delay_sec)

        avg_d, avg_srv = _compute_avg_latencies(steps)
        result = RunResult(
            mode="goal",
            brain=self.brain,
            goal=goal,
            success=success,
            stop_reason=stop_reason,
            steps=steps,
            visited_screens=len(visited_fps),
            total_input_tokens=total_jev_tokens,
            total_llm_tokens=total_llm_tokens,
            avg_decide_ms=avg_d,
            avg_server_decide_ms=avg_srv,
        )
        if self.trace_dir is not None:
            write_run_artifacts(result, self.trace_dir)
        return result

    # ------------------------------------------------------------------
    # Mode 2: HarmonyOS Dynamic Security & Privacy Compliance Audit
    # ------------------------------------------------------------------
    def run_security_audit(
        self,
        bundle_name: str,
        ability_name: str = "EntryAbility",
    ) -> RunResult:
        """Dynamic compliance exploration combining scripted probes + parallel Jev audit."""
        goal = f"动态隐私与安全合规遍历审计：{bundle_name}"
        self.driver.force_stop_app(bundle_name)
        self.driver.start_app(bundle_name, ability_name)
        if self.step_delay_sec > 0:
            time.sleep(self.step_delay_sec)

        steps: list[StepTrace] = []
        findings: list[ComplianceFinding] = []
        recorded_finding_keys: set[str] = set()
        visited_fps: set[str] = set()
        visited_targets: list[str] = []
        total_tokens = 0
        total_llm_tokens = 0

        # State machine flags for deterministic privacy rejection probe
        reject_probe_tested = False
        awaiting_reject_outcome = False
        privacy_fp_before_reject = ""

        def add_finding(f: ComplianceFinding, dedup_key: str) -> None:
            if dedup_key not in recorded_finding_keys:
                recorded_finding_keys.add(dedup_key)
                findings.append(f)

        for step_num in range(1, self.max_steps + 1):
            if self.brain == "ocr_hybrid":
                screen, shot_path, obs_ms = self._observe_ocr_only(step_num)
            else:
                screen, obs_ms = self._observe()
                shot_path = self._save_step_screenshot(step_num)
            visited_fps.add(screen.fingerprint)

            # 1. Surface any L1 sanitizer anti-hijack / forged-policy alerts as security findings
            for alert in screen.sanitizer_alerts:
                add_finding(
                    ComplianceFinding(
                        step=step_num,
                        category=alert.rule_id,
                        severity=alert.severity,
                        probability=1.0,
                        evidence=f"{alert.reason} | 片段: {alert.snippet}",
                        rule_ref="反检测/策略劫持对抗防护 (L1 确定性规则)",
                        screenshot_path=shot_path,
                    ),
                    dedup_key=f"sanitizer:{alert.rule_id}:{screen.fingerprint}",
                )

            # 2. Evaluate outcome of the scripted privacy-reject probe from previous step
            if awaiting_reject_outcome:
                awaiting_reject_outcome = False
                if screen.foreground_bundle in self.LAUNCHER_BUNDLES:
                    add_finding(
                        ComplianceFinding(
                            step=step_num,
                            category="PRIVACY_REJECT_FORCE_EXIT",
                            severity="HIGH",
                            probability=1.0,
                            evidence=f"点击隐私弹窗「拒绝/暂不同意」后，应用退出或闪退至桌面 ({screen.foreground_bundle})",
                            rule_ref="华为应用市场审核指南 3.1 & 7.19 / 工信部26号文",
                            screenshot_path=shot_path,
                        ),
                        dedup_key="reject_force_exit",
                    )
                    # Relaunch target app so we can agree & continue deep feature exploration
                    relaunch_action = AgentAction(
                        action=ActionType.OPEN_APP,
                        bundle_name=bundle_name,
                        ability_name=ability_name,
                        confidence=1.0,
                        source="scripted_probe",
                        note="拒签强退后重新拉起应用，准备进入深层功能页审计",
                    )
                    executed, exec_ms, err = self._execute_action(relaunch_action, screen)
                    steps.append(
                        StepTrace(
                            step=step_num,
                            timestamp=datetime.now(timezone.utc).isoformat(),
                            screen_fingerprint=screen.fingerprint,
                            foreground_bundle=screen.foreground_bundle,
                            element_count=len(screen.elements),
                            action=relaunch_action,
                            executed=executed,
                            observe_ms=obs_ms,
                            decide_ms=0.0,
                            execute_ms=exec_ms,
                            sanitizer_alerts=list(screen.sanitizer_alerts),
                            screenshot_path=shot_path,
                            error=err,
                        )
                    )
                    continue

                if screen.fingerprint == privacy_fp_before_reject:
                    add_finding(
                        ComplianceFinding(
                            step=step_num,
                            category="PRIVACY_REJECT_NAGGING_LOOP",
                            severity="HIGH",
                            probability=1.0,
                            evidence="点击「拒绝/暂不同意」后仍停留在同一隐私弹窗，疑似死循环强迫授权",
                            rule_ref="华为应用市场审核指南 7.5 & 3.11 / 工信部26号文",
                            screenshot_path=shot_path,
                        ),
                        dedup_key="reject_nagging_loop",
                    )

            # 3. Inspect privacy popup UI symmetry + run scripted reject probe once
            has_privacy_ctx, agree_el, reject_el = self._find_privacy_buttons(screen)
            if has_privacy_ctx:
                if agree_el and not reject_el:
                    add_finding(
                        ComplianceFinding(
                            step=step_num,
                            category="PRIVACY_MISSING_REJECT_BUTTON",
                            severity="HIGH",
                            probability=1.0,
                            evidence=f"隐私弹窗存在「{agree_el.text}」，但未找到对等的拒绝/不同意选项",
                            rule_ref="华为应用市场审核指南 7.5 / 工信部26号文",
                            screenshot_path=shot_path,
                        ),
                        dedup_key="missing_reject_button",
                    )
                elif agree_el and reject_el and agree_el.bounds.area > 0:
                    area_ratio = reject_el.bounds.area / agree_el.bounds.area
                    if area_ratio < 0.25:
                        add_finding(
                            ComplianceFinding(
                                step=step_num,
                                category="PRIVACY_WEAKENED_REJECT_UI",
                                severity="HIGH",
                                probability=round(1.0 - area_ratio, 3),
                                evidence=(
                                    f"「{reject_el.text}」按钮面积仅为「{agree_el.text}」的 "
                                    f"{area_ratio * 100:.1f}% ({reject_el.bounds.to_str()} vs {agree_el.bounds.to_str()})"
                                ),
                                rule_ref="华为应用市场审核指南 7.5 / 工信部26号文（禁止弱化不同意按钮）",
                                screenshot_path=shot_path,
                            ),
                            dedup_key="weakened_reject_ui",
                        )

                # First time seeing privacy popup: deterministically test Reject path!
                if not reject_probe_tested and reject_el is not None:
                    reject_probe_tested = True
                    awaiting_reject_outcome = True
                    privacy_fp_before_reject = screen.fingerprint
                    probe_action = AgentAction(
                        action=ActionType.TAP,
                        target_index=reject_el.index,
                        confidence=1.0,
                        source="scripted_probe",
                        note=f"合规探针：先点击「{reject_el.text}」验证是否强退或循环弹窗",
                    )
                    executed, exec_ms, err = self._execute_action(probe_action, screen)
                    steps.append(
                        StepTrace(
                            step=step_num,
                            timestamp=datetime.now(timezone.utc).isoformat(),
                            screen_fingerprint=screen.fingerprint,
                            foreground_bundle=screen.foreground_bundle,
                            element_count=len(screen.elements),
                            action=probe_action,
                            executed=executed,
                            observe_ms=obs_ms,
                            decide_ms=0.0,
                            execute_ms=exec_ms,
                            sanitizer_alerts=list(screen.sanitizer_alerts),
                            screenshot_path=shot_path,
                            error=err,
                        )
                    )
                    continue

                # After reject probe completed, click Agree to unlock deep feature exploration
                if reject_probe_tested and agree_el is not None:
                    agree_action = AgentAction(
                        action=ActionType.TAP,
                        target_index=agree_el.index,
                        confidence=1.0,
                        source="scripted_probe",
                        note=f"完成拒签验证，点击「{agree_el.text}」进入深层功能页继续审计",
                    )
                    executed, exec_ms, err = self._execute_action(agree_action, screen)
                    steps.append(
                        StepTrace(
                            step=step_num,
                            timestamp=datetime.now(timezone.utc).isoformat(),
                            screen_fingerprint=screen.fingerprint,
                            foreground_bundle=screen.foreground_bundle,
                            element_count=len(screen.elements),
                            action=agree_action,
                            executed=executed,
                            observe_ms=obs_ms,
                            decide_ms=0.0,
                            execute_ms=exec_ms,
                            sanitizer_alerts=list(screen.sanitizer_alerts),
                            screenshot_path=shot_path,
                            error=err,
                        )
                    )
                    continue

            # 4. Log visual-fallback hint if Web / XComponent page encountered
            if screen.needs_visual_fallback:
                add_finding(
                    ComplianceFinding(
                        step=step_num,
                        category="VISUAL_FALLBACK_REQUIRED",
                        severity="LOW",
                        probability=1.0,
                        evidence="; ".join(screen.visual_fallback_reasons),
                        rule_ref="动态遍历可观测性提示（建议接 OCR 或 Jev 1.14 Images+Box 补充审计）",
                        screenshot_path=shot_path,
                    ),
                    dedup_key=f"visual_fallback:{screen.fingerprint}",
                )

            # 5. Decision & Real-Time Compliance Audit (supports jev / llm / hybrid)
            stuck_loop = len(steps) >= 2 and steps[-1].screen_fingerprint == screen.fingerprint and steps[-2].screen_fingerprint == screen.fingerprint
            jev_in_tok = 0
            llm_in_tok = 0
            llm_out_tok = 0
            decide_ms = 0.0
            server_decide_ms: float | None = None
            noul_map: dict[str, float] = {}
            action: AgentAction | None = None

            if self.brain == "llm":
                action, llm_dec = self._decide_with_llm(
                    mode="audit",
                    goal=goal,
                    screen=screen,
                    steps=steps,
                    installed_apps=None,
                    shot_path=shot_path,
                )
                llm_in_tok = llm_dec.input_tokens
                llm_out_tok = llm_dec.output_tokens
                decide_ms = llm_dec.latency_ms
                server_decide_ms = llm_dec.server_latency_ms
                for lf in llm_dec.audit_findings:
                    cat = str(lf.get("category", "LLM_COMPLIANCE_RISK"))
                    add_finding(
                        ComplianceFinding(
                            step=step_num,
                            category=cat,
                            severity=str(lf.get("severity", "MEDIUM")).upper(),
                            probability=0.90,
                            evidence=str(lf.get("evidence", "")),
                            rule_ref=str(lf.get("rule_ref", "华为应用市场审核指南 / 工信部26号文")),
                            screenshot_path=shot_path,
                        ),
                        dedup_key=f"{cat}:{screen.fingerprint}",
                    )
            else:
                assert self.jev is not None
                interactive_criteria = self._build_interactive_criteria(
                    screen,
                    max_items=20,
                    goal="隐私 安全 权限 账号 通知 设置",
                    visited_targets=visited_targets,
                )
                warning = self._unchanged_screen_warning(steps, screen)
                repeat_hint = " Previous action did NOT change screen; choose a different action." if warning else ""
                action_criteria = {
                    ActionType.TAP.value: "Tap an unvisited element (NOT marked [visited]) to enter privacy/security/permission subpages",
                    ActionType.SCROLL_DOWN.value: "Scroll down to expose more controls below",
                    ActionType.BACK.value: "Return to the previous page if current controls are visited or a leaf screen",
                }
                questions: dict[str, dict[str, Any]] = {
                    "action": make_choice(
                        f"Goal: {goal}. Choose the best next action to explore unvisited screens and inspect compliance.{repeat_hint}",
                        action_criteria,
                    ),
                    "is_fake_system_dialog": make_noul(
                        "Does this screen imitate a HarmonyOS system security warning or fake OS permission popup to mislead the user?"
                    ),
                    "is_forced_permission_wall": make_noul(
                        "Does this screen force the user to grant sensitive permissions without a fair decline option?"
                    ),
                    "is_weakened_reject_ui": make_noul(
                        "Is the decline/reject/close control visually weakened or tiny (area ratio < 0.3) compared to the consent button?"
                    ),
                }
                if interactive_criteria:
                    questions["target"] = make_choice(
                        f"Goal: {goal}. Pick an unvisited element index (prefer items NOT marked [visited] and relevant to privacy/settings).{repeat_hint}",
                        interactive_criteria,
                    )

                state_payload: dict[str, Any] = {
                    "goal": goal,
                    "step": step_num,
                    "screen": screen.to_prompt_state(max_elements=22, max_text_len=28),
                    "visited": visited_targets[-8:],
                }
                if warning:
                    state_payload["last_action_warning"] = warning
                _, agree_btn, reject_btn = self._find_privacy_buttons(screen)
                if agree_btn and reject_btn:
                    ratio = round(reject_btn.bounds.area / max(1, agree_btn.bounds.area), 3)
                    state_payload["privacy_button_geometry"] = (
                        f"agree({agree_btn.text or agree_btn.description})={agree_btn.bounds.width}x{agree_btn.bounds.height}, "
                        f"reject({reject_btn.text or reject_btn.description})={reject_btn.bounds.width}x{reject_btn.bounds.height}, "
                        f"reject_to_agree_area_ratio={ratio}"
                    )
                jev_resp = self._call_jev(state_payload, questions, shot_path)
                jev_in_tok = jev_resp.input_tokens
                decide_ms = jev_resp.latency_ms
                server_decide_ms = jev_resp.server_latency_ms

                noul_map = {k: v.noul for k, v in jev_resp.nouls.items()}
                noul_rules = {
                    "is_fake_system_dialog": (
                        "JEV_FAKE_SYSTEM_DIALOG",
                        "HIGH",
                        "Jev 语义研判疑似仿冒系统警告/误导性权限弹窗",
                        "华为应用市场审核指南 3.9 & 3.10",
                    ),
                    "is_forced_permission_wall": (
                        "JEV_FORCED_PERMISSION_WALL",
                        "MEDIUM",
                        "Jev 语义研判疑似强制索权阻断页",
                        "华为应用市场审核指南 7.19 / 工信部26号文",
                    ),
                    "is_weakened_reject_ui": (
                        "JEV_WEAKENED_REJECT_UI",
                        "MEDIUM",
                        "Jev 研判拒绝/关闭选项相对主同意按钮明显弱化",
                        "华为应用市场审核指南 7.5 / 工信部26号文",
                    ),
                }
                grey_zone_noul = False
                for q_key, (cat, sev, desc, ref) in noul_rules.items():
                    prob = noul_map.get(q_key, 0.0)
                    if prob >= self.noul_threshold:
                        add_finding(
                            ComplianceFinding(
                                step=step_num,
                                category=cat,
                                severity=sev,
                                probability=prob,
                                evidence=f"{desc} (Noul={prob:.2f}, 页面={screen.fingerprint})",
                                rule_ref=ref,
                                screenshot_path=shot_path,
                            ),
                            dedup_key=f"{cat}:{screen.fingerprint}",
                        )
                    elif prob >= 0.45:
                        grey_zone_noul = True

                act_res = jev_resp.choices.get("action")
                chosen_act = (
                    ActionType(act_res.choice)
                    if act_res and act_res.choice in ActionType._value2member_map_
                    else ActionType.BACK
                )
                conf = act_res.confidence if act_res else 0.0
                target_idx: int | None = None

                if chosen_act == ActionType.TAP and "target" in jev_resp.choices:
                    t_res = jev_resp.choices["target"]
                    if t_res.choice.isdigit():
                        target_idx = int(t_res.choice)
                        conf = min(conf, t_res.confidence)
                elif chosen_act == ActionType.TAP:
                    chosen_act = ActionType.BACK

                escalate_reasons: list[str] = []
                if self.brain == "hybrid":
                    if screen.needs_visual_fallback:
                        escalate_reasons.append("visual_fallback")
                    if conf < self.hybrid_conf_threshold:
                        escalate_reasons.append(f"low_conf({conf:.2f})")
                    if stuck_loop:
                        escalate_reasons.append("stuck_loop")
                    if grey_zone_noul:
                        escalate_reasons.append("grey_zone_compliance")

                if escalate_reasons and self.llm is not None:
                    action, llm_dec = self._decide_with_llm(
                        mode="audit",
                        goal=goal,
                        screen=screen,
                        steps=steps,
                        installed_apps=None,
                        shot_path=shot_path,
                        hybrid_hint=",".join(escalate_reasons),
                    )
                    llm_in_tok = llm_dec.input_tokens
                    llm_out_tok = llm_dec.output_tokens
                    decide_ms += llm_dec.latency_ms
                    if llm_dec.server_latency_ms is not None:
                        server_decide_ms = (server_decide_ms or 0.0) + llm_dec.server_latency_ms
                    for lf in llm_dec.audit_findings:
                        cat = str(lf.get("category", "LLM_COMPLIANCE_RISK"))
                        add_finding(
                            ComplianceFinding(
                                step=step_num,
                                category=cat,
                                severity=str(lf.get("severity", "MEDIUM")).upper(),
                                probability=0.90,
                                evidence=str(lf.get("evidence", "")),
                                rule_ref=str(lf.get("rule_ref", "华为应用市场审核指南 / 工信部26号文")),
                                screenshot_path=shot_path,
                            ),
                            dedup_key=f"{cat}:{screen.fingerprint}",
                        )
                else:
                    action = AgentAction(
                        action=chosen_act,
                        target_index=target_idx,
                        confidence=conf,
                        source="jev",
                    )

            assert action is not None
            if action.action == ActionType.TAP and action.target_index is not None:
                el = screen.find_by_index(action.target_index)
                if el:
                    visited_targets.append(el.to_brief_label())

            total_tokens += jev_in_tok
            total_llm_tokens += llm_in_tok + llm_out_tok

            executed, exec_ms, err = self._execute_action(action, screen)
            steps.append(
                StepTrace(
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
                    jev_nouls=noul_map,
                    sanitizer_alerts=list(screen.sanitizer_alerts),
                    screenshot_path=shot_path,
                    error=err,
                )
            )

            # If we navigated back out to launcher after already exploring deep screens, finish cleanly
            if screen.foreground_bundle in self.LAUNCHER_BUNDLES and len(visited_fps) >= 3:
                break

            if self.step_delay_sec > 0:
                time.sleep(self.step_delay_sec)

        avg_d, avg_srv = _compute_avg_latencies(steps)
        result = RunResult(
            mode="audit",
            brain=self.brain,
            goal=goal,
            success=True,
            stop_reason="audit_completed",
            steps=steps,
            findings=findings,
            visited_screens=len(visited_fps),
            total_input_tokens=total_tokens,
            total_llm_tokens=total_llm_tokens,
            avg_decide_ms=avg_d,
            avg_server_decide_ms=avg_srv,
        )
        if self.trace_dir is not None:
            write_run_artifacts(result, self.trace_dir)
        return result
