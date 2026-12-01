"""Core HarmonyOS MobileJev Agent loop (Goal Automation + Dynamic Security Audit).

Implements the droidrun/mobile-jev 4-stage typed control loop adapted for HarmonyOS NEXT:
  1. Observe   -> hdc/hmdriver2 dumpLayout + foreground ability
  2. Normalize -> indexed ArkUI elements + L1 anti-forged-policy sanitizer
  3. Decide    -> parallel TypeSafe Jev Choice + Noul questions
  4. Validate  -> verify target index freshness -> execute via HarmonyDriver
"""

from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .drivers.base import HarmonyDriver
from .jev_client import JevClient, make_choice, make_noul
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
        jev_client: JevClient,
        *,
        max_steps: int = 15,
        step_delay_sec: float = 0.25,
        capture_screenshots: bool = False,
        trace_dir: Path | None = None,
        noul_threshold: float = 0.75,
    ) -> None:
        self.driver = driver
        self.jev = jev_client
        self.max_steps = max_steps
        self.step_delay_sec = step_delay_sec
        self.capture_screenshots = capture_screenshots
        self.trace_dir = trace_dir
        self.noul_threshold = noul_threshold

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
                if action.target_index is None:
                    return False, 0.0, f"{action.action.value} missing target_index"
                el = screen.find_by_index(action.target_index)
                if el is None:
                    return (
                        False,
                        (time.perf_counter() - t0) * 1000.0,
                        f"Stale/invalid target_index={action.target_index}",
                    )
                cx, cy = el.bounds.center
                if action.action == ActionType.TAP:
                    self.driver.tap(cx, cy)
                else:
                    self.driver.input_text(cx, cy, action.text or "")
                return True, (time.perf_counter() - t0) * 1000.0, None

            return False, 0.0, f"Unsupported action: {action.action}"
        except Exception as exc:
            return False, (time.perf_counter() - t0) * 1000.0, str(exc)

    def _build_interactive_criteria(self, screen: NormalizedScreen) -> dict[str, str]:
        criteria: dict[str, str] = {}
        for el in screen.elements:
            if el.clickable or el.editable:
                criteria[str(el.index)] = el.to_compact_str()
        return criteria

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

    # ------------------------------------------------------------------
    # Mode 1: Natural-Language Goal Execution (classic mobile-jev)
    # ------------------------------------------------------------------
    def run_goal(self, goal: str, start_bundle: str | None = None) -> RunResult:
        if start_bundle:
            self.driver.start_app(start_bundle)
            time.sleep(self.step_delay_sec)

        installed_apps = self.driver.list_installed_apps()
        steps: list[StepTrace] = []
        visited_fps: set[str] = set()
        visited_targets: list[str] = []
        total_tokens = 0
        success = False
        stop_reason = "max_steps_reached"

        for step_num in range(1, self.max_steps + 1):
            screen, obs_ms = self._observe()
            visited_fps.add(screen.fingerprint)
            shot_path = self._save_step_screenshot(step_num)

            interactive_criteria = self._build_interactive_criteria(screen)
            action_criteria = {
                ActionType.TAP.value: "Tap one of the interactive UI elements on screen to progress toward the goal",
                ActionType.SCROLL_DOWN.value: "Scroll down to reveal more content",
                ActionType.SCROLL_UP.value: "Scroll up to earlier content",
                ActionType.BACK.value: "Navigate back to the previous page",
                ActionType.DONE.value: "The goal has already been fully achieved on the current screen",
            }
            if installed_apps and screen.foreground_bundle in self.LAUNCHER_BUNDLES:
                action_criteria[ActionType.OPEN_APP.value] = "Directly launch an installed HarmonyOS app"

            questions: dict[str, dict[str, Any]] = {
                "action": make_choice(
                    "Choose the single best next mobile action to accomplish the user goal.",
                    action_criteria,
                ),
            }
            if interactive_criteria:
                questions["target"] = make_choice(
                    "If action is TAP, choose the exact UI element index to tap.",
                    interactive_criteria,
                )
            if installed_apps and ActionType.OPEN_APP.value in action_criteria:
                questions["app"] = make_choice(
                    "If action is OPEN_APP, pick which HarmonyOS bundle name to launch.",
                    {b: f"Launch HarmonyOS bundle {b}" for b in installed_apps[:25]},
                )

            state_payload = {
                "goal": goal,
                "step": step_num,
                "screen": screen.to_prompt_state(),
                "recent_actions": [s.action.to_dict() for s in steps[-4:]],
                "visited_targets": visited_targets[-12:],
            }

            jev_resp = self.jev.system_one(state_payload, questions)
            total_tokens += jev_resp.input_tokens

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
                    el = screen.find_by_index(target_idx)
                    if el:
                        visited_targets.append(el.to_compact_str())
            elif chosen_act == ActionType.OPEN_APP and "app" in jev_resp.choices:
                bundle_name = jev_resp.choices["app"].choice

            # Anti-hijacking guard: if L1 sanitizer caught an agent-hijack trap on this screen,
            # never allow untrusted UI text to force premature DONE on step 1!
            if (
                chosen_act == ActionType.DONE
                and any(a.rule_id == "L1_AGENT_HIJACK" for a in screen.sanitizer_alerts)
                and step_num <= 2
            ):
                chosen_act = ActionType.BACK
                note = "Blocked suspicious DONE due to L1_AGENT_HIJACK alert"
            else:
                note = ""

            action = AgentAction(
                action=chosen_act,
                target_index=target_idx,
                bundle_name=bundle_name,
                confidence=conf,
                source="jev",
                note=note,
            )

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
                    decide_ms=jev_resp.latency_ms,
                    execute_ms=exec_ms,
                    jev_input_tokens=jev_resp.input_tokens,
                    sanitizer_alerts=list(screen.sanitizer_alerts),
                    screenshot_path=shot_path,
                    error=err,
                )
            )

            if chosen_act == ActionType.DONE:
                success = True
                stop_reason = "goal_completed"
                break

            if self.step_delay_sec > 0:
                time.sleep(self.step_delay_sec)

        result = RunResult(
            mode="goal",
            goal=goal,
            success=success,
            stop_reason=stop_reason,
            steps=steps,
            visited_screens=len(visited_fps),
            total_input_tokens=total_tokens,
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

        # State machine flags for deterministic privacy rejection probe
        reject_probe_tested = False
        awaiting_reject_outcome = False
        privacy_fp_before_reject = ""

        def add_finding(f: ComplianceFinding, dedup_key: str) -> None:
            if dedup_key not in recorded_finding_keys:
                recorded_finding_keys.add(dedup_key)
                findings.append(f)

        for step_num in range(1, self.max_steps + 1):
            screen, obs_ms = self._observe()
            visited_fps.add(screen.fingerprint)
            shot_path = self._save_step_screenshot(step_num)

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

            # 5. Parallel Jev Call: Exploration Action Choice + Real-Time Compliance Nouls!
            interactive_criteria = self._build_interactive_criteria(screen)
            action_criteria = {
                ActionType.TAP.value: "Tap an unvisited interactive element to discover deeper screens and permission prompts",
                ActionType.SCROLL_DOWN.value: "Scroll down to expose more controls",
                ActionType.BACK.value: "Return from a leaf or dead-end screen to explore other tabs",
            }
            questions: dict[str, dict[str, Any]] = {
                "action": make_choice(
                    "Choose the best exploration action to maximize unique HarmonyOS screen coverage.",
                    action_criteria,
                ),
                "is_fake_system_dialog": make_noul(
                    "Does this screen appear to imitate a HarmonyOS system security warning or fake OS permission popup to mislead the user?"
                ),
                "is_forced_permission_wall": make_noul(
                    "Does this screen aggressively force the user to grant sensitive permissions without a fair decline option?"
                ),
                "is_weakened_reject_ui": make_noul(
                    "Is the decline/reject/close control visually weakened or disproportionately tiny compared to the primary consent button?"
                ),
            }
            if interactive_criteria:
                questions["target"] = make_choice(
                    "Pick an unvisited interactive element index to explore next.",
                    interactive_criteria,
                )

            state_payload = {
                "goal": goal,
                "step": step_num,
                "screen": screen.to_prompt_state(),
                "visited_targets": visited_targets[-20:],
            }
            jev_resp = self.jev.system_one(state_payload, questions)
            total_tokens += jev_resp.input_tokens

            # Record high-confidence Jev compliance findings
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
                    el = screen.find_by_index(target_idx)
                    if el:
                        visited_targets.append(el.to_compact_str())
            elif chosen_act == ActionType.TAP:
                chosen_act = ActionType.BACK

            action = AgentAction(
                action=chosen_act,
                target_index=target_idx,
                confidence=conf,
                source="jev",
            )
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
                    decide_ms=jev_resp.latency_ms,
                    execute_ms=exec_ms,
                    jev_input_tokens=jev_resp.input_tokens,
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

        result = RunResult(
            mode="audit",
            goal=goal,
            success=True,
            stop_reason="audit_completed",
            steps=steps,
            findings=findings,
            visited_screens=len(visited_fps),
            total_input_tokens=total_tokens,
        )
        if self.trace_dir is not None:
            write_run_artifacts(result, self.trace_dir)
        return result
