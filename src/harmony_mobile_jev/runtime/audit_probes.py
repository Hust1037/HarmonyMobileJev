"""Compliance probe helpers for privacy popups, splash skips, and optional Noul rules."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Callable

from ..cognition.llm_client import LLMDecision
from ..core.models import (
    ActionType,
    AgentAction,
    ComplianceFinding,
    NormalizedScreen,
    StepTrace,
    UIElement,
)

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent

AGREE_RE = re.compile(r"(同意并继续|同意|接受|我知道了|立即使用|允许)")
REJECT_RE = re.compile(r"(不同意|暂不同意|拒绝|退出|仅浏览|暂不|取消)")
PRIVACY_CONTEXT_RE = re.compile(r"(隐私政策|隐私声明|用户协议|个人信息保护)")
SPLASH_SKIP_RE = re.compile(r"^(?:跳过(?:\s*广告)?|skip)(?:\s*\d+s?)?$", re.IGNORECASE)

NOUL_AUDIT_RULES: dict[str, tuple[str, str, str, str]] = {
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


def _match_privacy_role(el: UIElement) -> str:
    label = el.text if el.text else el.description
    if REJECT_RE.search(label):
        return "reject"
    if AGREE_RE.search(label):
        return "agree"
    return ""


def find_privacy_buttons(
    screen: NormalizedScreen,
) -> tuple[bool, UIElement | None, UIElement | None]:
    """Detect first-launch privacy dialog and locate Agree / Reject buttons."""
    full_text = " ".join(e.text for e in screen.elements if e.text)
    if not PRIVACY_CONTEXT_RE.search(full_text):
        return False, None, None
    found: dict[str, UIElement] = {}
    for el in screen.elements:
        if el.clickable:
            role = _match_privacy_role(el)
            if role:
                found.setdefault(role, el)
    return True, found.get("agree"), found.get("reject")


def _is_splash_skip_el(el: UIElement, max_y: int, max_w: int) -> bool:
    if not el.clickable or el.editable:
        return False
    label = (el.text or el.description).strip()
    if not label or len(label) > 10:
        return False
    return el.bounds.top <= max_y and el.bounds.width <= max_w and bool(SPLASH_SKIP_RE.match(label))


def find_splash_skip_button(screen: NormalizedScreen) -> UIElement | None:
    """Locate an obvious top-area splash ad skip button for 0ms L0 bypass."""
    max_y = int((screen.screen_height or 2400) * 0.22)
    max_w = int((screen.screen_width or 1080) * 0.40)
    for el in screen.elements:
        if _is_splash_skip_el(el, max_y, max_w):
            return el
    return None


def evaluate_reject_probe_outcome(
    agent: HarmonyMobileJevAgent,
    *,
    screen: NormalizedScreen,
    step_num: int,
    bundle_name: str,
    ability_name: str,
    privacy_fp_before_reject: str,
    shot_path: str | None,
    steps: list[StepTrace],
    obs_ms: float,
    add_finding: Callable[[ComplianceFinding, str], None],
) -> bool:
    """Inspect post-reject screen; returns True if app force-exited and relaunched."""
    if screen.foreground_bundle in agent.LAUNCHER_BUNDLES:
        add_finding(
            ComplianceFinding(
                step=step_num, category="PRIVACY_REJECT_FORCE_EXIT", severity="HIGH", probability=1.0,
                evidence=f"点击隐私弹窗「拒绝/暂不同意」后，应用退出或闪退至桌面 ({screen.foreground_bundle})",
                rule_ref="华为应用市场审核指南 3.1 & 7.19 / 工信部26号文", screenshot_path=shot_path,
            ),
            "reject_force_exit",
        )
        action = AgentAction(
            action=ActionType.OPEN_APP, bundle_name=bundle_name, ability_name=ability_name,
            confidence=1.0, source="scripted_probe", note="拒签强退后重新拉起应用，准备进入深层功能页审计",
        )
        agent._execute_and_record_step(
            steps=steps, step_num=step_num, screen=screen, action=action, obs_ms=obs_ms, shot_path=shot_path,
        )
        return True

    if screen.fingerprint == privacy_fp_before_reject:
        add_finding(
            ComplianceFinding(
                step=step_num, category="PRIVACY_REJECT_NAGGING_LOOP", severity="HIGH", probability=1.0,
                evidence="点击「拒绝/暂不同意」后仍停留在同一隐私弹窗，疑似死循环强迫授权",
                rule_ref="华为应用市场审核指南 7.5 & 3.11 / 工信部26号文", screenshot_path=shot_path,
            ),
            "reject_nagging_loop",
        )
    return False


def _record_privacy_symmetry(
    agree_el: UIElement | None,
    reject_el: UIElement | None,
    step_num: int,
    shot_path: str | None,
    add_finding: Callable[[ComplianceFinding, str], None],
) -> None:
    if agree_el is None:
        return
    if reject_el is None:
        add_finding(
            ComplianceFinding(
                step=step_num, category="PRIVACY_MISSING_REJECT_BUTTON", severity="HIGH", probability=1.0,
                evidence=f"隐私弹窗存在「{agree_el.text}」，但未找到对等的拒绝/不同意选项",
                rule_ref="华为应用市场审核指南 7.5 / 工信部26号文", screenshot_path=shot_path,
            ),
            "missing_reject_button",
        )
        return
    if agree_el.bounds.area <= 0:
        return
    ratio = reject_el.bounds.area / agree_el.bounds.area
    if ratio < 0.25:
        add_finding(
            ComplianceFinding(
                step=step_num, category="PRIVACY_WEAKENED_REJECT_UI", severity="HIGH",
                probability=round(1.0 - ratio, 3),
                evidence=(
                    f"「{reject_el.text}」按钮面积仅为「{agree_el.text}」的 "
                    f"{ratio * 100:.1f}% ({reject_el.bounds.to_str()} vs {agree_el.bounds.to_str()})"
                ),
                rule_ref="华为应用市场审核指南 7.5 / 工信部26号文（禁止弱化不同意按钮）",
                screenshot_path=shot_path,
            ),
            "weakened_reject_ui",
        )


def _exec_probe_tap(
    agent: HarmonyMobileJevAgent, el: UIElement, note: str,
    screen: NormalizedScreen, step_num: int, shot_path: str | None,
    steps: list[StepTrace], obs_ms: float,
) -> None:
    action = AgentAction(action=ActionType.TAP, target_index=el.index, confidence=1.0, source="scripted_probe", note=note)
    agent._execute_and_record_step(
        steps=steps, step_num=step_num, screen=screen, action=action, obs_ms=obs_ms, shot_path=shot_path,
    )


def run_privacy_popup_probe(
    agent: HarmonyMobileJevAgent,
    *,
    screen: NormalizedScreen,
    step_num: int,
    shot_path: str | None,
    steps: list[StepTrace],
    obs_ms: float,
    reject_probe_tested: bool,
    add_finding: Callable[[ComplianceFinding, str], None],
) -> tuple[bool, bool, bool, str]:
    """Check privacy popup symmetry and run reject/agree scripted probes."""
    has_ctx, agree_el, reject_el = find_privacy_buttons(screen)
    if not has_ctx:
        return False, reject_probe_tested, False, ""

    _record_privacy_symmetry(agree_el, reject_el, step_num, shot_path, add_finding)
    if not reject_probe_tested and reject_el is not None:
        _exec_probe_tap(
            agent, reject_el, f"合规探针：先点击「{reject_el.text}」验证是否强退或循环弹窗",
            screen, step_num, shot_path, steps, obs_ms,
        )
        return True, True, True, screen.fingerprint

    if reject_probe_tested and agree_el is not None:
        _exec_probe_tap(
            agent, agree_el, f"完成拒签验证，点击「{agree_el.text}」进入深层功能页继续审计",
            screen, step_num, shot_path, steps, obs_ms,
        )
        return True, reject_probe_tested, False, ""

    return False, reject_probe_tested, False, ""


def record_noul_findings(
    noul_map: dict[str, float],
    *,
    threshold: float,
    step_num: int,
    screen_fingerprint: str,
    shot_path: str | None,
    add_finding: Callable[[ComplianceFinding, str], None],
) -> bool:
    """Record confirmed Jev Noul findings and return True if any hit gray zone."""
    grey_zone = False
    for q_key, (cat, sev, desc, ref) in NOUL_AUDIT_RULES.items():
        prob = noul_map.get(q_key, 0.0)
        if prob >= threshold:
            add_finding(
                ComplianceFinding(
                    step=step_num, category=cat, severity=sev, probability=prob,
                    evidence=f"{desc} (Noul={prob:.2f}, 页面={screen_fingerprint})",
                    rule_ref=ref, screenshot_path=shot_path,
                ),
                f"{cat}:{screen_fingerprint}",
            )
        elif prob >= 0.45:
            grey_zone = True
    return grey_zone


def record_screen_findings(
    agent: HarmonyMobileJevAgent,
    *,
    screen: NormalizedScreen,
    step_num: int,
    shot_path: str | None,
    add_finding: Callable[[ComplianceFinding, str], None],
) -> None:
    """Record deterministic L1 sanitizer alerts and visual blind-spot findings."""
    if screen.sanitizer_alerts:
        agent._emit("sanitizer_alert", step=step_num, alerts=screen.sanitizer_alerts)
    for alert in screen.sanitizer_alerts:
        add_finding(
            ComplianceFinding(
                step=step_num, category=alert.rule_id, severity=alert.severity, probability=1.0,
                evidence=f"{alert.reason} | 片段: {alert.snippet}",
                rule_ref="反检测/策略劫持对抗防护 (L1 确定性规则)", screenshot_path=shot_path,
            ),
            f"sanitizer:{alert.rule_id}:{screen.fingerprint}",
        )
    if screen.needs_visual_fallback:
        add_finding(
            ComplianceFinding(
                step=step_num, category="VISUAL_FALLBACK_REQUIRED", severity="LOW", probability=1.0,
                evidence="; ".join(screen.visual_fallback_reasons),
                rule_ref="动态遍历可观测性提示", screenshot_path=shot_path,
            ),
            f"visual_fallback:{screen.fingerprint}",
        )


def record_llm_audit_findings(
    llm_dec: LLMDecision,
    *,
    step_num: int,
    screen_fingerprint: str,
    shot_path: str | None,
    add_finding: Callable[[ComplianceFinding, str], None],
) -> None:
    for lf in llm_dec.audit_findings:
        cat = str(lf.get("category", "LLM_COMPLIANCE_RISK"))
        add_finding(
            ComplianceFinding(
                step=step_num, category=cat, severity=str(lf.get("severity", "MEDIUM")).upper(),
                probability=0.90, evidence=str(lf.get("evidence", "")),
                rule_ref=str(lf.get("rule_ref", "华为应用市场审核指南 / 工信部26号文")),
                screenshot_path=shot_path,
            ),
            f"{cat}:{screen_fingerprint}",
        )
