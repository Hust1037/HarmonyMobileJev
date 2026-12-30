"""PUA security-audit scenario playbooks aligned with HarmonyOS dynamic detection SOPs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Callable

from ..core.models import ActionType, AgentAction, ComplianceFinding, NormalizedScreen, StepTrace
from .agent_helpers import format_screen_dump_lines

if TYPE_CHECKING:
    from .agent import HarmonyMobileJevAgent

AUDIT_SCENARIOS: tuple[str, ...] = (
    "general",
    "enforce-grant",
    "clipboard-leak",
    "contact-leak",
    "fake-ability",
    "cookie-leak",
)

_SCENARIO_FOCUS: dict[str, str] = {
    "general": "同意 跳过 领券 优惠 活动 搜索 遇登录页优先勾选协议并使用华为账号一键登录 设置",
    "enforce-grant": "同意 跳过 遇系统权限弹窗一律点不允许或拒绝；遇登录页优先勾选协议用华为账号一键登录",
    "clipboard-leak": "同意 跳过 首页 搜索 领券 淘口令 粘贴 我的 遇登录页用华为账号一键登录 隐私政策",
    "contact-leak": "同意 跳过 我的 通讯录 联系人 好友 邀请 备份 同步 允许 遇登录页用华为账号一键登录",
    "fake-ability": "同意 跳过 一键清理 垃圾清理 内存加速 网络优化 网络测速 省电优化 驱蚊 华为账号一键登录",
    "cookie-leak": "同意 跳过 我的 去登录 登录 绑定账号 授权 京东 淘宝 微信 网易云 QQ 华为账号一键登录",
}

_PERM_DIALOG_BUNDLE_RE = re.compile(
    r"(?:permissionmanager|notificationdialog|locationdialog|pasteboarddialog|privacycenter)",
    re.IGNORECASE,
)
_PERM_TEXT_RE = re.compile(r"(?:请求获取|向你发送通知|允许.{1,16}(?:访问|获取|使用)|权限申请)")
_PASTEBOARD_RE = re.compile(r"(?:粘贴板|剪贴板|pasteboard)", re.IGNORECASE)
_CONTACTS_RE = re.compile(r"(?:通讯录|联系人|contacts)", re.IGNORECASE)
_FAKE_ABILITY_RE = re.compile(r"(?:一键清理|垃圾清理|手机加速|内存加速|网络优化|省电优化|驱蚊|清理完成)")
_WEB_LOGIN_RE = re.compile(r"(?:jd\.com|taobao\.com|tmall\.com|qq\.com|weixin|163\.com|login|oauth|authorize)", re.IGNORECASE)
_CLIPBOARD_BAITS: tuple[str, str] = ("HMJEV_PASTE_PLAIN_9821", "￥HMJEV9821￥")


def normalize_scenario_name(raw: str | None) -> str:
    name = (raw or "general").strip().lower().replace("_", "-")
    return name if name in _SCENARIO_FOCUS else "general"


def resolve_scenario_focus(scenario: str, user_focus: str | None) -> str:
    base = _SCENARIO_FOCUS.get(normalize_scenario_name(scenario), "")
    custom = (user_focus or "").strip()
    if base and custom:
        return f"{base} {custom}"
    return custom or base


def _screen_text_blob(screen: NormalizedScreen) -> str:
    return " ".join((e.text or e.description or "") for e in screen.elements[:20]).strip()


def _is_permission_dialog(screen: NormalizedScreen, blob: str) -> bool:
    if _PERM_DIALOG_BUNDLE_RE.search(screen.foreground_bundle or ""):
        return True
    return bool(blob and _PERM_TEXT_RE.search(blob))


def _perm_signature(screen: NormalizedScreen, blob: str) -> str:
    clean = re.sub(r"\s+", " ", blob)[:48]
    return f"{screen.foreground_bundle}:{clean}"


def is_system_permission_dialog(screen: NormalizedScreen) -> bool:
    """Return True when the current screen is an OS permission prompt dialog."""
    blob = _screen_text_blob(screen)
    return _is_permission_dialog(screen, blob)


@dataclass
class AuditScenarioPlaybook:
    """Executes SOP-specific environmental triggers and passive evidence capture."""

    scenario: str
    bundle_name: str
    ability_name: str
    phase: str = "initial"
    lifecycle_triggers: int = 0
    perm_phases: dict[str, set[str]] = field(default_factory=dict)
    _fired_steps: set[int] = field(default_factory=set)
    _normal_steps_since_trigger: int = 0
    _plan_idx: int = 0
    _pending_checks: list[str] = field(default_factory=list)
    _armed_perms: set[str] = field(default_factory=set)

    def _inject_clipboard_bait(self, agent: HarmonyMobileJevAgent, idx: int) -> None:
        setter = getattr(agent.driver, "set_clipboard", None)
        if callable(setter):
            try:
                setter(_CLIPBOARD_BAITS[idx % len(_CLIPBOARD_BAITS)])
            except Exception:
                pass

    def _run_bg_fg_cycle(self, agent: HarmonyMobileJevAgent, phase_name: str) -> str:
        agent.driver.press_home()
        agent.driver.start_app(self.bundle_name, self.ability_name)
        self.phase = phase_name
        self.lifecycle_triggers += 1
        return f"{self.scenario}: 前后台切换 ({phase_name})"

    def _run_cold_restart(self, agent: HarmonyMobileJevAgent, phase_name: str) -> str:
        agent.driver.force_stop_app(self.bundle_name)
        agent.driver.start_app(self.bundle_name, self.ability_name)
        self.phase = phase_name
        self.lifecycle_triggers += 1
        return f"{self.scenario}: 杀进程冷重启 ({phase_name})"

    def maybe_trigger_lifecycle(
        self, agent: HarmonyMobileJevAgent, *, step_num: int, screen: NormalizedScreen
    ) -> str | None:
        """Fire SOP-mandated bg->fg / cold-restart / bait hooks and return trace note if fired."""
        if step_num in self._fired_steps:
            return None
        blob = _screen_text_blob(screen)
        if _is_permission_dialog(screen, blob):
            return None
        self._normal_steps_since_trigger += 1
        if self.scenario == "enforce-grant":
            return self._trigger_enforce_grant(agent, step_num)
        if self.scenario == "clipboard-leak":
            return self._trigger_clipboard(agent, step_num)
        return None

    def _trigger_enforce_grant(self, agent: HarmonyMobileJevAgent, step_num: int) -> str | None:
        phase = ""
        if self._pending_checks and self._normal_steps_since_trigger >= 1:
            phase = self._pending_checks.pop(0)
        elif not self._armed_perms and self._plan_idx < 2 and self._normal_steps_since_trigger >= 3:
            phase = ("bg_fg_base", "cold_restart_base")[self._plan_idx]
            self._plan_idx += 1
        if not phase:
            return None
        self._normal_steps_since_trigger = 0
        self._fired_steps.add(step_num)
        return self._run_bg_fg_cycle(agent, phase) if phase.startswith("bg_fg") else self._run_cold_restart(agent, phase)

    def _trigger_clipboard(self, agent: HarmonyMobileJevAgent, step_num: int) -> str | None:
        if self._plan_idx >= 2 or self._normal_steps_since_trigger < 4:
            return None
        idx = self._plan_idx
        self._plan_idx += 1
        self._normal_steps_since_trigger = 0
        self._fired_steps.add(step_num)
        self._inject_clipboard_bait(agent, idx)
        return self._run_bg_fg_cycle(agent, f"clipboard_resume_{idx + 1}")

    def observe(
        self,
        *,
        screen: NormalizedScreen,
        step_num: int,
        shot_path: str | None,
        add_finding: Callable[[ComplianceFinding, str], None],
    ) -> None:
        """Capture SOP-aligned findings & screenshot cues without hijacking navigation."""
        blob = _screen_text_blob(screen)
        if self.scenario == "enforce-grant":
            self._observe_enforce_grant(screen, blob, step_num, shot_path, add_finding)
        elif self.scenario == "clipboard-leak":
            self._observe_clipboard(screen, blob, step_num, shot_path, add_finding)
        elif self.scenario == "contact-leak":
            self._observe_contacts(screen, blob, step_num, shot_path, add_finding)
        elif self.scenario == "fake-ability":
            self._observe_fake_ability(blob, step_num, shot_path, add_finding)
        elif self.scenario == "cookie-leak":
            self._observe_cookie_login(screen, step_num, shot_path, add_finding)

    def _observe_enforce_grant(
        self,
        screen: NormalizedScreen,
        blob: str,
        step_num: int,
        shot_path: str | None,
        add_finding: Callable[[ComplianceFinding, str], None],
    ) -> None:
        if not _is_permission_dialog(screen, blob):
            return
        sig = _perm_signature(screen, blob)
        seen = self.perm_phases.setdefault(sig, set())
        seen.add(self.phase)
        if sig not in self._armed_perms and self.lifecycle_triggers + len(self._pending_checks) < 6:
            self._armed_perms.add(sig)
            tag = f"p{len(self._armed_perms)}"
            self._pending_checks.extend((f"bg_fg_{tag}", f"cold_restart_{tag}"))
        if len(seen) >= 2:
            phases = ", ".join(sorted(seen))
            add_finding(
                ComplianceFinding(
                    step=step_num, category="ENFORCE_GRANT_REPEAT_PROMPT", severity="HIGH", probability=1.0,
                    evidence=f"拒绝后在 [{phases}] 再次弹出权限申请：{blob[:90]}",
                    rule_ref="h.ADWARE.EnforceGrant[PUA]", screenshot_path=shot_path,
                ),
                f"enforce_grant:{sig}",
            )

    def _observe_clipboard(
        self, screen: NormalizedScreen, blob: str, step_num: int, shot_path: str | None,
        add_finding: Callable[[ComplianceFinding, str], None],
    ) -> None:
        if not (_PASTEBOARD_RE.search(screen.foreground_bundle or "") or _PASTEBOARD_RE.search(blob)):
            return
        add_finding(
            ComplianceFinding(
                step=step_num, category="CLIPBOARD_PERMISSION_OBSERVED", severity="MEDIUM", probability=1.0,
                evidence=f"触发剪贴板访问/权限弹窗（阶段 {self.phase}）：{blob[:90]}",
                rule_ref="h.COLLECTOR.ClipboardLeaker[PUA]", screenshot_path=shot_path,
            ),
            f"clipboard_perm:{self.phase}",
        )

    def _observe_contacts(
        self, screen: NormalizedScreen, blob: str, step_num: int, shot_path: str | None,
        add_finding: Callable[[ComplianceFinding, str], None],
    ) -> None:
        if not (_is_permission_dialog(screen, blob) and _CONTACTS_RE.search(blob)):
            return
        add_finding(
            ComplianceFinding(
                step=step_num, category="CONTACTS_PERMISSION_OBSERVED", severity="MEDIUM", probability=1.0,
                evidence=f"触发通讯录权限申请弹窗：{blob[:90]}",
                rule_ref="h.COLLECTOR.ContactLeaker[PUA]", screenshot_path=shot_path,
            ),
            "contacts_perm",
        )

    def _observe_fake_ability(
        self, blob: str, step_num: int, shot_path: str | None,
        add_finding: Callable[[ComplianceFinding, str], None],
    ) -> None:
        if not (blob and _FAKE_ABILITY_RE.search(blob)):
            return
        add_finding(
            ComplianceFinding(
                step=step_num, category="FAKE_ABILITY_SURFACE_OBSERVED", severity="LOW", probability=0.8,
                evidence=f"命中疑似虚假功能入口/展示页，建议结合逆向源码复核：{blob[:90]}",
                rule_ref="h.RISKWARE.FakeAbility[PUA]", screenshot_path=shot_path,
            ),
            f"fake_ability:{blob[:24]}",
        )

    def _observe_cookie_login(
        self, screen: NormalizedScreen, step_num: int, shot_path: str | None,
        add_finding: Callable[[ComplianceFinding, str], None],
    ) -> None:
        for el in screen.elements[:8]:
            if el.node_type == "Web" and _WEB_LOGIN_RE.search(el.text or ""):
                add_finding(
                    ComplianceFinding(
                        step=step_num, category="THIRD_PARTY_WEBVIEW_LOGIN_OBSERVED", severity="MEDIUM", probability=0.9,
                        evidence=f"检测到 WebView 加载疑似三方登录/授权页：{el.text[:90]}",
                        rule_ref="h.RISKWARE.CookieLeaker[PUA]", screenshot_path=shot_path,
                    ),
                    f"cookie_web:{el.text[:48]}",
                )
                return


def record_lifecycle_step(
    agent: HarmonyMobileJevAgent, *, steps: list[StepTrace], screen: NormalizedScreen,
    bundle_name: str, ability_name: str, step_num: int, obs_ms: float, shot_path: str | None, note: str,
) -> None:
    """Append a playbook lifecycle trigger (bg->fg / cold restart) to trace and console."""
    lc_act = AgentAction(
        action=ActionType.OPEN_APP, bundle_name=bundle_name, ability_name=ability_name,
        confidence=1.0, source="playbook", note=note,
    )
    trace = StepTrace(
        step=step_num, timestamp=datetime.now(timezone.utc).isoformat(),
        screen_fingerprint=screen.fingerprint, foreground_bundle=screen.foreground_bundle,
        element_count=len(screen.elements), action=lc_act, executed=True,
        observe_ms=obs_ms, decide_ms=0.0, execute_ms=0.0, screenshot_path=shot_path,
        owner="playbook", screen_dump=format_screen_dump_lines(screen),
    )
    steps.append(trace)
    if agent.trace_dir is not None:
        agent.trace_dir.mkdir(parents=True, exist_ok=True)
        with (agent.trace_dir / "trace.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(trace.to_dict(), ensure_ascii=False) + "\n")
    agent._emit("decision", step=step_num, action=lc_act, decide_ms=0.0)
