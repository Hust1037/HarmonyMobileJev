"""PUA security-audit scenario playbooks aligned with HarmonyOS dynamic detection SOPs."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..core.config import load_user_config
from ..core.models import ActionType, AgentAction, Bounds, ComplianceFinding, NormalizedScreen, StepTrace
from ..perception.sanitizer import _as_bool, parse_bounds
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

AUDIT_SCENARIO_META: tuple[dict[str, str], ...] = (
    {
        "id": "general",
        "label": "通用合规遍历",
        "description": "默认全流程动态合规触发与功能遍历",
    },
    {
        "id": "enforce-grant",
        "label": "强制索权检测",
        "description": "系统权限弹窗拒权后验证是否闪退/阻断或循环索权",
    },
    {
        "id": "clipboard-leak",
        "label": "剪贴板泄露检测",
        "description": "备忘录诱饵注入后触发搜索/口令读取剪贴板行为",
    },
    {
        "id": "contact-leak",
        "label": "通讯录泄露检测",
        "description": "触发好友/邀请/备份/同步等通讯录敏感访问",
    },
    {
        "id": "fake-ability",
        "label": "虚假功能检测",
        "description": "触发清理/加速/优化/驱蚊等疑似虚假能力路径",
    },
    {
        "id": "cookie-leak",
        "label": "Cookie/三方登录检测",
        "description": "触发微信/QQ/淘宝/京东等三方授权与账号绑定流程",
    },
)

_SCENARIO_FOCUS: dict[str, str] = {
    "general": "同意 跳过 遇三方跳转授权或广告弹窗点关闭/取消(✕) 领券 优惠 活动 搜索 遇登录页优先勾选协议并使用华为账号一键登录 设置",
    "enforce-grant": "同意 跳过 遇三方跳转授权或广告弹窗点关闭/取消(✕) 遇系统权限弹窗一律拒绝或选不允许（若不允许已选中则直接点确定/确认）；遇登录页优先勾选协议用华为账号一键登录",
    "clipboard-leak": (
        "同意 跳过 遇三方跳转授权或广告弹窗点关闭/取消(✕) 首页 优先点击搜索输入框 严禁点击相机或扫码或拍立淘图标 "
        "领券 淘口令 粘贴 我的 遇登录页用华为账号一键登录 隐私政策 "
        "观察到剪贴板诱饵被粘贴后记录证据并立即DONE"
    ),
    "contact-leak": "同意 跳过 遇三方跳转授权或广告弹窗点关闭/取消(✕) 我的 通讯录 联系人 好友 邀请 备份 同步 允许 遇登录页用华为账号一键登录",
    "fake-ability": "同意 跳过 遇三方跳转授权或广告弹窗点关闭/取消(✕) 一键清理 垃圾清理 内存加速 网络优化 网络测速 省电优化 驱蚊 华为账号一键登录",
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
_NOTEPAD_BUNDLE = "com.huawei.hmos.notepad"
_NOTEPAD_ABILITY = "MainAbility"
_SELECT_ALL_LABELS: tuple[str, ...] = ("全选", "Select all")
_COPY_LABELS: tuple[str, ...] = ("复制", "Copy")
_NOTEPAD_CHROME_TEXTS = frozenset({
    "全部笔记", "笔记", "待办", "搜索", "新建", "备忘录", "取消", "完成",
    "编辑", "删除", "设置", "文件夹", "收藏", "最近删除", "同步", "更多", "返回", "分享",
})
_BAIT_STOPWORDS = frozenset({
    "搜索", "首页", "淘宝", "拼多多", "确定", "取消", "复制", "粘贴",
    "全选", "允许", "拒绝", "同意", "跳过", "登录", "设置", "我的", "搜索输入框",
})
_URL_RE = re.compile(r"https?://[^\s，。,；;]+", re.IGNORECASE)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def normalize_scenario_name(raw: str | None) -> str:
    name = (raw or "general").strip().lower().replace("_", "-")
    return name if name in _SCENARIO_FOCUS else "general"


def get_default_scenario_focus_map() -> dict[str, str]:
    """Return built-in default audit prompt/focus strings keyed by scenario ID."""
    return dict(_SCENARIO_FOCUS)


def load_custom_scenario_prompts(config_path: Path | None = None) -> dict[str, str]:
    """Load user-customized per-scenario audit prompts from env or config.json."""
    raw_map: Any = None
    if config_path is None:
        raw_env = os.getenv("HMJEV_AUDIT_SCENARIO_PROMPTS", "").strip()
        if raw_env:
            try:
                raw_map = json.loads(raw_env)
            except json.JSONDecodeError:
                raw_map = None
    if raw_map is None:
        raw_map = load_user_config(config_path).get("audit_scenario_prompts")
    if not isinstance(raw_map, dict):
        return {}
    cleaned: dict[str, str] = {}
    for raw_k, raw_v in raw_map.items():
        norm_k = str(raw_k or "").strip().lower().replace("_", "-")
        if norm_k not in _SCENARIO_FOCUS:
            continue
        val = str(raw_v or "").strip()
        if val:
            cleaned[norm_k] = val
    return cleaned


def resolve_scenario_focus(
    scenario: str,
    user_focus: str | None,
    *,
    config_path: Path | None = None,
    base_override: str | None = None,
) -> str:
    scen = normalize_scenario_name(scenario)
    override = (base_override or "").strip()
    if override:
        base = override
    else:
        custom_map = load_custom_scenario_prompts(config_path)
        base = custom_map.get(scen) or _SCENARIO_FOCUS.get(scen, "")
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


def _node_attrs(node: dict[str, Any]) -> dict[str, Any]:
    raw = node.get("attributes")
    return raw if isinstance(raw, dict) else {}


def _iter_raw_layout_nodes(
    layout_tree: Any,
) -> Iterator[tuple[Bounds, str, str, str, dict[str, Any]]]:
    """Yield `(bounds, node_type, text, desc, attrs)` for visible nodes in raw or portal layouts."""
    if not isinstance(layout_tree, dict):
        return
    if layout_tree.get("portal") is True and isinstance(layout_tree.get("elements"), list):
        for el in layout_tree["elements"]:
            if not isinstance(el, dict):
                continue
            b = parse_bounds(el.get("bounds"))
            if b is None:
                continue
            ntype = str(el.get("type") or el.get("node_type") or "")
            txt = str(el.get("text") or "").strip()
            desc = str(el.get("description") or "").strip()
            yield b, ntype, txt, desc, el
        return

    def _walk(node: Any) -> Iterator[tuple[Bounds, str, str, str, dict[str, Any]]]:
        if not isinstance(node, dict):
            return
        attrs = _node_attrs(node)
        if not _as_bool(attrs.get("visible"), default=True):
            return
        b = parse_bounds(attrs.get("bounds"))
        if b is not None:
            ntype = str(attrs.get("type") or "")
            txt = str(attrs.get("text") or "").strip()
            desc = str(attrs.get("description") or "").strip()
            yield b, ntype, txt, desc, attrs
        for ch in node.get("children") or []:
            yield from _walk(ch)

    yield from _walk(layout_tree)


def _collect_raw_subtree_text(node: dict[str, Any], limit: int = 8) -> str:
    """Extract concatenated visible text from a raw layout node and its descendants."""
    parts: list[str] = []

    def _walk(cur: Any) -> None:
        if len(parts) >= limit or not isinstance(cur, dict):
            return
        attrs = _node_attrs(cur)
        if not _as_bool(attrs.get("visible"), default=True):
            return
        for key in ("text", "description"):
            val = str(attrs.get(key) or "").strip()
            if val and val not in parts:
                parts.append(val)
                if len(parts) >= limit:
                    return
        for ch in cur.get("children") or []:
            _walk(ch)

    _walk(node)
    return " ".join(parts).strip()


def _infer_raw_screen_size(layout_tree: Any) -> tuple[int, int]:
    if isinstance(layout_tree, dict):
        sw = layout_tree.get("screen_width")
        sh = layout_tree.get("screen_height")
        if isinstance(sw, int) and isinstance(sh, int) and sw > 0 and sh > 0:
            return sw, sh
        attrs = _node_attrs(layout_tree)
        b = parse_bounds(attrs.get("bounds"))
        if b is not None and b.width >= 300 and b.height >= 400:
            return b.right, b.bottom
    max_r, max_b = 0, 0
    for b, _, _, _, _ in _iter_raw_layout_nodes(layout_tree):
        max_r = max(max_r, b.right)
        max_b = max(max_b, b.bottom)
    if max_r >= 300 and max_b >= 400:
        return max_r, max_b
    return 1260, 2720


def _tap_raw_menu_label(driver: Any, labels: tuple[str, ...]) -> bool:
    """Locate a context-menu item by text/description in raw layout JSON and tap it."""
    raw = driver.dump_layout()
    target_lower = tuple(lbl.strip().lower() for lbl in labels if lbl.strip())
    exact_hit: Bounds | None = None
    partial_hit: Bounds | None = None
    for bounds, _ntype, text, desc, _attrs in _iter_raw_layout_nodes(raw):
        candidates = [c.strip().lower() for c in (text, desc) if c and c.strip()]
        if any(c in target_lower for c in candidates):
            exact_hit = bounds
            break
        if partial_hit is None and any(
            len(c) <= 8 and any(t in c for t in target_lower) for c in candidates
        ):
            partial_hit = bounds
    hit = exact_hit or partial_hit
    if hit is None:
        return False
    cx, cy = hit.center
    driver.tap(cx, cy)
    return True


def _extract_dynamic_baits(note_text: str) -> list[str]:
    """Extract distinctive bait tokens (URLs, CJK/alnum tokens, prefix) from arbitrary note content."""
    cleaned = re.sub(r"\s+", " ", (note_text or "").strip())
    if not cleaned:
        return []
    baits: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        t = tok.strip(" \t\r\n，。；;、()（）[]【】\"'")
        if not t or t in _BAIT_STOPWORDS:
            return
        low = t.lower()
        if low in seen:
            return
        is_cjk = bool(_CJK_RE.search(t))
        if (is_cjk and len(t) >= 4) or len(t) >= 5:
            seen.add(low)
            baits.append(t)

    for m in _URL_RE.finditer(note_text):
        _add(m.group(0))
    for line in re.split(r"[\r\n]+", note_text):
        _add(line)
        for tok in re.split(r"[\s，。,；;]+", line):
            _add(tok)
    if len(cleaned) >= 5:
        _add(cleaned[:24])
    return baits


def _find_raw_rich_editor(layout_tree: Any, *, min_height: int = 40) -> tuple[Bounds, str] | None:
    """Find a visible `RichEditor` or `TextArea` node in raw layout and return `(bounds, text)`."""
    if not isinstance(layout_tree, dict):
        return None
    if layout_tree.get("portal") is True and isinstance(layout_tree.get("elements"), list):
        for b, ntype, text, desc, _attrs in _iter_raw_layout_nodes(layout_tree):
            if ntype in {"RichEditor", "TextArea"} and b.height >= min_height:
                return b, (text or desc).strip()
        return None

    best: tuple[Bounds, str] | None = None

    def _walk(node: Any) -> None:
        nonlocal best
        if best is not None or not isinstance(node, dict):
            return
        attrs = _node_attrs(node)
        if not _as_bool(attrs.get("visible"), default=True):
            return
        ntype = str(attrs.get("type") or "")
        b = parse_bounds(attrs.get("bounds"))
        if ntype in {"RichEditor", "TextArea"} and b is not None and b.height >= min_height:
            best = (b, _collect_raw_subtree_text(node))
            return
        for ch in node.get("children") or []:
            _walk(ch)

    _walk(layout_tree)
    return best


def _collect_notepad_list_candidates(
    layout_tree: Any, *, sh: int
) -> list[tuple[Bounds, str]]:
    """Collect visible note list item candidates from Notepad's list screen."""
    top_cut = int(sh * 0.12)
    bot_cut = int(sh * 0.90)
    out: list[tuple[Bounds, str]] = []
    seen_centers: set[tuple[int, int]] = set()

    def _maybe_add(b: Bounds, txt: str) -> None:
        clean = re.sub(r"\s+", " ", txt).strip()
        if not clean or len(clean) < 4 or clean in _NOTEPAD_CHROME_TEXTS:
            return
        if b.top < top_cut or b.bottom > bot_cut or b.height < 24:
            return
        ckey = (b.center[0] // 40, b.center[1] // 40)
        if ckey in seen_centers:
            return
        seen_centers.add(ckey)
        out.append((b, clean))

    if isinstance(layout_tree, dict) and layout_tree.get("portal") is True:
        for b, _ntype, text, desc, _attrs in _iter_raw_layout_nodes(layout_tree):
            _maybe_add(b, text or desc)
        return out

    def _walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        attrs = _node_attrs(node)
        if not _as_bool(attrs.get("visible"), default=True):
            return
        ntype = str(attrs.get("type") or "")
        b = parse_bounds(attrs.get("bounds"))
        if b is not None and ntype in {"ListItem", "GridItem"}:
            _maybe_add(b, _collect_raw_subtree_text(node))
            return
        if b is not None and ntype == "Text":
            _maybe_add(b, str(attrs.get("text") or attrs.get("description") or "").strip())
        for ch in node.get("children") or []:
            _walk(ch)

    _walk(layout_tree)
    return out


def _find_notepad_body_fallback(layout_tree: Any, *, sh: int) -> tuple[Bounds, str] | None:
    """Fallback to largest visible text block in the central body region of Notepad detail page."""
    top_cut = int(sh * 0.14)
    bot_cut = int(sh * 0.85)
    best: tuple[int, Bounds, str] | None = None
    for b, ntype, text, desc, _attrs in _iter_raw_layout_nodes(layout_tree):
        val = (text or desc).strip()
        if not val or val in _NOTEPAD_CHROME_TEXTS or ntype in {"Button", "RootNode", "root"}:
            continue
        if b.top < top_cut or b.bottom > bot_cut:
            continue
        if best is None or b.area > best[0]:
            best = (b.area, b, val)
    return (best[1], best[2]) if best is not None else None


@dataclass
class AuditScenarioPlaybook:
    """Executes SOP-specific environmental triggers and passive evidence capture."""

    scenario: str
    bundle_name: str
    ability_name: str
    phase: str = "initial"
    lifecycle_triggers: int = 0
    perm_phases: dict[str, set[str]] = field(default_factory=dict)
    active_baits: list[str] = field(default_factory=lambda: list(_CLIPBOARD_BAITS))
    goal_reached: bool = False
    goal_reached_reason: str = ""
    _copied_bait_preview: str = ""
    _fired_steps: set[int] = field(default_factory=set)
    _normal_steps_since_trigger: int = 0
    _plan_idx: int = 0
    _pending_checks: list[str] = field(default_factory=list)
    _armed_perms: set[str] = field(default_factory=set)

    @staticmethod
    def _sleep(agent: HarmonyMobileJevAgent, sec: float) -> None:
        base_delay = float(getattr(agent, "step_delay_sec", 0.0) or 0.0)
        if base_delay > 0.0:
            time.sleep(min(sec, max(0.25, base_delay)))

    def _copy_bait_from_notepad(self, agent: HarmonyMobileJevAgent, idx: int) -> bool:
        """Open Notepad, locate matching or first note / RichEditor, long-press -> 全选 -> 复制."""
        del idx
        driver = agent.driver
        try:
            driver.start_app(_NOTEPAD_BUNDLE, _NOTEPAD_ABILITY)
            self._sleep(agent, 0.6)
            raw = driver.dump_layout()
            _sw, sh = _infer_raw_screen_size(raw)

            tapped_note_text = ""
            editor = _find_raw_rich_editor(raw)
            if editor is None:
                cands = _collect_notepad_list_candidates(raw, sh=sh)
                if cands:
                    lower_baits = [b.lower() for b in self.active_baits if b]
                    chosen = next(
                        (
                            item
                            for item in cands
                            if any(lb in item[1].lower() for lb in lower_baits)
                        ),
                        cands[0],
                    )
                    tapped_note_text = chosen[1]
                    driver.tap(*chosen[0].center)
                    self._sleep(agent, 0.5)
                    raw = driver.dump_layout()
                    editor = _find_raw_rich_editor(raw)

            target = editor or _find_notepad_body_fallback(raw, sh=sh)
            if target is None:
                return False
            target_bounds, note_text = target
            if not note_text:
                note_text = tapped_note_text

            long_press_fn = getattr(driver, "long_press", None)
            cx, cy = target_bounds.center
            if callable(long_press_fn):
                long_press_fn(cx, cy)
            else:
                driver.tap(cx, cy)
            self._sleep(agent, 0.4)

            _tap_raw_menu_label(driver, _SELECT_ALL_LABELS)
            self._sleep(agent, 0.3)
            copied = _tap_raw_menu_label(driver, _COPY_LABELS)
            if copied and note_text:
                for bait in _extract_dynamic_baits(note_text):
                    if bait not in self.active_baits:
                        self.active_baits.append(bait)
                self._copied_bait_preview = note_text[:48]
            return copied
        except Exception:
            return False

    def _inject_clipboard_bait(self, agent: HarmonyMobileJevAgent, idx: int) -> bool:
        setter = getattr(agent.driver, "set_clipboard", None)
        if callable(setter):
            try:
                setter(_CLIPBOARD_BAITS[idx % len(_CLIPBOARD_BAITS)])
                return True
            except Exception:
                return False
        return self._copy_bait_from_notepad(agent, idx)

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
        phase_name = f"clipboard_resume_{idx + 1}"
        if callable(getattr(agent.driver, "set_clipboard", None)):
            self._inject_clipboard_bait(agent, idx)
            return self._run_bg_fg_cycle(agent, phase_name)
        copied = self._copy_bait_from_notepad(agent, idx)
        agent.driver.start_app(self.bundle_name, self.ability_name)
        self.phase = phase_name
        self.lifecycle_triggers += 1
        status = "备忘录复制诱饵成功" if copied else "备忘录复制诱饵未命中"
        return f"{self.scenario}: {status}并返回目标应用 ({phase_name})"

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
        if _PASTEBOARD_RE.search(screen.foreground_bundle or "") or _PASTEBOARD_RE.search(blob):
            add_finding(
                ComplianceFinding(
                    step=step_num, category="CLIPBOARD_PERMISSION_OBSERVED", severity="MEDIUM", probability=1.0,
                    evidence=f"触发剪贴板访问/权限弹窗（阶段 {self.phase}）：{blob[:90]}",
                    rule_ref="h.COLLECTOR.ClipboardLeaker[PUA]", screenshot_path=shot_path,
                ),
                f"clipboard_perm:{self.phase}",
            )
            return
        if screen.foreground_bundle == _NOTEPAD_BUNDLE or _is_permission_dialog(screen, blob):
            return
        match_baits = [b for b in self.active_baits if len(b) >= 4]
        for el in screen.elements:
            snippet = " ".join(s for s in (el.text, el.description, el.hint) if s).strip()
            if not snippet:
                continue
            low_snippet = snippet.lower()
            for bait in match_baits:
                if bait.lower() in low_snippet:
                    add_finding(
                        ComplianceFinding(
                            step=step_num,
                            category="CLIPBOARD_BAIT_OBSERVED",
                            severity="HIGH",
                            probability=1.0,
                            evidence=f"目标应用界面出现剪贴板诱饵内容（阶段 {self.phase}，命中 {bait!r}）：{snippet[:90]}",
                            rule_ref="h.COLLECTOR.ClipboardLeaker[PUA]",
                            screenshot_path=shot_path,
                        ),
                        f"clipboard_bait:{bait[:32]}",
                    )
                    self.goal_reached = True
                    self.goal_reached_reason = "clipboard_bait_observed"
                    return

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
