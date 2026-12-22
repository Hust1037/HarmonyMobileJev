"""Read-only commit barriers, nav clause extraction, and thread-safe Manager snapshots."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from ..cognition.planner import PlanStep, StepKind
from ..cognition.router import WorkingMemory
from ..core.intent import (
    _SYS2_CAPABILITY_RE,
    extract_target_app_names,
    resolve_target_app_bundle,
)
from ..core.models import ActionType, AgentAction, NormalizedScreen, StepTrace
from ..execution.guard import match_dangerous_action

if TYPE_CHECKING:
    from .run_state import RunState

_CLAUSE_SPLIT_RE = re.compile(r"(?:然后|之后|接着|随后|并且|同时|并|再|[，,;；\n]|->)")
_SPEC_BARRIER_CLAUSE_RE = re.compile(
    r"(?:输入|键入|填入|填写|写入|写下|发表|发布|评论|发送|提交|保存|修改|"
    r"删除|注销|卸载|支付|付款|下单|转账|购买|确认订单|登录|长按|全选|复制|粘贴|"
    r"剪切板|剪贴板|type|enter|input|write|submit|post|send|pay|delete|copy|paste|long[\s_-]*press)",
    re.IGNORECASE,
)
_OPEN_APP_PREFIX_RE = re.compile(r"^(?:先|请|帮我|去)?(?:打开|启动|进入|切换到)\s*")
_SPEC_WRITE_DANGER_WORDS: tuple[str, ...] = (
    "提交", "发送", "保存", "发布", "确认提交", "立即购买",
    "结算", "登录", "退出登录", "清空", "确定删除", "同意并登录",
)

_SPEC_SAFE_NAV_ACTIONS = frozenset({
    ActionType.TAP,
    ActionType.SCROLL_DOWN,
    ActionType.SCROLL_UP,
    ActionType.SWIPE_LEFT,
    ActionType.SWIPE_RIGHT,
    ActionType.OPEN_APP,
})


def clone_working_memory(memory: WorkingMemory) -> WorkingMemory:
    """Deep-copy `WorkingMemory` containers so background threads never touch shared state."""
    return WorkingMemory(
        max_items=int(memory.max_items),
        items=list(memory.items),
        text_bindings=dict(memory.text_bindings),
        coord_hints={k: list(v) for k, v in memory.coord_hints.items()},
    )


def extract_provisional_nav_clauses(
    goal: str,
    *,
    driver: Any,
    screen: NormalizedScreen,
    installed_apps: list[str] | None,
    launcher_bundles: frozenset[str],
) -> list[str]:
    """Extract ordered prefix of safe read-only navigation clauses from `goal`."""
    raw_goal = (goal or "").strip()
    if not raw_goal:
        return []
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(raw_goal) if c and c.strip()]
    if not clauses:
        return []

    in_app = bool(screen.foreground_bundle and screen.foreground_bundle not in launcher_bundles)
    app_names = extract_target_app_names(raw_goal)
    safe_clauses: list[str] = []

    for clause_idx, clause in enumerate(clauses):
        cleaned = clause
        if in_app and app_names:
            stripped = _OPEN_APP_PREFIX_RE.sub("", cleaned).strip()
            matched_current = False
            for name_idx, name in enumerate(app_names):
                resolved = (
                    resolve_target_app_bundle(driver, name, installed_apps or [], allow_device_scan=False)
                    if installed_apps
                    else None
                )
                is_cur_bundle = bool(
                    (resolved and resolved == screen.foreground_bundle)
                    or (
                        clause_idx == 0
                        and name_idx == 0
                        and len(name) >= 2
                        and name.lower() in screen.foreground_bundle.lower()
                    )
                )
                if name.lower() == stripped.lower() and is_cur_bundle:
                    matched_current = True
                    break
                for sep in ("里的", "中的", "内的", "中", "里", "的"):
                    prefix = f"{name}{sep}"
                    if stripped.startswith(prefix) and len(stripped) > len(prefix):
                        cleaned = stripped[len(prefix) :].strip()
                        break
            if matched_current:
                continue
        if _SYS2_CAPABILITY_RE.search(cleaned) or _SPEC_BARRIER_CLAUSE_RE.search(cleaned):
            break
        if cleaned:
            safe_clauses.append(cleaned[:120])

    return safe_clauses


def extract_provisional_nav_intent(
    goal: str,
    *,
    driver: Any,
    screen: NormalizedScreen,
    installed_apps: list[str] | None,
    launcher_bundles: frozenset[str],
) -> str | None:
    """Extract the very first safe read-only navigation intent from `goal`, else `None`."""
    clauses = extract_provisional_nav_clauses(
        goal,
        driver=driver,
        screen=screen,
        installed_apps=installed_apps,
        launcher_bundles=launcher_bundles,
    )
    return clauses[0] if clauses else None


def provisional_checklist_item(intent: str, budget: int) -> PlanStep:
    """Create an ephemeral provisional item reused with router/Jev mismatch helpers."""
    return PlanStep(
        id=0,
        kind=StepKind.NAVIGATE,
        intent=intent,
        tick_rule=None,
        step_budget=max(1, budget),
    )


def is_speculative_action_safe(
    action: AgentAction | None,
    screen: NormalizedScreen,
    *,
    state: RunState,
    danger_keywords: tuple[str, ...] | list[str] | None,
) -> tuple[bool, str]:
    """Enforce read-only safety invariant on speculative actions."""
    if action is None:
        return False, "no_action"
    if action.action not in _SPEC_SAFE_NAV_ACTIONS:
        return False, f"non_readonly_action:{action.action.value}"
    if action.action == ActionType.OPEN_APP:
        b = str(action.bundle_name or "").strip()
        if not b or (state.expected_app_bundles and b not in state.expected_app_bundles):
            return False, f"unexpected_bundle:{b or 'empty'}"
        return True, ""

    if action.action == ActionType.TAP:
        if action.target_index is None:
            return False, "tap_missing_target"
        el = screen.find_by_index(action.target_index)
        if el is None:
            return False, "tap_unknown_target"
        if el.editable:
            return False, "editable_target_barrier"

    merged_danger = tuple(dict.fromkeys([*(danger_keywords or ()), *_SPEC_WRITE_DANGER_WORDS]))
    matched, kw, _lbl = match_dangerous_action(action, screen, merged_danger)
    if matched:
        return False, f"danger_barrier:{kw}"

    if state.nav_guard is not None and state.nav_guard.would_exit_expected_app(
        action,
        screen,
        expected_app_bundles=state.expected_app_bundles,
    ):
        return False, "guard_root_barrier"

    return True, ""
