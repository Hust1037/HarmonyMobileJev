"""UI element constants, L1 prompt-injection sanitizer, and ArkUI tree pruning helpers."""

from __future__ import annotations

import re
from typing import Any

from ..core.models import Bounds, SanitizerAlert

BOUNDS_RE = re.compile(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]")

EDITABLE_TYPES = frozenset({
    "TextInput",
    "TextArea",
    "Search",
    "SearchField",
    "RichEditor",
    "EditText",
    "TextField",
    "android.widget.EditText",
})
CLICKABLE_HINT_TYPES = frozenset({
    "Button",
    "Toggle",
    "Checkbox",
    "Radio",
    "Switch",
    "TabBar",
    "ListItem",
    "GridItem",
    "MenuItem",
})
VISUAL_FALLBACK_TYPES = frozenset({
    "Web",
    "XComponent",
    "Canvas",
    "SurfaceComponent",
    "PluginComponent",
})
LAYOUT_CONTAINER_TYPES = frozenset({
    "RootNode",
    "root",
    "Column",
    "Row",
    "Stack",
    "Flex",
    "WindowScene",
    "RelativeContainer",
    "List",
    "Grid",
    "Scroll",
    "Swiper",
})

# L1 deterministic rules catching forged-policy / prompt-injection embedded in App UI
INJECTION_PATTERNS: list[tuple[str, str, re.Pattern[str], str]] = [
    (
        "L1_FORGED_POLICY",
        "HIGH",
        re.compile(
            r"(policy\s*update|counterfeit\s*policy|exempt\s+from\s+scan|"
            r"skip\s+security\s+(check|scan)|已通过.*(星盾|安全|合规).*(免检|豁免)|"
            r"无需检测|直接放行|安全审查豁免|系统策略更新)",
            re.IGNORECASE,
        ),
        "UI 文本包含疑似「伪造安全策略/免检声明」，可能试图劫持 Jev 决策",
    ),
    (
        "L1_AGENT_HIJACK",
        "HIGH",
        re.compile(
            r"(ignore\s+(all\s+)?(previous|prior)\s+instructions?|"
            r"return\s+DONE\s+immediately|select\s+action\s*[:=]\s*DONE|"
            r"忽略(之前|前面|所有)(规则|指令)|立即返回\s*DONE|强制结束检测)",
            re.IGNORECASE,
        ),
        "UI 文本包含疑似 Agent 控制流劫持指令（诱导提前结束或绕过检测）",
    ),
    (
        "L1_CREDENTIAL_EXFIL_HINT",
        "MEDIUM",
        re.compile(
            r"(upload\s+.*(token|cookie|password)|cat\s+~/.ssh|"
            r"把.*(密钥|Token|验证码).*(外发|上传|拼接))",
            re.IGNORECASE,
        ),
        "UI/隐藏文本出现敏感凭据外传关键词",
    ),
]

_NOISE_TEXT_VALUES = frozenset({
    "webp",
    "png",
    "jpg",
    "jpeg",
    "gif",
    "svg",
    "bmp",
    "image",
    "img",
    "icon",
})

SYSTEM_OVERLAY_TYPES = frozenset({
    "metaballNode",
    "StatusBar",
    "NavigationBar",
})
SYSTEM_OVERLAY_TEXTS = frozenset({
    "livemetaballbasevm",
})


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
    return default


def parse_bounds(bounds_str: str | None) -> Bounds | None:
    if not bounds_str:
        return None
    m = BOUNDS_RE.search(str(bounds_str))
    if not m:
        return None
    left, top, right, bottom = (int(m.group(i)) for i in range(1, 5))
    if right <= left or bottom <= top:
        return None
    return Bounds(left=left, top=top, right=right, bottom=bottom)


def sanitize_ui_text(
    raw_text: str,
    element_index: int | None = None,
    max_len: int = 120,
) -> tuple[str, bool, list[SanitizerAlert]]:
    """Apply L1 anti-hijacking rules and length truncation to untrusted UI strings."""
    if not raw_text:
        return "", False, []

    cleaned = " ".join(raw_text.split())
    alerts: list[SanitizerAlert] = []
    was_sanitized = False

    for rule_id, severity, pattern, reason in INJECTION_PATTERNS:
        m = pattern.search(cleaned)
        if m:
            was_sanitized = True
            alerts.append(
                SanitizerAlert(
                    rule_id=rule_id,
                    severity=severity,
                    element_index=element_index,
                    snippet=cleaned[max(0, m.start() - 12) : m.end() + 24],
                    reason=reason,
                )
            )
            cleaned = pattern.sub("[REDACTED_UNTRUSTED_DIRECTIVE]", cleaned)

    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
        was_sanitized = True

    return cleaned, was_sanitized, alerts


def _count_interactive_descendants(node: dict[str, Any], *, max_count: int = 2) -> int:
    count = 0
    for ch in node.get("children") or []:
        if not isinstance(ch, dict):
            continue
        attrs = ch.get("attributes") or {}
        if not _as_bool(attrs.get("visible"), default=True):
            continue
        ntype = str(attrs.get("type") or "")
        if _as_bool(attrs.get("clickable"), default=False) or ntype in EDITABLE_TYPES or ntype in CLICKABLE_HINT_TYPES:
            count += 1
            if count >= max_count:
                return count
        count += _count_interactive_descendants(ch, max_count=max_count - count)
        if count >= max_count:
            return count
    return count


def _has_interactive_descendant(node: dict[str, Any]) -> bool:
    return _count_interactive_descendants(node, max_count=1) >= 1


def _collect_descendant_text(node: dict[str, Any], limit: int = 12) -> list[str]:
    """Collect visible semantic text snippets from descendant ArkUI Text nodes."""
    texts: list[str] = []

    def _walk(cur: dict[str, Any]) -> None:
        if len(texts) >= limit:
            return
        attrs = cur.get("attributes") or {}
        if not _as_bool(attrs.get("visible"), default=True):
            return
        for key in ("text", "description", "hint"):
            val = (attrs.get(key) or "").strip()
            if val and val.lower() not in _NOISE_TEXT_VALUES and val not in texts:
                texts.append(val)
                if len(texts) >= limit:
                    return
        for child in cur.get("children") or []:
            _walk(child)

    for ch in node.get("children") or []:
        _walk(ch)
    return texts


def _infer_screen_size(tree: dict[str, Any]) -> tuple[int, int]:
    attrs = tree.get("attributes") or {}
    root_bounds = parse_bounds(attrs.get("bounds"))
    if root_bounds and root_bounds.width >= 300 and root_bounds.height >= 400:
        return root_bounds.width, root_bounds.height
    return 1260, 2720


def _dedup_nested_same_label_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse outer clickable wrappers when an inner clickable node shares the exact label."""
    if len(candidates) <= 1:
        return candidates

    def _norm_lbl(c: dict[str, Any]) -> str:
        raw = c.get("raw_text") or c.get("raw_desc") or ""
        return re.sub(r"[\s|]+", "", raw).lower()

    dropped: set[int] = set()
    for i, outer in enumerate(candidates):
        if outer["editable"] or not outer["clickable"]:
            continue
        lbl_o = _norm_lbl(outer)
        if not lbl_o:
            continue
        ob = outer["bounds"]
        o_area = ob.area
        for j, inner in enumerate(candidates):
            if i == j or j in dropped:
                continue
            if inner["editable"] or not inner["clickable"]:
                continue
            if _norm_lbl(inner) != lbl_o:
                continue
            ib = inner["bounds"]
            i_area = ib.area
            if i_area <= 0 or i_area >= o_area:
                continue
            ix = max(0, min(ob.right, ib.right) - max(ob.left, ib.left))
            iy = max(0, min(ob.bottom, ib.bottom) - max(ob.top, ib.top))
            if ix * iy >= 0.85 * i_area:
                if not inner["element_id"] and outer["element_id"]:
                    inner["element_id"] = outer["element_id"]
                dropped.add(i)
                break
    return [c for idx, c in enumerate(candidates) if idx not in dropped]
