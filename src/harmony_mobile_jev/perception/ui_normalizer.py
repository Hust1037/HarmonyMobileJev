"""HarmonyOS NEXT `uitest dumpLayout` UI tree normalizer & L1 anti-injection sanitizer.

Key responsibilities:
1. Parse HarmonyOS `uitest dumpLayout` JSON (handles both bool and "true"/"false" attrs).
2. Parse `[left,top][right,bottom]` bounds and prune zero-area / off-screen / invisible nodes.
3. Hoist child Text labels onto clickable ArkUI container nodes (Column/Row/Stack/Button)
   so Jev receives crisp semantic element indices instead of nested layout boilerplate.
4. Detect `Web` / `XComponent` / `Canvas` blind-spot screens (`needs_visual_fallback`).
5. Run L1 deterministic anti-forged-policy / prompt-injection rules over untrusted UI text
   before feeding anything to Jev (mitigating Datadog Security Labs' Oct/Nov 2026
   Forged Policy decision-hijacking vulnerability).
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from ..core.models import Bounds, NormalizedScreen, SanitizerAlert, UIElement

BOUNDS_RE = re.compile(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]")

# ArkUI component types that are typically interactive or text inputs
EDITABLE_TYPES = frozenset({
    "TextInput",
    "TextArea",
    "Search",
    "SearchField",
    "RichEditor",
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


# HarmonyOS system overlay / status-bar capsule node types (Live Window / Dynamic Island)
SYSTEM_OVERLAY_TYPES = frozenset({
    "metaballNode",
    "StatusBar",
    "NavigationBar",
})
SYSTEM_OVERLAY_TEXTS = frozenset({
    "livemetaballbasevm",
})


def _has_interactive_descendant(node: dict[str, Any]) -> bool:
    for ch in node.get("children") or []:
        if not isinstance(ch, dict):
            continue
        attrs = ch.get("attributes") or {}
        if not _as_bool(attrs.get("visible"), default=True):
            continue
        ntype = str(attrs.get("type") or "")
        if _as_bool(attrs.get("clickable"), default=False) or ntype in EDITABLE_TYPES or ntype in CLICKABLE_HINT_TYPES:
            return True
        if _has_interactive_descendant(ch):
            return True
    return False


def _collect_descendant_text(node: dict[str, Any], limit: int = 7) -> list[str]:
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


def normalize_harmony_layout(
    layout_tree: dict[str, Any],
    foreground_bundle: str = "",
    foreground_ability: str = "",
    include_non_interactive_text: bool = True,
    max_elements: int = 80,
) -> NormalizedScreen:
    """Convert raw HarmonyOS `uitest dumpLayout` JSON into an indexed NormalizedScreen."""
    screen_w, screen_h = _infer_screen_size(layout_tree)
    screen_area = max(1, screen_w * screen_h)

    raw_nodes_count = 0
    visual_fallback_reasons: list[str] = []
    all_alerts: list[SanitizerAlert] = []
    candidates: list[dict[str, Any]] = []
    seen_clickable_bounds: set[tuple[int, int, int, int]] = set()

    def _walk(node: dict[str, Any], inside_clickable_parent: bool = False) -> None:
        nonlocal raw_nodes_count, foreground_bundle, foreground_ability
        if not isinstance(node, dict):
            return
        raw_nodes_count += 1
        attrs = node.get("attributes") or {}

        if not foreground_bundle and attrs.get("bundleName"):
            foreground_bundle = str(attrs["bundleName"])
        if not foreground_ability and attrs.get("abilityName"):
            foreground_ability = str(attrs["abilityName"])

        visible = _as_bool(attrs.get("visible"), default=True)
        if not visible:
            # Still scan invisible/hidden text for prompt-injection traps!
            hidden_text = (attrs.get("text") or attrs.get("description") or "").strip()
            if hidden_text:
                _, _, hidden_alerts = sanitize_ui_text(hidden_text, element_index=None)
                for alert in hidden_alerts:
                    alert.reason += "（隐藏不可见节点）"
                all_alerts.extend(hidden_alerts)
            return

        node_type = str(attrs.get("type") or "Unknown")
        if node_type in SYSTEM_OVERLAY_TYPES:
            return
        bounds = parse_bounds(attrs.get("bounds"))

        # Track Web / XComponent / Canvas blind spots
        if node_type in VISUAL_FALLBACK_TYPES and bounds:
            coverage = bounds.area / screen_area
            if coverage >= 0.25:
                reason = f"Detected large {node_type} region ({int(coverage * 100)}% of screen)"
                if reason not in visual_fallback_reasons:
                    visual_fallback_reasons.append(reason)

        # Skip nodes outside viewport
        if bounds is not None:
            if (
                bounds.right <= 0
                or bounds.bottom <= 0
                or bounds.left >= screen_w
                or bounds.top >= screen_h
            ):
                return

        clickable = _as_bool(attrs.get("clickable"), default=False)
        long_clickable = _as_bool(attrs.get("longClickable"), default=False)
        scrollable = _as_bool(attrs.get("scrollable"), default=False)
        enabled = _as_bool(attrs.get("enabled"), default=True)
        checked = _as_bool(attrs.get("checked"), default=False)
        editable = node_type in EDITABLE_TYPES
        if node_type in CLICKABLE_HINT_TYPES and enabled:
            clickable = True

        own_text = (attrs.get("text") or "").strip()
        desc = (attrs.get("description") or "").strip()
        hint = (attrs.get("hint") or "").strip()
        if own_text.lower() in _NOISE_TEXT_VALUES:
            own_text = ""
        if desc.lower() in _NOISE_TEXT_VALUES:
            desc = ""
        el_id = str(attrs.get("id") or attrs.get("key") or "").strip()

        is_interactive = enabled and (clickable or long_clickable or editable or scrollable)
        hoisted_from_children = False
        effective_text = own_text or hint

        if is_interactive and bounds is not None and not effective_text and not desc:
            child_texts = _collect_descendant_text(node, limit=7)
            if child_texts:
                effective_text = " | ".join(child_texts)
                hoisted_from_children = True

        should_emit = False
        has_children = bool(node.get("children"))
        node_bundle = str(attrs.get("bundleName") or foreground_bundle)
        # Filter HarmonyOS status bar & top-left "return to previous app" / Live Window pills
        # (center y <= 3.6% height, bottom <= 4.8% height — well above app nav bars at y >= 130px)
        in_status_bar = (
            bounds is not None
            and screen_h >= 1000
            and (
                (
                    bounds.bottom <= int(screen_h * 0.04)
                    and (not (clickable or editable) or node_bundle == "com.ohos.systemui")
                )
                or (
                    bounds.center[1] <= int(screen_h * 0.036)
                    and bounds.bottom <= int(screen_h * 0.048)
                    and not editable
                )
                or effective_text.lower() in SYSTEM_OVERLAY_TEXTS
            )
        )
        # Do not emit a container TabBar/Tabs row when it wraps individual clickable tab items
        is_multi_tab_container = (
            node_type in {"TabBar", "Tabs"}
            and has_children
            and _has_interactive_descendant(node)
        )
        if (
            bounds is not None
            and (editable or (bounds.width >= 12 and bounds.height >= 12))
            and not in_status_bar
            and not is_multi_tab_container
        ):
            # Skip root / full-viewport container wrappers (e.g. SCBDesktop_Flex_Desktop)
            is_fullscreen_wrapper = (
                bounds.area >= screen_area * 0.80
                and not editable
                and node_type in LAYOUT_CONTAINER_TYPES
            )
            # Skip redundant child Image inside an already-emitted clickable container
            is_redundant_icon = inside_clickable_parent and node_type == "Image" and not own_text
            # Skip pure scrollable wrappers with no semantic label (SCROLL_DOWN/UP handle scrolling)
            is_unnamed_scroll_only = (
                scrollable
                and not (clickable or long_clickable or editable)
                and not effective_text
                and not desc
            )
            # Skip unnamed clickable layout containers that merely wrap semantic children
            is_unnamed_container_wrapper = (
                has_children
                and not editable
                and node_type in LAYOUT_CONTAINER_TYPES
                and not effective_text
                and not desc
                and not el_id
            )
            if (
                is_interactive
                and not is_fullscreen_wrapper
                and not is_redundant_icon
                and not is_unnamed_scroll_only
                and not is_unnamed_container_wrapper
            ):
                bkey = (bounds.left, bounds.top, bounds.right, bounds.bottom)
                if bkey not in seen_clickable_bounds:
                    seen_clickable_bounds.add(bkey)
                    should_emit = True
            elif (
                include_non_interactive_text
                and not inside_clickable_parent
                and not is_fullscreen_wrapper
                and (effective_text or desc)
                and node_type not in {"RootNode", "root"}
            ):
                should_emit = True

        if should_emit and bounds is not None:
            candidates.append(
                {
                    "node_type": node_type,
                    "raw_text": effective_text,
                    "raw_desc": desc,
                    "element_id": el_id,
                    "bounds": bounds,
                    "clickable": clickable or long_clickable,
                    "scrollable": scrollable,
                    "editable": editable,
                    "enabled": enabled,
                    "checked": checked,
                    "bundle_name": node_bundle,
                }
            )

        # Suppress duplicate inner static Text / decorative Image once a clickable
        # container already carries text/description on its own node.
        child_inside_clickable = inside_clickable_parent or (
            should_emit
            and (clickable or long_clickable)
            and (
                hoisted_from_children
                or bool(effective_text or desc)
                or node_type in {"GridItem", "ListItem", "Button", "MenuItem", "TabBar"}
            )
        )
        for child in node.get("children") or []:
            _walk(child, inside_clickable_parent=child_inside_clickable)

    _walk(layout_tree, inside_clickable_parent=False)

    # Sort deterministically top-to-bottom, left-to-right (reading order)
    candidates.sort(key=lambda c: (c["bounds"].top // 24, c["bounds"].left))

    # Mobilerun-style interactive-first cap: keep actionable controls before static labels
    if len(candidates) > max_elements:
        interactive_pos = [
            i for i, c in enumerate(candidates) if c["clickable"] or c["editable"]
        ]
        if len(interactive_pos) >= max_elements:
            chosen_pos = set(interactive_pos[:max_elements])
        else:
            chosen_pos = set(interactive_pos)
            for i in range(len(candidates)):
                if len(chosen_pos) >= max_elements:
                    break
                chosen_pos.add(i)
        candidates = [candidates[i] for i in sorted(chosen_pos)]

    elements: list[UIElement] = []
    for idx, cand in enumerate(candidates):
        clean_text, san1, alerts1 = sanitize_ui_text(cand["raw_text"], element_index=idx)
        clean_desc, san2, alerts2 = sanitize_ui_text(cand["raw_desc"], element_index=idx)
        all_alerts.extend(alerts1)
        all_alerts.extend(alerts2)
        elements.append(
            UIElement(
                index=idx,
                node_type=cand["node_type"],
                text=clean_text,
                element_id=cand["element_id"],
                description=clean_desc,
                bounds=cand["bounds"],
                clickable=cand["clickable"],
                scrollable=cand["scrollable"],
                editable=cand["editable"],
                enabled=cand["enabled"],
                checked=cand["checked"],
                bundle_name=cand["bundle_name"],
                raw_text_sanitized=(san1 or san2),
            )
        )

    # Flag visual fallback only if interactive elements are sparse (e.g. unadapted Flutter/Game)
    interactive_count = sum(1 for e in elements if e.clickable or e.editable)
    if raw_nodes_count > 0 and interactive_count == 0 and not visual_fallback_reasons:
        visual_fallback_reasons.append("No interactive ArkUI elements found in dumpLayout")
    elif interactive_count > 3 and visual_fallback_reasons:
        # App already exposes rich Semantics / child controls despite XComponent/Web container
        visual_fallback_reasons = []

    # Compute deterministic screen fingerprint (for loop/crash/coverage tracking)
    fp_parts = [foreground_bundle, foreground_ability] + [
        f"{e.node_type}:{e.text}:{e.element_id}:{e.clickable}" for e in elements[:30]
    ]
    fingerprint = hashlib.sha256("|".join(fp_parts).encode("utf-8")).hexdigest()[:16]

    return NormalizedScreen(
        elements=elements,
        fingerprint=fingerprint,
        foreground_bundle=foreground_bundle,
        foreground_ability=foreground_ability,
        screen_width=screen_w,
        screen_height=screen_h,
        needs_visual_fallback=bool(visual_fallback_reasons),
        visual_fallback_reasons=visual_fallback_reasons,
        sanitizer_alerts=all_alerts,
        total_raw_nodes=raw_nodes_count,
    )
