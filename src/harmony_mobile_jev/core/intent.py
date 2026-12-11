"""Bilingual natural-language goal intent parsing & HarmonyOS app resolution."""

from __future__ import annotations

import re
from typing import Any

SYSTEM_APP_HINTS: tuple[str, ...] = (
    "settings",
    "browser",
    "gallery",
    "photos",
    "camera",
    "contacts",
    "appgallery",
)

BILINGUAL_SYNONYMS: dict[str, tuple[str, ...]] = {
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
    "网络": ("network",),
    "账号": ("account",),
    "通知": ("notification",),
    "关于": ("about",),
    "通用": ("general",),
    "浏览器": ("browser",),
    "图库": ("gallery", "photos"),
    "相册": ("gallery", "photos"),
    "相机": ("camera",),
    "通讯录": ("contacts",),
    "微信": ("wechat", "tencent.mm"),
    "支付宝": ("alipay",),
    "淘宝": ("taobao",),
    "闲鱼": ("idlefish",),
    "抖音": ("aweme",),
    "小红书": ("xhs",),
    "高德": ("amap",),
    "美团": ("meituan",),
    "京东": ("jd",),
    "微博": ("weibo",),
    "同花顺": ("hexin",),
    "拼多多": ("pinduoduo", "xunmeng"),
    "携程": ("ctrip",),
    "知乎": ("zhihu",),
    "豆瓣": ("douban",),
    "大众点评": ("dianping",),
    "饿了么": ("ele",),
    "滴滴": ("didi",),
    "钉钉": ("dingtalk",),
    "飞书": ("lark", "feishu"),
    "企业微信": ("wework",),
    "网易云": ("cloudmusic", "netease"),
    "哔哩哔哩": ("bili", "bilibili"),
    "b站": ("bili", "bilibili"),
    "qq": ("tencent.mqq", "qqmusic"),
    "腾讯视频": ("qqlive",),
    "爱奇艺": ("iqiyi",),
    "百度": ("baidu",),
    "文件管理": ("filemanager",),
    "备忘录": ("notepad",),
    "日历": ("calendar",),
    "时钟": ("clock",),
    "计算器": ("calculator",),
    "应用市场": ("appgallery",),
    "搜索": ("search", "query", "find", "search_bar", "searchbox"),
    "search": ("搜索", "query", "find"),
}

GENERIC_NON_APP_TARGETS = frozenset({
    "首页", "主页", "桌面", "页面", "弹窗", "权限", "个人中心", "详情", "详情页",
    "home", "page", "menu", "tab", "dialog", "popup", "button", "link", "search",
})

_NON_APP_SYNONYM_KEYS = frozenset({
    "search", "搜索", "wlan", "wifi", "蓝牙", "bluetooth", "隐私", "privacy",
    "安全", "security", "权限", "应用", "显示", "电池", "存储", "网络",
    "账号", "通知", "关于", "通用",
})


def extract_input_text_from_goal(goal: str) -> str | None:
    """Extract primary search query or input text from natural-language goal for pure-Jev TYPE_TEXT."""
    if not goal:
        return None
    has_input_verb = bool(
        re.search(
            r"(?:搜索|搜一下|搜一搜|搜|查找|查询|输入|填写|填入|发送|写进|写入|search|type|enter|input)",
            goal,
            re.IGNORECASE,
        )
    )
    if has_input_verb:
        q_m = re.search(r'["“「『]([^"”」』]{1,40})["”」』]', goal)
        if q_m:
            val = q_m.group(1).strip()
            if val:
                return val
    zh_m = re.search(
        r"(?:搜索|搜一下|搜一搜|搜|查找|查询|输入|填写|填入|发送)(?:关键词|商品|内容|文字)?[:：\s]*([^\s，,。；;、\"“「]+)",
        goal,
    )
    if zh_m:
        val = zh_m.group(1).strip()
        val = re.sub(
            r"(?:并|然后|再)?(?:记录|返回|查看|点击|打开|获取|告诉|对比|打印|输出|结束).*$",
            "",
            val,
        )
        val = re.sub(r"(?:并点击|然后.*|商品|内容)$", "", val).strip()
        if val:
            return val
    en_m = re.search(
        r"(?:search(?:\s+for)?|type|enter|input)\s+([^\n,;.]{1,40})",
        goal,
        re.IGNORECASE,
    )
    if en_m:
        val = en_m.group(1).strip().strip("'\"")
        if val:
            return val
    return None


def extract_target_app_names(goal: str) -> list[str]:
    """Extract all explicitly referenced app names (Chinese & English) in mention order."""
    if not goal:
        return []
    found: list[str] = []

    def _add(raw_name: str) -> None:
        clean = raw_name.strip().strip("\"'“”‘’()[]")
        if not clean or len(clean) > 24:
            return
        if clean.lower() in GENERIC_NON_APP_TARGETS:
            return
        if clean not in found:
            found.append(clean)

    for m in re.finditer(
        r"(?:打开|启动|进入|切换到|回到|分享到|跳转到|在)\s*([^\s，,。；;、\"“「]+)",
        goal,
    ):
        raw = re.split(
            r"(?:并|然后|再|去|在|里|中|上|的|搜索|搜|查找|查看|进入|分享|发送|点击|打开)",
            m.group(1).strip(),
            maxsplit=1,
        )[0]
        _add(raw)

    for m in re.finditer(
        r"\b(?:open|launch|start|switch\s+to|go\s+to)\s+([A-Za-z0-9\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff\s._-]{0,22}?)(?=\s+(?:and|then|to|in|on|for|app)\b|[,.;!?]|$)",
        goal,
        re.IGNORECASE,
    ):
        _add(m.group(1))

    low_goal = goal.lower()
    for key in BILINGUAL_SYNONYMS:
        if key in _NON_APP_SYNONYM_KEYS:
            continue
        if len(key) >= 2 and key in low_goal:
            _add(key)

    return found


def extract_target_app_name(goal: str) -> str | None:
    """Extract primary target app name from Chinese or English goal phrases."""
    names = extract_target_app_names(goal)
    return names[0] if names else None


def resolve_target_app_bundle(
    driver: Any,
    app_query: str,
    installed_apps: list[str],
) -> str | None:
    """Deterministically resolve an app name to an installed HarmonyOS bundle via aliases or driver."""
    if not app_query:
        return None
    q_low = app_query.lower()
    alias_tokens: list[str] = [q_low]
    for key, syns in BILINGUAL_SYNONYMS.items():
        if key == q_low or key in q_low or q_low in key:
            alias_tokens.extend(s.lower() for s in syns)

    best_bundle: str | None = None
    best_score = 0
    for b in installed_apps:
        b_low = b.lower()
        if b_low.startswith("com.atomicservice."):
            continue
        score = sum(2 if tok == b_low else 1 for tok in set(alias_tokens) if tok and tok in b_low)
        if score > best_score:
            best_score = score
            best_bundle = b
    if best_bundle:
        return best_bundle

    finder = getattr(driver, "find_app_bundle", None)
    if callable(finder):
        try:
            return finder(app_query, installed_apps=installed_apps)
        except TypeError:
            return finder(app_query)
    return None


def extract_goal_terms(goal: str) -> set[str]:
    """Extract ASCII tokens and CJK 2-grams (+ full bilingual aliases) for candidate ranking."""
    terms: set[str] = set()
    low = goal.lower()
    for key, syns in BILINGUAL_SYNONYMS.items():
        if key in low:
            terms.update(syns)
    for w in re.findall(r"[a-z0-9]{2,}", low):
        if w != "done":
            terms.add(w)
            terms.update(BILINGUAL_SYNONYMS.get(w, ()))
    for seg in re.findall(r"[\u4e00-\u9fff]{2,}", goal):
        for i in range(len(seg) - 1):
            bg = seg[i : i + 2]
            terms.add(bg)
            terms.update(BILINGUAL_SYNONYMS.get(bg, ()))
    return terms


def goal_relevance_score(text: str, terms: set[str]) -> int:
    if not terms or not text:
        return 0
    low = text.lower()
    return sum(1 for t in terms if t in low)


def infer_wait_seconds(goal: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:s|sec|seconds|秒)", goal, re.IGNORECASE)
    if m:
        return min(max(float(m.group(1)), 0.5), 15.0)
    low = goal.lower()
    if any(k in low for k in ("观看", "看视频", "等待", "停留", "watch", "wait")):
        return 5.0
    return None


def is_multi_phase_goal(goal: str) -> bool:
    """Detect compound multi-phase goals that benefit from System Two subgoal decomposition.

    Single-phase goals (e.g. '打开设置并进入 WLAN 页面' or '打开抖音刷3条视频') stay
    pure Jev-first with zero extra Manager overhead.
    """
    if not goal:
        return False
    zh_multi = bool(
        re.search(r"(依次|先后|分别|然后|接着|随后|最后)", goal)
        or re.search(r"先.{1,24}(?:再|后)", goal)
    )
    en_multi = bool(
        re.search(r"\b(?:first\b.+\bthen|and\s+then|after\s+that|finally)\b", goal, re.IGNORECASE)
    )
    return zh_multi or en_multi
