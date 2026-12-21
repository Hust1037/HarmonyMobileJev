"""Bilingual natural-language goal intent parsing & HarmonyOS app resolution."""

from __future__ import annotations

import re
from typing import Any

SYSTEM_APP_HINTS: tuple[str, ...] = (
    "settings",
    "notepad",
    "browser",
    "gallery",
    "photos",
    "camera",
    "contacts",
    "calculator",
    "calendar",
    "clock",
    "filemanager",
    "appgallery",
    "mms",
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
    "短信": ("mms", "sms"),
    "信息": ("mms",),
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
    "应用", "软件", "应用列表", "桌面图标",
    "搜索框", "输入框", "文本框", "编辑框", "框", "框中", "列表", "列表中", "页面中",
    "当前页", "第一页", "结果页", "主页中", "顶部", "底部",
    "home", "page", "menu", "tab", "dialog", "popup", "button", "link", "search",
    "app", "apps", "application", "searchbox", "input", "textbox", "list",
})

_NON_APP_FRAGMENT_RE = re.compile(
    r"^(?:第[一二三四五六七八九十\d]+[页条个项位]|.{0,4}(?:框|页|栏|区|列表)(?:中|里|内|上)?|.*(?:桌面|应用列表|图标).*)$"
)

_NON_APP_SYNONYM_KEYS = frozenset({
    "search", "搜索", "wlan", "wifi", "蓝牙", "bluetooth", "隐私", "privacy",
    "安全", "security", "权限", "应用", "显示", "电池", "存储", "网络",
    "账号", "通知", "关于", "通用", "信息", "短信",
})


_SEARCH_UI_COMPOUNDS_RE = re.compile(
    r"(?:搜索框|搜索栏|搜索页|搜索结果|搜索建议|搜索浮层|搜索入口|搜索历史|搜索按钮|"
    r"输入框|输入栏|输入法|输入面板|检索框|检索栏|查询框|查询栏)"
)
_QUOTED_UI_SUFFIX_RE = re.compile(r"^\s*(?:栏|框|按钮|图标|入口|建议|选项|标签|页|卡片|结果|浮层)")
_QUOTED_NON_INPUT_PREFIX_RE = re.compile(
    r"(?:点击|点开|点选|选择|进入|打开|关闭|查看|切换|选中|勾选|按|点)(?:[^\s\"“「『]{0,8}的)?\s*$"
)
_QUOTED_DIRECT_INPUT_PREFIX_RE = re.compile(
    r"(?:输入|键入|填写|填入|写入|写进|搜索|搜一下|搜一搜|搜|查找|查询|type|enter|input|search(?:\s+for)?)\s*[:：]?\s*$",
    re.IGNORECASE,
)


def extract_input_text_from_goal(goal: str) -> str | None:
    """Extract primary search query or input text from natural-language goal for pure-Jev TYPE_TEXT."""
    if not goal:
        return None
    verb_probe = _SEARCH_UI_COMPOUNDS_RE.sub(" ", goal)
    has_input_verb = bool(
        re.search(
            r"(?:搜索|搜一下|搜一搜|搜|查找|查询|输入|填写|填入|发送|写进|写入|search|type|enter|input)",
            verb_probe,
            re.IGNORECASE,
        )
    )
    if has_input_verb:
        for q_m in re.finditer(r'["“「『]([^"”」』]{1,40})["”」』]', goal):
            val = q_m.group(1).strip()
            if not val:
                continue
            prefix = goal[max(0, q_m.start() - 14) : q_m.start()]
            suffix = goal[q_m.end() : q_m.end() + 6]
            if _QUOTED_UI_SUFFIX_RE.match(suffix):
                continue
            if _QUOTED_NON_INPUT_PREFIX_RE.search(prefix) and not _QUOTED_DIRECT_INPUT_PREFIX_RE.search(prefix):
                continue
            return val
    # Remove quoted UI spans before regex verb+token fallback so quotes like “继续在 南京 搜”
    # never match trailing "搜”" as input text.
    unquoted_probe = re.sub(r'["“「『][^"”」』]{1,40}["”」』]', " ", verb_probe)
    zh_m = re.search(
        r"(?:搜索|搜一下|搜一搜|搜(?!索)|查找|查询|输入|填写|填入|发送)(?!框|栏|页|结果)(?:关键词|商品|内容|文字)?[:：\s]*([^\s，,。；;、\"“「”」』]+)",
        unquoted_probe,
    )
    if zh_m:
        val = zh_m.group(1).strip()
        val = re.sub(
            r"(?:并|然后|再)?(?:记录|返回|查看|点击|打开|获取|告诉|对比|打印|输出|结束).*$",
            "",
            val,
        )
        val = re.sub(r"(?:并点击|然后.*|商品|内容)$", "", val).strip()
        if (
            val
            and not val.startswith(("框", "栏", "该内容", "剪切板", "剪贴板"))
            and val not in {"索", "寻", "查", "关键词", "关键字", "信息", "数据", "文本", "内容"}
        ):
            return val
    en_m = re.search(
        r"\b(?:search(?:\s+for)?|type|enter|input)\s+([^\n,;.!?]{1,40}?)(?=\s+(?:and|then|into|in|on)\b|[,.;!?]|$)",
        goal,
        re.IGNORECASE,
    )
    if en_m:
        val = en_m.group(1).strip().strip("'\"")
        if val and val.lower() not in {"the app", "app", "text", "query", "keyword", "it", "that"}:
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
        if clean.lower() in GENERIC_NON_APP_TARGETS or _NON_APP_FRAGMENT_RE.match(clean):
            return
        if clean not in found:
            found.append(clean)

    for m in re.finditer(
        r"(?:打开|启动|进入|切换到|回到|分享到|跳转到|在)\s*(?:[\"“「『']\s*)?([^\s，,。；;、\"”」』']+)",
        goal,
    ):
        raw = re.split(
            r"(?:并|然后|再|去|在|里|中|上|的|搜索框|输入框|文本框|编辑框|搜索|搜|查找|查看|进入|分享|发送|点击|打开|输入|填写|写入|新建|创建|记录|读取|选择|找到|看到|首页|主页|页面|列表)",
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


def extract_explicit_launch_app_names(goal: str, *, first_clause_only: bool = False) -> list[str]:
    """Extract only apps paired directly with explicit launch/switch verbs (not topic nouns)."""
    if not goal:
        return []
    text = re.split(r"(?:然后|接着|之后|随后|;|；)", goal, maxsplit=1)[0] if first_clause_only else goal
    found: list[str] = []

    def _add(raw_name: str) -> None:
        clean = raw_name.strip().strip("\"'“”‘’()[]")
        if not clean or len(clean) > 24:
            return
        if clean.lower() in GENERIC_NON_APP_TARGETS or _NON_APP_FRAGMENT_RE.match(clean):
            return
        if clean.endswith(("笔记", "会话", "权限", "记录", "菜单", "弹窗", "按钮", "开关")):
            return
        if clean not in found:
            found.append(clean)

    for m in re.finditer(
        r"(?:打开|启动|切换到|回到)\s*(?:[\"“「『']\s*)?([^\s，,。；;、\"”」』']+)",
        text,
    ):
        raw = re.split(
            r"(?:并|然后|再|去|在|里|中|上|的|搜索框|输入框|文本框|编辑框|搜索|搜|查找|查看|进入|分享|发送|点击|打开|输入|填写|写入|新建|创建|记录|读取|选择|找到|看到|首页|主页|页面|列表)",
            m.group(1).strip(),
            maxsplit=1,
        )[0]
        _add(raw)

    for m in re.finditer(
        r"\b(?:open|launch|start|switch\s+to|go\s+to)\s+([A-Za-z0-9\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff\s._-]{0,22}?)(?=\s+(?:and|then|to|in|on|for|app)\b|[,.;!?]|$)",
        text,
        re.IGNORECASE,
    ):
        _add(m.group(1))

    return found


def extract_target_app_name(goal: str) -> str | None:
    """Extract primary target app name from Chinese or English goal phrases."""
    names = extract_target_app_names(goal)
    return names[0] if names else None


_HEADLESS_SYSTEM_BUNDLE_SUFFIXES: tuple[str, ...] = (
    "settingsdata",
    "mediadata",
    "contactsdata",
    "telephonydata",
    "calendarprovider",
)


def resolve_target_app_bundle(
    driver: Any,
    app_query: str,
    installed_apps: list[str],
    *,
    allow_device_scan: bool = True,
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
        if b_low.startswith("com.atomicservice.") or b_low.endswith(_HEADLESS_SYSTEM_BUNDLE_SUFFIXES):
            continue
        segs = set(b_low.split("."))
        score = sum(
            6 if (tok == b_low or tok in segs) else 1
            for tok in set(alias_tokens)
            if tok and tok in b_low
        )
        if score > best_score:
            best_score = score
            best_bundle = b
    if best_bundle:
        return best_bundle

    if not allow_device_scan:
        return None

    finder = getattr(driver, "find_app_bundle", None)
    if callable(finder):
        try:
            return finder(app_query, installed_apps=installed_apps)
        except TypeError:
            return finder(app_query)
    return None


def probe_missing_system_bundles(
    driver: Any,
    target_app_names: list[str],
    installed_apps: list[str],
) -> list[str]:
    """Targeted 1-shot lookup for standard HarmonyOS system bundles omitted by `list_apps()`."""
    if not target_app_names or not installed_apps:
        return installed_apps
    probe_fn = getattr(driver, "_get_bundle_meta", None)
    if not callable(probe_fn):
        return installed_apps

    out = list(installed_apps)
    existing = set(out)
    low_existing = [b.lower() for b in out if not b.startswith("com.atomicservice.")]
    for app_name in target_app_names:
        q_low = app_name.strip().lower()
        syns = [
            s.lower()
            for k, vals in BILINGUAL_SYNONYMS.items()
            if k == q_low or k in q_low or q_low in k
            for s in vals
            if s.isascii() and "." not in s
        ]
        if not syns or any(any(s in b.split(".") for b in low_existing) for s in syns):
            continue
        for syn in syns[:2]:
            for prefix in ("com.huawei.hmos.", "com.ohos."):
                cand = f"{prefix}{syn}"
                if cand in existing:
                    continue
                try:
                    meta = str(probe_fn(cand) or "")
                except Exception:
                    meta = ""
                low_meta = meta.lower()
                if meta and "failed to get information" not in low_meta and "error:" not in low_meta:
                    out.append(cand)
                    existing.add(cand)
                    low_existing.append(cand.lower())
                    break
    return out


# Generic GUI verbs, UI nouns, connectives and ordinals that carry no target identity.
# They are stripped from goal terms so page text like "\u70b9\u51fb\u67e5\u770b\u8be6\u60c5" cannot out-rank the
# real target element during candidate scoring.
_GENERIC_GOAL_STOP_TERMS: frozenset[str] = frozenset({
    # pure wrapper / navigation verbs (actionable button labels like 确认/新建/发送/分享/复制/粘贴 are preserved)
    "\u6253\u5f00", "\u542f\u52a8", "\u8fdb\u5165", "\u70b9\u51fb", "\u70b9\u5f00", "\u67e5\u770b", "\u9009\u62e9", "\u9009\u4e2d", "\u8fd4\u56de", "\u56de\u5230",
    "\u627e\u5230", "\u770b\u5230", "\u8bb0\u5f55", "\u8bfb\u53d6", "\u63d0\u53d6", "\u8f93\u5165", "\u586b\u5199", "\u586b\u5165", "\u5199\u5165", "\u5199\u8fdb",
    "\u5b8c\u6210", "\u6c47\u603b", "\u5bf9\u6bd4", "\u8bb0\u4f4f", "\u5207\u6362", "\u8df3\u8f6c", "\u957f\u6309",
    # generic UI nouns
    "\u9875\u9762", "\u754c\u9762", "\u5c4f\u5e55", "\u5185\u5bb9", "\u6309\u94ae", "\u9009\u9879", "\u56fe\u6807", "\u5217\u8868", "\u6587\u5b57", "\u6587\u672c",
    "\u4fe1\u606f", "\u6570\u636e", "\u65f6\u5019", "\u5f53\u524d", "\u73b0\u5728",
    # connectives / filler
    "\u7136\u540e", "\u63a5\u7740", "\u968f\u540e", "\u6700\u540e", "\u5206\u522b", "\u4f9d\u6b21", "\u5e76\u4e14", "\u4ee5\u53ca", "\u6216\u8005", "\u9700\u8981",
    "\u53ef\u4ee5", "\u8fd9\u4e2a", "\u90a3\u4e2a", "\u4ec0\u4e48", "\u600e\u4e48", "\u5982\u4f55", "\u662f\u5426", "\u4e00\u4e0b", "\u4e00\u4e2a", "\u4e00\u4e9b",
    # ordinals (resolved structurally by criteria ordinal tags, not by keyword matching)
    "\u7b2c\u4e00", "\u7b2c\u4e8c", "\u7b2c\u4e09", "\u9996\u4e2a", "\u9996\u6761", "\u9996\u9879",
    # ascii equivalents
    "open", "launch", "start", "click", "tap", "view", "check", "select", "enter",
    "input", "type", "write", "record", "extract", "read", "page",
    "screen", "button", "icon", "list", "item", "items", "the", "and", "then",
    "with", "from", "into", "this", "that", "first", "second", "third", "app",
    "apps", "application",
})


def extract_goal_terms(goal: str) -> set[str]:
    """Extract ASCII tokens and CJK 2-grams (+ full bilingual aliases) for candidate ranking.

    Generic GUI verbs / UI nouns are dropped before synonym expansion so that only
    object-bearing terms drive candidate scoring.
    """
    terms: set[str] = set()
    low = goal.lower()
    for key, syns in BILINGUAL_SYNONYMS.items():
        if key in _GENERIC_GOAL_STOP_TERMS:
            continue
        if key in low:
            terms.update(syns)
    for w in re.findall(r"[a-z0-9]{2,}", low):
        if w == "done" or w in _GENERIC_GOAL_STOP_TERMS:
            continue
        terms.add(w)
        terms.update(BILINGUAL_SYNONYMS.get(w, ()))
    for seg in re.findall(r"[\u4e00-\u9fff]{2,}", goal):
        bigrams = [seg[i : i + 2] for i in range(len(seg) - 1)]
        for i, bg in enumerate(bigrams):
            if bg in _GENERIC_GOAL_STOP_TERMS:
                continue
            # Drop cross-boundary artifacts such as "\u5f00\u8bbe" in "\u6253\u5f00\u8bbe\u7f6e": a bigram sharing one
            # character with an adjacent generic-verb bigram carries no target identity.
            prev_is_stop = i > 0 and bigrams[i - 1] in _GENERIC_GOAL_STOP_TERMS
            next_is_stop = i + 1 < len(bigrams) and bigrams[i + 1] in _GENERIC_GOAL_STOP_TERMS
            if prev_is_stop or next_is_stop:
                continue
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


_SYS2_CAPABILITY_RE = re.compile(
    r"(?:长按|全选|复制|剪切板|剪贴板|粘贴|拖拽|"
    r"long[_\s-]*press|select\s+all|copy|paste|clipboard|drag)",
    re.IGNORECASE,
)

_NEEDS_PLAN_CUE_RE = re.compile(
    r"(?:提取|记录|读取|对比|汇总|统计|计算|复制|粘贴|剪切板|剪贴板|长按|全选|写进|写入|新建|创建|"
    r"查看.{0,12}(?:名称|电量|版本|股价|价格|余额|状态|详情|内容|信息)|"
    r"\d+\s*(?:条|个|次|篇|分钟|秒)|"
    r"\b(?:extract|record|compare|summarize|calculate|copy|paste|clipboard|long[_\s-]*press|write|compose)\b|"
    r"\b\d+\s*(?:videos?|items?|posts?|times?)\b)",
    re.IGNORECASE,
)


_CONSTRAINT_GROUPS = (
    re.compile(r"(?:今天|明天|后天|下周[一二三四五六日天]|周[一二三四五六日天]|\d+月\d+日|日期|入住|离店|时间)", re.IGNORECASE),
    re.compile(r"(?:附近|周边|距离|市政府|地铁站|火车站|机场|商圈|定位)", re.IGNORECASE),
    re.compile(r"(?:最低|最高|最便宜|最贵|排序|筛选|评分|元以内|性价比|评价|销量)", re.IGNORECASE),
    re.compile(r"(?:预订|订酒店|订房|买票|订票|点餐|外卖|挂号|下单)", re.IGNORECASE),
)


def needs_llm_plan(goal: str, target_app_names: list[str] | None = None) -> bool:
    """Return True only when the goal requires multi-phase, cross-app, loop, or cognitive planning.

    Simple single-app navigation/search goals skip upfront `llm.plan()` to save a full LLM
    round-trip and let deterministic `start_app` + System One (Jev) drive directly.
    """
    if not goal:
        return False
    if is_multi_phase_goal(goal):
        return True
    if target_app_names and len(target_app_names) >= 2:
        return True
    if _NEEDS_PLAN_CUE_RE.search(goal):
        return True
    return sum(1 for pat in _CONSTRAINT_GROUPS if pat.search(goal)) >= 2


_QUOTED_TARGET_RE = re.compile(r'["“「『]([^"”」』]{1,24})["”」』]')
_MONTH_DAY_TARGET_RE = re.compile(r"(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]?")


def extract_target_literals(text: str) -> list[str]:
    """Extract explicit literal targets (quoted tokens, or day-of-month from dates) from an instruction.

    Used only as an optional safety guard / candidate-retention aid: quoted fragments take
    priority; otherwise a `12月25日`-style date yields its day token (`25`). Returns []
    when the instruction has no explicit literal.
    """
    if not text:
        return []
    tokens: list[str] = []
    for match in _QUOTED_TARGET_RE.finditer(text):
        clean = re.sub(r"\s+", " ", match.group(1)).strip()
        if clean and clean not in tokens:
            tokens.append(clean)
    if tokens:
        return tokens
    for match in _MONTH_DAY_TARGET_RE.finditer(text):
        day = match.group(2).lstrip("0") or "0"
        if day and day not in tokens:
            tokens.append(day)
    return tokens


def _literal_fragments(literal: str) -> list[str]:
    parts = re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]{2,}", literal.lower())
    return [p for p in parts if p]


def literal_matches_text(literal: str, text: str) -> bool:
    """Loose, boundary-aware match of an extracted literal against candidate text.

    Examples:
    - literal `"圣诞节, 25"` matches label `"圣诞节入住, 25"` (fragments `圣诞节` + `25`)
    - literal `"25"` matches `"圣诞节入住, 25"` / `"12.25"` but NOT `"立减125"`
    """
    if not literal or not text:
        return False
    hay = text.lower()
    lit = literal.lower().strip()
    if lit.isdigit():
        return bool(re.search(rf"(?<!\d){re.escape(lit)}(?!\d)", hay))
    if lit and lit in hay:
        return True
    for frag in _literal_fragments(lit):
        if frag.isdigit():
            if re.search(rf"(?<!\d){re.escape(frag)}(?!\d)", hay):
                return True
        elif len(frag) >= 2 and frag in hay:
            return True
    return False
