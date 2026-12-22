"""HarmonyOS target application extraction and installed bundle resolution."""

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
    "蚂蚁": ("ant", "antgroup", "alipay"),
    "蚂蚁阿福": ("antgroup", "aijk"),
    "阿福": ("aijk", "antgroup"),
    "豆包": ("larus", "nova"),
    "山姆": ("samsclub",),
    "智谱清言": ("zhipuai", "qingyan", "glm"),
    "boss直聘": ("bosszhipin",),
    "搜": ("search",),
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
    r"^(?:第[一二三四五六七八九十\d]+[页条个项位].*|.{0,4}(?:框|页|栏|区|列表)(?:中|里|内|上)?|.*(?:桌面|应用列表|图标)|.*[与和及或的])$"
)

_NON_APP_SYNONYM_KEYS = frozenset({
    "search", "搜索", "wlan", "wifi", "蓝牙", "bluetooth", "隐私", "privacy",
    "安全", "security", "权限", "应用", "显示", "电池", "存储", "网络",
    "账号", "通知", "关于", "通用", "信息", "短信",
    "图库", "相册", "相机", "通讯录",
})

_LAUNCH_CLAUSE_SPLIT_RE = re.compile(
    r"(?:并|然后|再|去|在|里|中|上|的|"
    r"看(?:视频|直播|电影|短剧|新闻|帖子|笔记|[一二三四五六七八九十\d两几]+)|"
    r"点开|点击|长按|全选|复制|粘贴|触发|停留|等待|扫码|扫一扫|"
    r"搜索框|输入框|文本框|编辑框|搜索|搜|查找|查看|进入|分享|发送|打开|输入|填写|写入|新建|创建|记录|读取|选择|找到|看到|首页|主页|页面|列表)"
)

_UI_PRE_CLAUSE_END_RE = re.compile(
    r"(?:列表页|搜索页|详情页|结果页|页面|首页|主页)$"
)

_NON_APP_SUFFIXES = ("笔记", "会话", "权限", "记录", "菜单", "弹窗", "按钮", "开关")

_HEADLESS_SYSTEM_BUNDLE_SUFFIXES: tuple[str, ...] = (
    "settingsdata",
    "mediadata",
    "contactsdata",
    "telephonydata",
    "calendarprovider",
)

_INTERNAL_SYSTEM_PREFIXES: tuple[str, ...] = (
    "com.ohos.",
    "com.huawei.ohos.",
    "com.huawei.hmsapp.",
    "com.huawei.msdp.",
    "ohos.",
)

_NON_APP_EXACT_BUNDLES: frozenset[str] = frozenset({
    "com.huawei.shell_assistant",
    "com.huawei.file_assistant",
    "com.huawei.dcas.authdialog",
    "com.huawei.batterycare",
    "com.huawei.associateassistant",
    "com.huawei.sceneboardres.overlay",
    "com.wifiservice.portallogin",
    "com.usb.right",
})


def is_likely_bundle_name(value: str | None) -> bool:
    """Return True when `value` is syntactically a HarmonyOS reverse-DNS bundle ID."""
    clean = str(value or "").strip()
    if not clean or "." not in clean or any(ch.isspace() for ch in clean):
        return False
    return clean.isascii()


def is_internal_system_bundle(bundle: str) -> bool:
    """Return True for background OS daemons, overlays, or headless system packages."""
    low = (bundle or "").strip().lower()
    if not low:
        return True
    if low.startswith("com.atomicservice.") or low.endswith(_HEADLESS_SYSTEM_BUNDLE_SUFFIXES):
        return True
    if low in _NON_APP_EXACT_BUNDLES:
        return True
    return low.startswith(_INTERNAL_SYSTEM_PREFIXES)


def filter_user_launchable_bundles(installed_apps: list[str] | None) -> list[str]:
    """Return user third-party bundles first, followed by user-facing system UI bundles."""
    if not installed_apps:
        return []
    launchable = [b for b in installed_apps if not is_internal_system_bundle(b)]
    if not launchable:
        return [b for b in installed_apps if not b.startswith("com.atomicservice.")] or list(installed_apps)
    third_party = [b for b in launchable if not b.lower().startswith(("com.huawei.", "com.ohos.", "ohos."))]
    hw_ui = [b for b in launchable if b.lower().startswith(("com.huawei.", "com.ohos.", "ohos."))]
    return third_party + hw_ui


def _extract_app_mention_spans(
    text: str,
    *,
    zh_verb_pattern: str,
    reject_ui_suffixes: bool = False,
) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    seen: set[str] = set()

    def _add(raw_name: str, start: int) -> None:
        clean = raw_name.strip().strip("\"'“”‘’()[]")
        if not clean or len(clean) > 24:
            return
        if clean.lower() in GENERIC_NON_APP_TARGETS or _NON_APP_FRAGMENT_RE.match(clean):
            return
        if reject_ui_suffixes and clean.endswith(_NON_APP_SUFFIXES):
            return
        if clean not in seen:
            seen.add(clean)
            spans.append((start, start + len(raw_name.strip()), clean))

    for m in re.finditer(
        rf"(?:{zh_verb_pattern})\s*(?:[\"“「『']\s*)?([^\s，,。；;、\"”」』']+)",
        text,
    ):
        seg = m.group(1).strip()
        pre_clause = re.split(r"(?:触发|点击|长按|全选|复制|粘贴|输入|然后|接着|之后|随后)", seg, maxsplit=1)[0]
        raw = _LAUNCH_CLAUSE_SPLIT_RE.split(seg, maxsplit=1)[0]
        if _UI_PRE_CLAUSE_END_RE.search(pre_clause) and not any(
            len(k) >= 2 and k not in _NON_APP_SYNONYM_KEYS and pre_clause.lower().startswith(k)
            for k in BILINGUAL_SYNONYMS
        ):
            continue
        _add(raw, m.start(1))

    for m in re.finditer(
        r"\b(?:open|launch|start|switch\s+to|go\s+to)\s+([A-Za-z0-9\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff\s._-]{0,22}?)(?=\s+(?:and|then|to|in|on|for|app)\b|[,.;!?]|$)",
        text,
        re.IGNORECASE,
    ):
        _add(m.group(1), m.start(1))
    return spans


def _extract_app_mentions(
    text: str,
    *,
    zh_verb_pattern: str,
    reject_ui_suffixes: bool = False,
) -> list[str]:
    return [name for _s, _e, name in _extract_app_mention_spans(
        text, zh_verb_pattern=zh_verb_pattern, reject_ui_suffixes=reject_ui_suffixes
    )]


def extract_target_app_names(goal: str) -> list[str]:
    """Extract all explicitly referenced app names (Chinese & English) in mention order."""
    if not goal:
        return []
    verb_spans = _extract_app_mention_spans(
        goal, zh_verb_pattern=r"打开|启动|进入|切换到|回到|分享到|跳转到|在"
    )
    low_goal = goal.lower()
    syn_spans: list[tuple[int, int, str]] = []
    for key in BILINGUAL_SYNONYMS:
        if key in _NON_APP_SYNONYM_KEYS or len(key) < 2:
            continue
        clean = key.strip()
        if not clean:
            continue
        if clean.isascii():
            m = re.search(rf"(?<![a-z0-9]){re.escape(clean)}(?![a-z0-9])", low_goal)
            if m is not None:
                syn_spans.append((m.start(), m.end(), clean))
        else:
            pos = low_goal.find(clean)
            if pos >= 0:
                syn_spans.append((pos, pos + len(clean), clean))

    all_app_keys = {k.strip().lower() for k in BILINGUAL_SYNONYMS if k not in _NON_APP_SYNONYM_KEYS and len(k.strip()) >= 2}
    resolved: list[tuple[int, int, str]] = []
    for s1, e1, n1 in verb_spans:
        low_n1 = n1.lower()
        replaced = False
        if low_n1 not in all_app_keys:
            for s2, e2, n2 in syn_spans:
                if s1 == s2 and low_n1.startswith(n2.lower()) and len(n1) > len(n2):
                    resolved.append((s2, e2, n2))
                    replaced = True
                    break
        if not replaced:
            resolved.append((s1, e1, n1))

    for s2, e2, n2 in syn_spans:
        low_n2 = n2.lower()
        if any(s1 <= s2 and e2 <= e1 and (s1, e1) != (s2, e2) and n1.lower() in all_app_keys for s1, e1, n1 in syn_spans):
            continue
        if not any(n1.lower() == low_n2 for _s, _e, n1 in resolved):
            resolved.append((s2, e2, n2))

    resolved.sort(key=lambda item: (item[0], -len(item[2])))
    out: list[str] = []
    seen_low: set[str] = set()
    for _s, _e, name in resolved:
        low_name = name.lower()
        if low_name not in seen_low:
            seen_low.add(low_name)
            out.append(name)
    return out


def extract_explicit_launch_app_names(goal: str, *, first_clause_only: bool = False) -> list[str]:
    """Extract only apps paired directly with explicit launch/switch verbs (not topic nouns)."""
    if not goal:
        return []
    text = re.split(r"(?:然后|接着|之后|随后|;|；)", goal, maxsplit=1)[0] if first_clause_only else goal
    return _extract_app_mentions(
        text,
        zh_verb_pattern=r"打开|启动|切换到|回到",
        reject_ui_suffixes=True,
    )


def extract_target_app_name(goal: str) -> str | None:
    """Extract primary target app name from Chinese or English goal phrases."""
    names = extract_target_app_names(goal)
    return names[0] if names else None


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
    q_clean = app_query.strip()
    q_low = q_clean.lower()
    for b in installed_apps:
        if b.strip().lower() == q_low:
            return b
    alias_tokens: list[str] = [q_low]
    for key, syns in BILINGUAL_SYNONYMS.items():
        if key == q_low or (key not in _NON_APP_SYNONYM_KEYS and (key in q_low or q_low in key)):
            alias_tokens.extend(s.lower() for s in syns)

    best_bundle: str | None = None
    best_score = 0
    for b in installed_apps:
        b_low = b.lower()
        if is_internal_system_bundle(b):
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
