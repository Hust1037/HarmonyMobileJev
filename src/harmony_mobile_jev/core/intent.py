"""Bilingual natural-language goal intent parsing & HarmonyOS app resolution."""

from __future__ import annotations

import re

from .app_resolver import (
    BILINGUAL_SYNONYMS,
    GENERIC_NON_APP_TARGETS,
    SYSTEM_APP_HINTS,
    extract_explicit_launch_app_names,
    extract_target_app_name,
    extract_target_app_names,
    filter_user_launchable_bundles,
    is_internal_system_bundle,
    is_likely_bundle_name,
    probe_missing_system_bundles,
    resolve_target_app_bundle,
)

_SEARCH_UI_COMPOUNDS_RE = re.compile(
    r"(?:搜索输入框|搜索文本框|输入搜索框|搜索列表页|搜索列表|搜索推荐|搜索记录|搜索页面|搜索界面|"
    r"搜索框|搜索栏|搜索页|搜索结果|搜索建议|搜索浮层|搜索入口|搜索历史|搜索按钮|"
    r"输入框|输入栏|输入法|输入面板|输入内容|检索框|检索栏|查询框|查询栏)"
)
_CLEAR_ONLY_VERB_RE = re.compile(
    r"(?:清空|清除|删掉|删除|移除|去掉|重置|\b(?:clear|delete|remove|erase)\b)",
    re.IGNORECASE,
)
_DIRECT_TYPE_VERB_RE = re.compile(
    r"(?:输入|键入|填写|填入|写入|写进|搜一下|搜一搜|搜索(?!框|栏|页|结果|建议|输入|历史|列表|推荐|记录|界面)|"
    r"查找|查询|发送|\b(?:type|enter|input|search)\b)",
    re.IGNORECASE,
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
    if _CLEAR_ONLY_VERB_RE.search(goal) and not _DIRECT_TYPE_VERB_RE.search(verb_probe):
        return None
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
    unquoted_probe = re.sub(r'["“「『][^"”」』]{1,40}["”」』]', " ", verb_probe)
    zh_m = re.search(
        r"(?:搜索|搜一下|搜一搜|搜(?!索)|查找|查询|输入|填写|填入|发送)(?!框|栏|页|结果|列表|推荐|记录|界面)(?:关键词|商品|内容|文字)?[:：\s]*([^\s，,。；;、\"“「”」』]+)",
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
        if val.endswith(("）", ")")) and not any(ch in val for ch in ("（", "(")):
            val = val.rstrip("）)").strip()
        if (
            val
            and not val.startswith(("框", "栏", "该内容", "剪切板", "剪贴板"))
            and val not in {"索", "寻", "查", "关键词", "关键字", "信息", "数据", "文本", "内容", "列表", "推荐", "界面"}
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


_GENERIC_GOAL_STOP_TERMS: frozenset[str] = frozenset({
    "打开", "启动", "进入", "点击", "点开", "查看", "选择", "选中", "返回", "回到",
    "找到", "看到", "记录", "读取", "提取", "输入", "填写", "填入", "写入", "写进",
    "完成", "汇总", "对比", "记住", "切换", "跳转", "长按",
    "页面", "界面", "屏幕", "内容", "按钮", "选项", "图标", "列表", "文字", "文本",
    "信息", "数据", "时候", "当前", "现在",
    "然后", "接着", "随后", "最后", "分别", "依次", "并且", "以及", "或者", "需要",
    "可以", "这个", "那个", "什么", "怎么", "如何", "是否", "一下", "一个", "一些",
    "第一", "第二", "第三", "首个", "首条", "首项",
    "open", "launch", "start", "click", "tap", "view", "check", "select", "enter",
    "input", "type", "write", "record", "extract", "read", "page",
    "screen", "button", "icon", "list", "item", "items", "the", "and", "then",
    "with", "from", "into", "this", "that", "first", "second", "third", "app",
    "apps", "application",
})


def extract_goal_terms(goal: str) -> set[str]:
    """Extract ASCII tokens and CJK 2-grams (+ full bilingual aliases) for candidate ranking."""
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
    """Detect compound multi-phase goals that benefit from System Two decomposition."""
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

_QUOTED_TARGET_RE = re.compile(r'["“「『]([^"”」』]{1,24})["”」』]')
_MONTH_DAY_TARGET_RE = re.compile(r"(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]?")


def extract_target_literals(text: str) -> list[str]:
    """Extract explicit literal targets (quoted tokens, or day-of-month from dates) from an instruction."""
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
    """Loose, boundary-aware match of an extracted literal against candidate text."""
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
