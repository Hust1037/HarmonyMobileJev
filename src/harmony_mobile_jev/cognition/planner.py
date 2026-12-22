"""Explicit Plan-and-Execute task state machine (`PlanState` + `PlanStep`).

Separates high-level multi-phase planning (owned by System Two LLM) from stateless
single-step UI execution (owned by System One Jev):
- Eliminates brittle natural-language regexes for app names, search queries, and counts
- Eliminates temporal subgoal mismatches (e.g., double-BACK after LLM already went back)
- Provides deterministic runtime counting for `LOOP` steps (100% Jev execution, exact stop)
- Routes by universal capability boundary (`NAVIGATE`/`LOOP` -> Jev; `EXTRACT`/`WRITE` -> LLM)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

# Universal meta-placeholder patterns (not tied to any specific app) that planners
# sometimes fabricate when a dynamic input slot is not yet known.
_PLACEHOLDER_INPUT_RE = re.compile(
    r"^(?:"
    r"(?:商品|搜索|目标|待输入|待确认|未知|动态)?(?:关键词|关键字|内容|文本|数据|信息|名称|词)"
    r"|(?:从|来自)?(?:备忘录|剪切板|剪贴板|上一步|记忆)(?:中|里)?(?:的)?.*$"
    r"|(?:keyword|query|search\s*term|placeholder|clipboard|from\s+notes?|tbd|xxx)"
    r"|<[^>]{1,30}>|\[[^\]]{1,30}\]"
    r")$",
    re.IGNORECASE,
)


_KEYBOARD_TYPE_CUE_RE = re.compile(
    r"(?:输入框|搜索框|文本框|编辑器|正文|键入|粘贴|填写|填入|写进|写入|输入[“\"「]|"
    r"search\s*box|text\s*field|editor|type\b|paste\b|enter\s+text)",
    re.IGNORECASE,
)
_UI_SELECTION_CUE_RE = re.compile(
    r"(?:日历|日期|入住|离店|时间段|筛选|排序|星级|评分|价格区间|价位|开关|单选|复选|多选|"
    r"勾选|标签页|频道|picker|calendar|date|filter|sort|toggle|checkbox|radio|switch)",
    re.IGNORECASE,
)
_RELATIVE_PICKER_VALUE_RE = re.compile(
    r"^(?:今天|明天|后天|大后天|本?周[一二三四五六日天末]|下周[一二三四五六日天末]|"
    r"上?个月|下个月|\d{1,2}月\d{1,2}日?|\d{4}[-/]\d{1,2}[-/]\d{1,2}|"
    r"[¥￥]?\d+\s*[-~到至]\s*[¥￥]?\d+|"
    r"(?:价格|距离|评分|销量)?(?:从低到高|从高到低|优先|最低|最高)|"
    r"(?:仅看|只看|启用|开启|关闭|打开|允许|同意|拒绝).*)$",
    re.IGNORECASE,
)
_PICKER_ACTION_VERB_RE = re.compile(
    r"(?:选择|点选|勾选|切换|挑选|选中|select|choose|pick|toggle)",
    re.IGNORECASE,
)


def is_non_keyboard_selection_step(intent: str, input_text: str | None = None) -> bool:
    """Return True when an `input` candidate actually represents a UI picker/filter/radio selection."""
    intent_clean = (intent or "").strip()
    txt_clean = (input_text or "").strip()
    if txt_clean and _RELATIVE_PICKER_VALUE_RE.match(txt_clean):
        return True
    has_type_cue = bool(_KEYBOARD_TYPE_CUE_RE.search(intent_clean))
    if _UI_SELECTION_CUE_RE.search(intent_clean) and not has_type_cue:
        return True
    if _PICKER_ACTION_VERB_RE.search(intent_clean) and not has_type_cue:
        # Preserve genuine search-input steps whose intent literally quotes the search keyword
        if not (txt_clean and re.search(rf'["“「『]{re.escape(txt_clean)}["”」』]', intent_clean)):
            return True
    return False


def is_ungrounded_placeholder_text(
    text: str | None,
    goal: str,
    memory_items: list[str] | None = None,
) -> bool:
    """Return True when `text` is a meta-placeholder rather than a literal grounded value."""
    if not text or not text.strip():
        return True
    clean = text.strip()
    # Explicitly quoted in user goal -> always treat as literal user-requested string
    if re.search(rf'["“「『]{re.escape(clean)}["”」』]', goal):
        return False
    if _PLACEHOLDER_INPUT_RE.match(clean):
        return True
    # If the string literally appears in goal or accumulated WorkingMemory, it is grounded
    if clean.lower() in goal.lower():
        return False
    if memory_items and any(clean.lower() in m.lower() for m in memory_items):
        return False
    # If goal clearly involves dynamic cross-step retrieval, an ungrounded free-form input_text
    # not present in goal/memory is likely a planner guess -> defer to System Two WRITE.
    has_dynamic_source = bool(
        re.search(r"(?:复制|粘贴|剪切板|剪贴板|读取|获取|记录|提取|copy|paste|clipboard|extract)", goal, re.IGNORECASE)
    )
    if has_dynamic_source and len(clean) >= 2:
        return True
    return False


class StepKind(str, Enum):
    LAUNCH = "launch"       # Deterministic app launch via system driver
    NAVIGATE = "navigate"   # UI navigation (tap / scroll / back) — System One (Jev) primary
    INPUT = "input"         # Type known text into a search/input box
    GESTURE = "gesture"     # Long-press / drag / select-all / copy — System Two (LLM) primary
    WAIT = "wait"           # Passive stay / settle / observe screen — deterministic WAIT
    EXTRACT = "extract"     # Read/extract visible screen facts into WorkingMemory — System Two (LLM) primary
    LOOP = "loop"           # Repeat an action rhythm N times — Jev executes, runtime counts deterministically
    WRITE = "write"         # Compose/write synthesized text from WorkingMemory — System Two (LLM) primary


EXECUTOR_ROUTES: frozenset[str] = frozenset({"auto", "jev", "llm"})


@dataclass
class PlanStep:
    id: int
    kind: StepKind
    intent: str
    target_app: str | None = None
    input_text: str | None = None
    target_count: int = 1
    completed_count: int = 0
    wait_sec: float | None = None
    done_when: str = ""
    was_placeholder_input: bool = False
    step_budget: int = 4
    attempts: int = 0
    extensions_used: int = 0
    status: str = "pending"  # "pending" | "in_progress" | "done" | "skipped"
    result: str = ""
    # --- Checklist mode (manager_loop checklist) fields ---
    executor: str = "auto"  # "auto" | "jev" | "llm"
    tick_rule: dict[str, Any] | None = None
    ticked_at_step: int | None = None
    tick_evidence: str = ""
    tick_baseline_fp: str = ""
    tick_baseline_sig: str = ""
    activated_at_step: int | None = None

    def grant_budget_extension(self, extra: int = 3, max_extensions: int = 2) -> bool:
        """Grant Jev a fresh attempt window after LLM rescue so control does not stay latched."""
        if self.extensions_used >= max_extensions:
            return False
        self.extensions_used += 1
        self.step_budget = max(self.step_budget, self.attempts) + max(1, extra)
        return True

    def to_compact_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "kind": self.kind.value,
            "intent": self.intent,
            "status": self.status,
        }
        if self.target_app:
            d["target_app"] = self.target_app
        if self.input_text:
            d["input_text"] = self.input_text
        if self.executor != "auto":
            d["executor"] = self.executor
        if self.kind == StepKind.LOOP:
            d["progress"] = f"{self.completed_count}/{self.target_count}"
            if self.wait_sec is not None:
                d["wait_sec"] = self.wait_sec
        if self.wait_sec is not None and self.kind != StepKind.LOOP:
            d["wait_sec"] = self.wait_sec
        if self.done_when:
            d["done_when"] = self.done_when
        if self.result:
            d["result"] = self.result
        if self.tick_rule is not None:
            d["tick_rule"] = self.tick_rule
        if self.ticked_at_step is not None:
            d["ticked_at_step"] = self.ticked_at_step
        if self.tick_evidence:
            d["tick_evidence"] = self.tick_evidence
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any], default_id: int) -> PlanStep:
        raw_kind = str(raw.get("kind", "navigate")).strip().lower()
        try:
            kind = StepKind(raw_kind)
        except ValueError:
            kind = StepKind.NAVIGATE

        intent = str(raw.get("intent") or raw.get("description") or "").strip()[:140]
        target_app = str(raw.get("target_app") or "").strip() or None
        input_text = str(raw.get("input_text") or "").strip() or None
        raw_executor = str(raw.get("executor") or "auto").strip().lower()
        executor = raw_executor if raw_executor in EXECUTOR_ROUTES else "auto"
        if kind == StepKind.INPUT and is_non_keyboard_selection_step(intent, input_text):
            kind = StepKind.NAVIGATE
            input_text = None
        try:
            target_count = max(1, min(int(raw.get("target_count") or 1), 30))
        except (TypeError, ValueError):
            target_count = 1
        wait_sec: float | None = None
        if raw.get("wait_sec") not in (None, ""):
            try:
                wait_sec = min(max(float(raw["wait_sec"]), 0.01), 15.0)
            except (TypeError, ValueError):
                wait_sec = None
        default_budget = (
            max(4, target_count * 2 + 2)
            if kind == StepKind.LOOP
            else (6 if kind == StepKind.NAVIGATE else 4)
        )
        try:
            budget = max(2, min(int(raw.get("step_budget") or default_budget), 20))
        except (TypeError, ValueError):
            budget = default_budget

        return cls(
            id=int(raw.get("id") or default_id),
            kind=kind,
            intent=intent or f"{kind.value} step {default_id}",
            target_app=target_app,
            input_text=input_text,
            target_count=target_count,
            wait_sec=wait_sec,
            done_when=str(raw.get("done_when") or "").strip()[:60],
            step_budget=budget,
            executor=executor,
        )


@dataclass
class PlanState:
    """Ordered structured task plan shared across Planner (LLM) and Executor (Jev)."""

    goal: str
    steps: list[PlanStep] = field(default_factory=list)
    planned_by_llm: bool = False

    def current_step(self) -> PlanStep | None:
        for st in self.steps:
            if st.status == "in_progress":
                return st
        for st in self.steps:
            if st.status == "pending":
                st.status = "in_progress"
                return st
        return None

    def advance_current(self, result: str = "") -> PlanStep | None:
        cur = self.current_step()
        if cur is not None:
            cur.status = "done"
            if result:
                cur.result = result[:140]
        return self.current_step()

    def skip_current(self) -> PlanStep | None:
        cur = self.current_step()
        if cur is not None:
            cur.status = "skipped"
        return self.current_step()

    def replace_remaining(self, new_steps: list[PlanStep]) -> None:
        """Replace pending/in-progress steps during dynamic replan while preserving completed history."""
        done_steps = [s for s in self.steps if s.status in {"done", "skipped"}]
        next_id = len(done_steps) + 1
        normalized: list[PlanStep] = []
        for idx, st in enumerate(new_steps):
            st.id = next_id + idx
            st.status = "pending"
            normalized.append(st)
        self.steps = done_steps + normalized
        self.ground_input_steps(goal=self.goal)
        self.current_step()

    def ground_input_steps(
        self,
        *,
        goal: str,
        memory_items: list[str] | None = None,
        text_bindings: dict[str, str] | None = None,
    ) -> None:
        """Ground INPUT steps via explicit text_bindings, or convert ungrounded placeholders to WRITE."""
        for st in self.steps:
            if st.status in {"done", "skipped"}:
                continue
            needs_grounding = (
                st.kind == StepKind.INPUT
                and is_ungrounded_placeholder_text(st.input_text, goal, memory_items)
            ) or (st.kind == StepKind.WRITE and st.was_placeholder_input and not st.input_text)
            if needs_grounding:
                bound = None
                if text_bindings:
                    intent_low = st.intent.lower()
                    for slot, val in text_bindings.items():
                        if slot and val and slot.lower() in intent_low:
                            bound = val
                            break
                    if bound is None and len(text_bindings) == 1:
                        bound = next(iter(text_bindings.values()))
                if bound:
                    st.kind = StepKind.INPUT
                    st.input_text = bound[:120]
                elif st.kind == StepKind.INPUT:
                    st.was_placeholder_input = True
                    st.input_text = None
                    st.kind = StepKind.WRITE

    def record_loop_iteration(self) -> bool:
        """Deterministically increment completed_count on an active LOOP step.

        Returns True if the loop step just completed all target_count iterations.
        """
        cur = self.current_step()
        if cur is None or cur.kind != StepKind.LOOP:
            return False
        cur.completed_count += 1
        if cur.completed_count >= cur.target_count:
            cur.status = "done"
            cur.result = f"已完成 {cur.completed_count}/{cur.target_count} 次循环"
            self.current_step()
            return True
        return False

    def all_done(self) -> bool:
        return bool(self.steps) and all(s.status in {"done", "skipped"} for s in self.steps)

    def expected_apps(self) -> set[str]:
        return {s.target_app for s in self.steps if s.target_app}

    def collected_results(self) -> list[str]:
        return [s.result for s in self.steps if s.status == "done" and s.result]

    def to_compact_list(self) -> list[dict[str, Any]]:
        return [s.to_compact_dict() for s in self.steps]

    @classmethod
    def from_raw_plan(
        cls,
        goal: str,
        raw_steps: list[dict[str, Any]],
        *,
        planned_by_llm: bool = True,
    ) -> PlanState:
        parsed = [
            PlanStep.from_dict(item, default_id=idx + 1)
            for idx, item in enumerate(raw_steps)
            if isinstance(item, dict)
        ]
        state = cls(goal=goal, steps=parsed, planned_by_llm=planned_by_llm)
        state.ground_input_steps(goal=goal)
        state.current_step()
        return state
