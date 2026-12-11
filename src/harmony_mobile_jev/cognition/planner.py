"""Explicit Plan-and-Execute task state machine (`PlanState` + `PlanStep`).

Separates high-level multi-phase planning (owned by System Two LLM) from stateless
single-step UI execution (owned by System One Jev):
- Eliminates brittle natural-language regexes for app names, search queries, and counts
- Eliminates temporal subgoal mismatches (e.g., double-BACK after LLM already went back)
- Provides deterministic runtime counting for `LOOP` steps (100% Jev execution, exact stop)
- Routes by universal capability boundary (`NAVIGATE`/`LOOP` -> Jev; `EXTRACT`/`WRITE` -> LLM)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class StepKind(str, Enum):
    LAUNCH = "launch"       # Deterministic app launch via system driver
    NAVIGATE = "navigate"   # UI navigation (tap / scroll / back) — System One (Jev) primary
    INPUT = "input"         # Type known text into a search/input box
    EXTRACT = "extract"     # Read/extract visible screen facts into WorkingMemory — System Two (LLM) primary
    LOOP = "loop"           # Repeat an action rhythm N times — Jev executes, runtime counts deterministically
    WRITE = "write"         # Compose/write synthesized text from WorkingMemory — System Two (LLM) primary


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
    step_budget: int = 4
    attempts: int = 0
    status: str = "pending"  # "pending" | "in_progress" | "done" | "skipped"
    result: str = ""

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
        if self.kind == StepKind.LOOP:
            d["progress"] = f"{self.completed_count}/{self.target_count}"
            if self.wait_sec is not None:
                d["wait_sec"] = self.wait_sec
        if self.result:
            d["result"] = self.result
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
        default_budget = max(4, target_count * 2 + 2) if kind == StepKind.LOOP else 4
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
            step_budget=budget,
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
        self.current_step()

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
        state.current_step()
        return state
