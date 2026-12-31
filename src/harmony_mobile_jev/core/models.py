"""Core typed data structures for harmony-mobile-jev."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


@dataclass(frozen=True)
class Bounds:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[int, int]:
        return ((self.left + self.right) // 2, (self.top + self.bottom) // 2)

    def to_str(self) -> str:
        return f"[{self.left},{self.top}][{self.right},{self.bottom}]"


@dataclass
class SanitizerAlert:
    rule_id: str
    severity: str  # "HIGH" | "MEDIUM"
    element_index: int | None
    snippet: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ActionType(str, Enum):
    OPEN_APP = "OPEN_APP"
    TAP = "TAP"
    LONG_PRESS = "LONG_PRESS"
    TYPE_TEXT = "TYPE_TEXT"
    PRESS_ENTER = "PRESS_ENTER"
    SCROLL_DOWN = "SCROLL_DOWN"
    SCROLL_UP = "SCROLL_UP"
    SWIPE_LEFT = "SWIPE_LEFT"
    SWIPE_RIGHT = "SWIPE_RIGHT"
    BACK = "BACK"
    HOME = "HOME"
    WAIT = "WAIT"
    DONE = "DONE"


@dataclass
class AgentAction:
    action: ActionType
    target_index: int | None = None
    tap_xy: tuple[int, int] | None = None
    text: str | None = None
    bundle_name: str | None = None
    ability_name: str | None = None
    submit: bool = False
    confidence: float = 1.0
    source: str = "jev"  # "jev" | "llm" | "rule" | "scripted_probe" | "guard"
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = {
            "action": self.action.value,
            "target_index": self.target_index,
            "tap_xy": list(self.tap_xy) if self.tap_xy else None,
            "text": self.text,
            "bundle_name": self.bundle_name,
            "ability_name": self.ability_name,
            "confidence": round(self.confidence, 4),
            "source": self.source,
            "note": self.note,
        }
        if self.submit:
            d["submit"] = True
        return d


@dataclass
class JevChoiceResult:
    choice: str
    probabilities: dict[str, float]
    confidence: float


@dataclass
class JevNoulResult:
    noul: float  # Calibrated probability in [0.0, 1.0]


@dataclass
class JevScoreResult:
    score: float
    probabilities: dict[str, float]
    confidence: float


@dataclass
class JevResponse:
    model: str
    choices: dict[str, JevChoiceResult] = field(default_factory=dict)
    nouls: dict[str, JevNoulResult] = field(default_factory=dict)
    scores: dict[str, JevScoreResult] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    server_latency_ms: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class ComplianceFinding:
    step: int
    category: str
    severity: str  # "HIGH" | "MEDIUM" | "LOW"
    probability: float
    evidence: str
    rule_ref: str  # e.g. "华为应用市场审核指南 7.5 / 工信部26号文"
    screenshot_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def format_screen_dump_lines(screen: NormalizedScreen, max_elements: int = 80) -> list[str]:
    """Extract compact per-element dump lines (`[0] Button(click) ...`) for step logs/traces."""
    raw = screen.to_prompt_state(max_elements=max_elements, max_text_len=64)
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip().startswith("[")]
    return lines


@dataclass
class StepTrace:
    step: int
    timestamp: str
    screen_fingerprint: str
    foreground_bundle: str
    element_count: int
    action: AgentAction
    executed: bool
    observe_ms: float
    decide_ms: float
    execute_ms: float
    server_decide_ms: float | None = None
    jev_input_tokens: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    jev_nouls: dict[str, float] = field(default_factory=dict)
    sanitizer_alerts: list[SanitizerAlert] = field(default_factory=list)
    screenshot_path: str | None = None
    error: str | None = None
    target_label: str = ""
    owner: str = ""
    screen_dump: list[str] = field(default_factory=list)
    inspector: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "step": self.step,
            "timestamp": self.timestamp,
            "screen_fingerprint": self.screen_fingerprint,
            "foreground_bundle": self.foreground_bundle,
            "element_count": self.element_count,
            "target_label": self.target_label,
            "screen_dump": self.screen_dump,
            "action": self.action.to_dict(),
            "owner": self.owner or self.action.source,
            "executed": self.executed,
            "latency_ms": {
                "observe": round(self.observe_ms, 1),
                "decide": round(self.decide_ms, 1),
                "server_decide": round(self.server_decide_ms, 1) if self.server_decide_ms is not None else None,
                "execute": round(self.execute_ms, 1),
            },
            "jev_input_tokens": self.jev_input_tokens,
            "llm_input_tokens": self.llm_input_tokens,
            "llm_output_tokens": self.llm_output_tokens,
            "jev_nouls": {k: round(v, 4) for k, v in self.jev_nouls.items()},
            "sanitizer_alerts": [a.to_dict() for a in self.sanitizer_alerts],
            "screenshot_path": self.screenshot_path,
            "error": self.error,
        }
        if self.inspector:
            out["inspector"] = self.inspector
        return out


@dataclass
class RunResult:
    mode: str  # "goal" | "audit"
    goal: str
    success: bool
    stop_reason: str
    brain: str = "jev"  # "jev" | "llm" | "hybrid"
    steps: list[StepTrace] = field(default_factory=list)
    findings: list[ComplianceFinding] = field(default_factory=list)
    visited_screens: int = 0
    total_input_tokens: int = 0
    total_llm_tokens: int = 0
    avg_decide_ms: float = 0.0
    avg_server_decide_ms: float | None = None
    total_duration_ms: float = 0.0
    timing_breakdown: dict[str, Any] = field(default_factory=dict)
    trace_jsonl_path: str | None = None
    report_html_path: str | None = None
    plan_events: list[dict[str, Any]] = field(default_factory=list)
    final_plan: list[dict[str, Any]] = field(default_factory=list)
    memory_snapshot: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = {
            "mode": self.mode,
            "brain": self.brain,
            "goal": self.goal,
            "success": self.success,
            "stop_reason": self.stop_reason,
            "total_steps": len(self.steps),
            "visited_screens": self.visited_screens,
            "total_input_tokens": self.total_input_tokens,
            "total_llm_tokens": self.total_llm_tokens,
            "avg_decide_ms": round(self.avg_decide_ms, 1),
            "avg_server_decide_ms": round(self.avg_server_decide_ms, 1) if self.avg_server_decide_ms is not None else None,
            "total_duration_ms": round(self.total_duration_ms, 1),
            "total_duration_sec": round(self.total_duration_ms / 1000.0, 2),
            "findings": [f.to_dict() for f in self.findings],
            "steps": [s.to_dict() for s in self.steps],
            "trace_jsonl_path": self.trace_jsonl_path,
            "report_html_path": self.report_html_path,
        }
        if self.final_plan:
            out["final_plan"] = self.final_plan
        if self.memory_snapshot:
            out["memory"] = self.memory_snapshot
        if self.plan_events:
            out["plan_events"] = self.plan_events
        if self.metrics:
            out["metrics"] = self.metrics
        if self.timing_breakdown:
            out["timing_breakdown"] = self.timing_breakdown
        return out


from .screen import (  # noqa: E402
    _GENERIC_JEV_NODE_TYPES,
    NormalizedScreen,
    UIElement,
    _is_synthetic_element_id,
    compact_pipe_text,
    compute_page_signature,
)

__all__ = [
    "ActionType",
    "AgentAction",
    "Bounds",
    "ComplianceFinding",
    "JevChoiceResult",
    "JevNoulResult",
    "JevResponse",
    "JevScoreResult",
    "NormalizedScreen",
    "RunResult",
    "SanitizerAlert",
    "StepTrace",
    "format_screen_dump_lines",
    "UIElement",
    "_GENERIC_JEV_NODE_TYPES",
    "_is_synthetic_element_id",
    "compact_pipe_text",
    "compute_page_signature",
]
