"""Typed, Mobilerun-aligned event stream for the Manager–Executor loop.

Events are grouped the same way as Mobilerun:
- Coordination events (minimal payload used for routing/observation)
- Internal Manager/Executor events (full debugging detail, usage/latency)
- Common events (tool execution, screenshots, UI-state diffs)
- External user-message events (runtime intervention)
- Terminal events (Finalize/Result)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar


@dataclass
class Event:
    """Base class for all runtime events."""

    type: ClassVar[str] = "event"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["type"] = self.type
        return payload


# ---------------------------------------------------------------------------
# Workflow coordination events
# ---------------------------------------------------------------------------
@dataclass
class StartEvent(Event):
    type: ClassVar[str] = "start"
    goal: str = ""
    brain: str = ""
    max_steps: int = 15


@dataclass
class ManagerInputEvent(Event):
    type: ClassVar[str] = "manager_input"
    step: int = 0


@dataclass
class ManagerPlanEvent(Event):
    type: ClassVar[str] = "manager_plan"
    step: int = 0
    plan: str = ""
    current_subgoal: str = ""
    thought: str = ""
    answer: str = ""
    success: bool | None = None


@dataclass
class ExecutorInputEvent(Event):
    type: ClassVar[str] = "executor_input"
    step: int = 0
    current_subgoal: str = ""
    backend: str = "jev"


@dataclass
class ExecutorResultEvent(Event):
    type: ClassVar[str] = "executor_result"
    step: int = 0
    action: dict[str, Any] = field(default_factory=dict)
    outcome: bool = False
    error: str = ""
    summary: str = ""
    backend: str = "jev"


@dataclass
class FinalizeEvent(Event):
    type: ClassVar[str] = "finalize"
    success: bool = False
    reason: str = ""
    duration_ms: float = 0.0


@dataclass
class ResultEvent(Event):
    type: ClassVar[str] = "result"
    success: bool = False
    reason: str = ""
    steps: int = 0
    duration_ms: float = 0.0
    structured_output: Any = None


# ---------------------------------------------------------------------------
# Manager internal events
# ---------------------------------------------------------------------------
@dataclass
class ManagerContextEvent(Event):
    type: ClassVar[str] = "manager_context"
    step: int = 0


@dataclass
class ManagerResponseEvent(Event):
    type: ClassVar[str] = "manager_response"
    step: int = 0
    response: str = ""
    usage: dict[str, Any] = field(default_factory=dict)


@dataclass
class ManagerPlanDetailsEvent(Event):
    type: ClassVar[str] = "manager_plan_details"
    step: int = 0
    plan: str = ""
    subgoal: str = ""
    thought: str = ""
    answer: str = ""
    memory_update: str = ""
    progress_summary: str = ""
    success: bool | None = None
    full_response: str = ""


# ---------------------------------------------------------------------------
# Executor / Jev internal events
# ---------------------------------------------------------------------------
@dataclass
class ExecutorContextEvent(Event):
    type: ClassVar[str] = "executor_context"
    step: int = 0
    subgoal: str = ""
    backend: str = "jev"


@dataclass
class JevRequestEvent(Event):
    type: ClassVar[str] = "jev_request"
    step: int = 0
    subgoal: str = ""
    candidate_count: int = 0
    action_whitelist: list[str] = field(default_factory=list)
    request_id: str = ""


@dataclass
class JevResponseEvent(Event):
    type: ClassVar[str] = "jev_response"
    step: int = 0
    action: str = ""
    target: str = ""
    confidence: float = 0.0
    abstain: bool = False
    abstain_reason: str = ""
    selected_label: str = ""
    latency_ms: float = 0.0
    model: str = ""
    input_tokens: int = 0
    server_latency_ms: float | None = None


@dataclass
class ExecutorActionEvent(Event):
    type: ClassVar[str] = "executor_action"
    step: int = 0
    action_json: dict[str, Any] = field(default_factory=dict)
    thought: str = ""
    description: str = ""
    backend: str = "jev"


@dataclass
class ExecutorActionResultEvent(Event):
    type: ClassVar[str] = "executor_action_result"
    step: int = 0
    action: dict[str, Any] = field(default_factory=dict)
    success: bool = False
    error: str = ""
    summary: str = ""
    backend: str = "jev"


@dataclass
class BackendFallbackEvent(Event):
    type: ClassVar[str] = "backend_fallback"
    step: int = 0
    from_backend: str = "jev"
    to_backend: str = "llm"
    reason: str = ""


@dataclass
class RetryEvent(Event):
    type: ClassVar[str] = "retry"
    step: int = 0
    scope: str = "executor"
    attempt: int = 1
    reason: str = ""


@dataclass
class ErrorEvent(Event):
    type: ClassVar[str] = "error"
    step: int = 0
    scope: str = "executor"
    error: str = ""


# ---------------------------------------------------------------------------
# Common events
# ---------------------------------------------------------------------------
@dataclass
class ToolExecutionEvent(Event):
    type: ClassVar[str] = "tool_execution"
    step: int = 0
    tool_name: str = ""
    tool_args: dict[str, Any] = field(default_factory=dict)
    success: bool = False
    summary: str = ""


@dataclass
class ScreenshotEvent(Event):
    type: ClassVar[str] = "screenshot"
    step: int = 0
    path: str = ""


@dataclass
class UIStateDiffEvent(Event):
    type: ClassVar[str] = "ui_state_diff"
    step: int = 0
    bundle: str = ""
    fingerprint: str = ""
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# External user messages / terminal budget events
# ---------------------------------------------------------------------------
@dataclass
class ExternalUserMessageAppliedEvent(Event):
    type: ClassVar[str] = "external_user_message_applied"
    message_ids: list[str] = field(default_factory=list)
    consumer: str = "manager"
    step_number: int = 0


@dataclass
class ExternalUserMessageDroppedEvent(Event):
    type: ClassVar[str] = "external_user_message_dropped"
    message_ids: list[str] = field(default_factory=list)
    reason: str = ""
    step_number: int = 0


@dataclass
class StepBudgetExhaustedEvent(Event):
    type: ClassVar[str] = "step_budget_exhausted"
    step: int = 0
    max_steps: int = 0


# ---------------------------------------------------------------------------
# Checklist mode events (manager checklist + Jev multi-step execution)
# ---------------------------------------------------------------------------
@dataclass
class ChecklistCreatedEvent(Event):
    type: ClassVar[str] = "checklist_created"
    step: int = 0
    items: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ChecklistUpdatedEvent(Event):
    type: ClassVar[str] = "checklist_updated"
    step: int = 0
    added_ids: list[int] = field(default_factory=list)
    kept_ids: list[int] = field(default_factory=list)
    dropped_ids: list[int] = field(default_factory=list)
    reopened_ids: list[int] = field(default_factory=list)


@dataclass
class ChecklistItemTickedEvent(Event):
    type: ClassVar[str] = "checklist_item_ticked"
    step: int = 0
    item_id: int = 0
    rule_type: str = ""
    evidence: str = ""


@dataclass
class ChecklistItemEscalatedEvent(Event):
    type: ClassVar[str] = "checklist_item_escalated"
    step: int = 0
    item_id: int = 0
    reason: str = ""
    attempts: int = 0
    escalations: int = 0
    owned: bool = False


@dataclass
class TickRuleRejectedEvent(Event):
    type: ClassVar[str] = "tick_rule_rejected"
    step: int = 0
    item_id: int = 0
    reason: str = ""


@dataclass
class MismatchBlockedEvent(Event):
    type: ClassVar[str] = "mismatch_blocked"
    step: int = 0
    item_id: int = 0
    chosen_index: int | None = None
    chosen_label: str = ""
    matched_candidates: int = 0


@dataclass
class MismatchFallbackEvent(Event):
    """Jev's own ranking re-picked a word-matching target; no Manager escalation happened."""

    type: ClassVar[str] = "mismatch_fallback"
    step: int = 0
    item_id: int = 0
    from_index: int | None = None
    to_index: int | None = None
    to_label: str = ""
    probability: float = 0.0


@dataclass
class DangerBlockedEvent(Event):
    type: ClassVar[str] = "danger_blocked"
    step: int = 0
    item_id: int = 0
    policy: str = "block"
    keyword: str = ""
    target_label: str = ""


@dataclass
class StepLatencyEvent(Event):
    type: ClassVar[str] = "step_latency"
    step: int = 0
    observe_ms: float = 0.0
    dump_ms: float = 0.0
    normalize_ms: float = 0.0
    decide_ms: float = 0.0
    execute_ms: float = 0.0
    sleep_ms: float = 0.0
    backend: str = ""
    decision_source: str = ""
    escalation: str = ""


# Speculative pipelining events live in `speculative_events.py` and are re-exported here.
from .speculative_events import (  # noqa: E402
    SpeculativeBarrierEvent,
    SpeculativeJoinedEvent,
    SpeculativeRollbackEvent,
    SpeculativeStartedEvent,
    SpeculativeStepEvent,
)

__all__ = [
    "BackendFallbackEvent", "ChecklistCreatedEvent", "ChecklistItemEscalatedEvent",
    "ChecklistItemTickedEvent", "ChecklistUpdatedEvent", "DangerBlockedEvent",
    "ErrorEvent", "Event", "ExecutorActionEvent", "ExecutorActionResultEvent",
    "ExecutorContextEvent", "ExecutorInputEvent", "ExecutorResultEvent",
    "ExternalUserMessageAppliedEvent", "ExternalUserMessageDroppedEvent",
    "FinalizeEvent", "JevRequestEvent", "JevResponseEvent",
    "ManagerContextEvent", "ManagerInputEvent", "ManagerPlanDetailsEvent",
    "ManagerPlanEvent", "ManagerResponseEvent", "MismatchBlockedEvent",
    "MismatchFallbackEvent", "ResultEvent", "RetryEvent", "ScreenshotEvent",
    "SpeculativeBarrierEvent", "SpeculativeJoinedEvent", "SpeculativeRollbackEvent",
    "SpeculativeStartedEvent", "SpeculativeStepEvent", "StartEvent",
    "StepBudgetExhaustedEvent", "StepLatencyEvent", "TickRuleRejectedEvent",
    "ToolExecutionEvent", "UIStateDiffEvent",
]
