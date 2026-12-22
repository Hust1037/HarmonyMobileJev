"""Async speculative pipelining events (Design 2: fast Jev ahead of Manager LLM)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from .events import Event


@dataclass
class SpeculativeStartedEvent(Event):
    type: ClassVar[str] = "speculative_started"
    step: int = 0
    reason: str = "init"
    budget: int = 0
    provisional_intent: str = ""


@dataclass
class SpeculativeStepEvent(Event):
    type: ClassVar[str] = "speculative_step"
    step: int = 0
    action: str = ""
    target_index: int | None = None
    target_label: str = ""
    backend: str = "jev"


@dataclass
class SpeculativeBarrierEvent(Event):
    type: ClassVar[str] = "speculative_barrier"
    step: int = 0
    reason: str = ""
    action: str = ""
    target_label: str = ""


@dataclass
class SpeculativeJoinedEvent(Event):
    type: ClassVar[str] = "speculative_joined"
    step: int = 0
    outcome: str = "hit"  # "hit" | "miss" | "done" | "error"
    llm_wall_ms: float = 0.0
    blocking_wait_ms: float = 0.0
    overlap_saved_ms: float = 0.0
    replayed_ticks: int = 0


@dataclass
class SpeculativeRollbackEvent(Event):
    type: ClassVar[str] = "speculative_rollback"
    step: int = 0
    reason: str = ""
    rollback_steps: int = 0
    target_fingerprint: str = ""


__all__ = [
    "SpeculativeBarrierEvent",
    "SpeculativeJoinedEvent",
    "SpeculativeRollbackEvent",
    "SpeculativeStartedEvent",
    "SpeculativeStepEvent",
]
