"""Single shared run-state blackboard for the Manager–Jev tight feedback loop.

Replaces the legacy combination of PlanState + LoopState + SystemTwoLease + nav-subgoal
slots with one Mobilerun-style `RunState`:
- Manager owns semantic fields (plan / current_subgoal / memory / progress_summary)
- Runtime owns observations, action history, outcomes, errors and backend health
- The state is the single source of truth; events mirror it for observability/export.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

from ..cognition.planner import PlanStep
from ..cognition.router import WorkingMemory
from ..core.models import NormalizedScreen, StepTrace
from ..execution.guard import NavigationGuard
from .transition_ledger import TransitionLedger


@dataclass
class RunState:
    goal: str
    installed_apps: list[str] = field(default_factory=list)
    expected_app_bundles: set[str] = field(default_factory=set)
    confirmed_non_drift_bundles: set[str] = field(default_factory=set)

    # --- Manager-owned semantic state ---
    plan: str = ""
    previous_plan: str = ""
    current_subgoal: str = ""
    progress_summary: str = ""
    memory: WorkingMemory = field(default_factory=WorkingMemory)
    last_thought: str = ""
    last_answer: str = ""
    pending_input_text: str | None = None

    # --- Runtime-owned observation / execution state ---
    step_number: int = 0
    steps: list[StepTrace] = field(default_factory=list)
    visited_fps: set[str] = field(default_factory=set)
    visited_targets: list[str] = field(default_factory=list)
    previous_screen: NormalizedScreen | None = None
    current_screen: NormalizedScreen | None = None
    action_history: list[dict[str, Any]] = field(default_factory=list)
    action_outcomes: list[bool] = field(default_factory=list)
    summary_history: list[str] = field(default_factory=list)
    error_descriptions: list[str] = field(default_factory=list)
    last_action: dict[str, Any] = field(default_factory=dict)
    last_action_description: str = ""
    transition_ledger: TransitionLedger = field(default_factory=TransitionLedger)

    # --- Safety / watchdog / backend health ---
    nav_guard: NavigationGuard | None = None
    unchanged_streak: int = 0
    consecutive_jev_failures: int = 0
    consecutive_abstains: int = 0
    active_backend: str = "jev"  # "jev" | "llm"
    fallback_locked: bool = False
    fallback_tripped_step: int = 0
    err_to_manager_thresh: int = 2

    # --- External user messages (in-flight intervention) ---
    pending_user_messages: list[dict[str, str]] = field(default_factory=list)

    # --- Checklist mode (Manager checklist + Jev multi-step) state ---
    checklist_mode: bool = False
    initial_bundle: str = ""
    steps_plan: list[PlanStep] = field(default_factory=list)
    final_review_calls: int = 0
    item_escalations: dict[int, int] = field(default_factory=dict)
    item_manager_turns: dict[int, int] = field(default_factory=dict)
    item_llm_owned: set[int] = field(default_factory=set)
    item_lock_steps: dict[int, int] = field(default_factory=dict)
    item_dropped_ids: set[int] = field(default_factory=set)
    observed_texts: list[str] = field(default_factory=list)

    # --- Speculative lookahead pipelining state ---
    speculative_active: bool = False
    speculative_steps_count: int = 0
    speculative_hits: int = 0
    speculative_rollbacks: int = 0

    # --- Telemetry ---
    started_perf: float = field(default_factory=time.perf_counter)
    init_ms: float = 0.0
    session_summary: str = ""
    total_jev_tokens: int = 0
    total_llm_tokens: int = 0
    plan_events: list[dict[str, Any]] = field(default_factory=list)
    jev_records: list[dict[str, Any]] = field(default_factory=list)
    backend_switches: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    last_decision_source: str = ""
    # Keyed by (intent, fingerprint, page_sig, input_text); values are executor_backends.JevRanking.
    # Typed loosely to avoid a run_state <-> executor_backends import cycle.
    jev_ranking_cache: dict[tuple[str, str, str, str], Any] = field(default_factory=dict)

    @property
    def step_count(self) -> int:
        return len(self.steps)

    def error_flag(self) -> bool:
        """True when recent action failures should be escalated into Manager's error_history."""
        if not self.error_descriptions:
            return False
        recent = self.action_outcomes[-self.err_to_manager_thresh :]
        return len(recent) >= self.err_to_manager_thresh and not any(recent)

    def error_history(self, limit: int = 3) -> list[str]:
        if not self.error_flag():
            return []
        return list(self.error_descriptions[-limit:])

    def recent_actions(self, limit: int = 5) -> list[dict[str, Any]]:
        return list(self.action_history[-limit:])

    def add_external_message(self, message: str) -> str:
        msg_id = f"msg-{self.step_number + 1}-{len(self.pending_user_messages)}"
        self.pending_user_messages.append({"id": msg_id, "message": message, "queued_at_step": str(self.step_number)})
        return msg_id

    def drain_external_messages(self) -> list[dict[str, str]]:
        msgs = list(self.pending_user_messages)
        self.pending_user_messages.clear()
        return msgs
