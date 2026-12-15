# HarmonyMobileJev Architecture Specification

HarmonyMobileJev follows a strict **layered Clean Architecture** with a unidirectional dependency DAG, separating HarmonyOS NEXT perception, Dual-System cognition (System One Jev + System Two LLM/VLM), validated device execution, orchestration runtime, and observability.

---

## 1. Layered Dependency DAG

```mermaid
flowchart TD
    CLI["cli/ (hmjev / hmrun)"] --> RUNTIME["runtime/ (agent, goal_runner, audit_runner)"]
    CLI --> REPORTING["reporting/ (console, reporter)"]
    RUNTIME --> PERCEPTION["perception/ (ui_normalizer, grid_overlay, ocr_extractor)"]
    RUNTIME --> COGNITION["cognition/ (jev_client, llm_client, router, criteria)"]
    RUNTIME --> EXECUTION["execution/ (executor, drivers/)"]
    RUNTIME --> REPORTING
    PERCEPTION --> CORE["core/ (models, config, intent)"]
    COGNITION --> CORE
    EXECUTION --> CORE
    REPORTING --> CORE
```

### Layer Responsibilities & Boundaries

| Layer | Package | Responsibility | Allowed Internal Dependencies |
| :--- | :--- | :--- | :--- |
| **Core** | `harmony_mobile_jev.core` | Typed domain models (`UIElement`, `NormalizedScreen`, `AgentAction`, `RunResult`), config precedence (`~/.hmjev/config.json` + `.env`), bilingual intent & app extraction | Stdlib only |
| **Perception** | `harmony_mobile_jev.perception` | ArkUI `dumpLayout` normalization, status-bar/Live-Window & multi-tab container pruning, L1 deterministic anti-forged-policy sanitizer, pure-vision grid overlay, OCR screen synthesis | `core` |
| **Cognition** | `harmony_mobile_jev.cognition` | System One (`TypeSafeJevClient`), System Two (`GenerativeLLMClient`), `EscalationRouter`, `WorkingMemory`, `SystemTwoLease`, `jev-tree` 2-stage spatial bucketing & 32K token budget compaction | `core` |
| **Execution** | `harmony_mobile_jev.execution` | `ActionExecutor` (freshness validation + typed gesture dispatch) & `HarmonyDriver` implementations (`HdcUitestDriver`, `HmDriver2Adapter`, `MockHarmonyDriver`) | `core` |
| **Reporting** | `harmony_mobile_jev.reporting` | Mobilerun-style streaming terminal console (`MobilerunConsole`) & self-contained HTML/JSONL/JSON artifact writers | `core` |
| **Runtime** | `harmony_mobile_jev.runtime` | `HarmonyMobileJevAgent` facade, `goal_runner` (natural-language automation), `audit_runner` (deterministic privacy-reject probes + parallel Jev Noul + LLM compliance audit) | `core`, `perception`, `cognition`, `execution`, `reporting` |
| **CLI** | `harmony_mobile_jev.cli` | Argument parsing, subcommands (`run`, `audit`, `ping`, `status`, `configure`, `devices`, `dump`), auto-brain & vision flag resolution | All layers |

---

## 2. Plan-and-Execute Dual-System Architecture (v2)

Instead of ad-hoc regex rules and reactive threshold patches, v2 enforces **three universal invariants** across arbitrary apps and task structures:

```mermaid
sequenceDiagram
    participant Dev as HarmonyOS Device
    participant Per as Perception (L1 Sanitizer)
    participant Plan as PlanState + NavigationGuard
    participant S1 as System One (Jev Executor)
    participant S2 as System Two (LLM Planner)
    participant Exe as ActionExecutor

    Note over S2,Plan: Stage 0: Upfront Planner decomposes goal + installed_apps into typed PlanSteps
    S2->>Plan: PlanStep[LAUNCH | NAVIGATE | INPUT | EXTRACT | LOOP | WRITE]

    loop Each Step
        Dev->>Per: dumpLayout() + foreground ability
        Per->>Plan: NormalizedScreen (pruned & sanitized) + update app root/depth
        alt StepKind == LAUNCH
            Plan->>Exe: Deterministic driver.start_app(target_app) (0 tokens)
        else StepKind in {EXTRACT, WRITE} or Checkpoint
            Plan->>S2: PlanState + WorkingMemory + Screen
            S2-->>Plan: Action + step_status(done|in_progress) + step_result + memory
        else StepKind in {NAVIGATE, INPUT, LOOP}
            Plan->>S1: Focused atomic PlanStep.intent + WorkingMemory summary
            alt Jev Confident & Within Step Budget
                S1-->>Plan: Fast Action (System One)
            else 3-Signal Escalation (Uncertainty / Watchdog / Visual Fallback)
                Plan->>S2: Escalation reasons + PlanState + optional on-demand screenshot
                S2-->>Plan: Recovery Action + optional replan
            end
        end
        Note over Plan,Exe: NavigationGuard blocks stray BACK at expected app root
        Plan->>Exe: Execute action & advance deterministic LOOP/INPUT counters
    end
```

### Universal Architectural Invariants
1. **Explicit `PlanState` (`cognition/planner.py`)**: System Two plans typed atomic steps (`LAUNCH`, `NAVIGATE`, `INPUT`, `EXTRACT`, `LOOP`, `WRITE`) upfront using the device's real `installed_apps` list — eliminating hardcoded app dictionaries and fragile NLP regexes.
2. **Capability-Boundary Routing (`cognition/router.py`)**:
   - `LAUNCH` runs deterministically on the device driver (0 tokens).
   - `NAVIGATE` / `INPUT` / `LOOP` run on fast System One (Jev) guided by a single atomic `PlanStep.intent`.
   - `EXTRACT` / `WRITE` run directly on System Two (LLM) without wasting Jev steps on static text.
   - Escalation uses 3 universal signals: calibrated uncertainty (`low_conf` / `ambiguous_margin`), progress watchdog (`stuck_loop` / `step_budget_exceeded` / `visual_fallback`), and domain safety (`app_drift` / `root_back_blocked`).
3. **App-Agnostic Execution Safety (`execution/guard.py`)**:
   - **Root-Back Protection (`NavigationGuard`)**: Tracks each app's root screen fingerprint and navigation depth; blocks stray `BACK` at an app's root so it never exits into unrelated background apps, while allowing `BACK` from subpages.
   - **Deterministic Loop Counter**: For `StepKind.LOOP`, Jev executes 100% of iterations at full speed while the runtime increments `completed_count` deterministically and terminates cleanly at `target_count`.
4. **On-Demand Vision & Bidirectional Failover**: Captures fallback screenshots only on visual blind spots or stalls, and fails over cleanly between Jev and LLM on transient cloud errors (including HTTP 529 & TLS EOF retries).

---

## 2.5 Manager–Jev Tight Feedback Loop (v3, Mobilerun-aligned default)

For `brain=hybrid` (real `GenerativeLLMClient`) and `brain=llm`, runs execute in the new
single-action Manager loop (`runtime/manager_loop.py`) instead of the legacy Jev-first
scheduler:

```
Manager (LLM) --plan + atomic subgoal--> Jev single-action executor (or LLM fallback)
     ^                                           |
     |                                           v
     +---- screen diff + action outcome <---- ActionExecutor + safety invariants + stabilization
```

- **Manager owns everything semantic**: rolling plan (first line = atomic subgoal), memory,
  progress summary, direct action / deterministic ops, and the ONLY completion decision.
- **Jev is a stateless single-action executor** (`runtime/executor_backends.py:JevBackend`):
  receives one atomic instruction + candidate table + action whitelist; returns one action /
  target + confidence, or an explicit `abstain` with reason. It never loops/plans/emits DONE.
- **LLM fallback executor** (`LlmBackend`): on Jev transport error (after one retry) the same
  step falls back to a single-action LLM executor; repeated errors/abstains trip a run-level
  circuit breaker that locks the executor backend to LLM for the rest of the run.
- **Single shared state** (`runtime/run_state.py:RunState`) replaces PlanState/LoopState/lease:
  Manager semantic fields + runtime observations/action history/outcomes/errors/backend health.
- **Typed event stream** (`runtime/events.py`): Start / Manager* / Executor* / JevRequest+Response
  / BackendFallback / Retry / Error / ToolExecution / UIStateDiff / Finalize / Result.
- **Dataset export**: each Jev turn is recorded in `jev_records.jsonl` (instruction, candidates,
  chosen action/target, confidence, abstain reason, execution result) for training/calibration.
- Legacy Jev-first loop remains available via `--arch legacy` / `HMJEV_EXECUTION_ARCH=legacy`
  and is also used automatically for lightweight custom/mock hybrid LLMs.

---

## 3. Backward Compatibility Policy

Top-level modules (`harmony_mobile_jev.agent`, `.models`, `.config`, `.ui_normalizer`, `.jev_client`, `.llm_client`, `.router`, `.console`, `.reporter`, `.drivers`) are retained as thin re-export shims so external scripts and legacy imports continue working without breaking changes. New code should import from the canonical layered packages (`core`, `perception`, `cognition`, `execution`, `runtime`, `reporting`, `cli`).
