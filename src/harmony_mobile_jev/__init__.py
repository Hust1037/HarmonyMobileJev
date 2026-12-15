"""HarmonyMobileJev — HarmonyOS NEXT Dual-System GUI Agent & Dynamic Compliance Auditor.

Layered Architecture:
- `harmony_mobile_jev.core`       : Domain models, runtime config, bilingual intent parsing
- `harmony_mobile_jev.perception` : ArkUI normalizer, L1 anti-injection, OCR & visual grid
- `harmony_mobile_jev.cognition`  : System One (Jev), System Two (LLM/VLM), router, criteria
- `harmony_mobile_jev.execution`  : Validated ActionExecutor & HarmonyOS device drivers
- `harmony_mobile_jev.runtime`    : HarmonyMobileJevAgent facade, goal & security audit loops
- `harmony_mobile_jev.reporting`  : Mobilerun-style streaming console & HTML/JSONL reporters
- `harmony_mobile_jev.cli`        : `hmjev` / `hmrun` command-line interface
"""

from .cognition import (
    EscalationRouter,
    GenerativeLLMClient,
    MockJevClient,
    MockLLMClient,
    SystemTwoLease,
    TypeSafeJevClient,
    WorkingMemory,
)
from .core import (
    ActionType,
    AgentAction,
    ComplianceFinding,
    NormalizedScreen,
    RunResult,
    StepTrace,
)
from .execution import (
    ActionExecutor,
    HarmonyDriver,
    HdcUitestDriver,
    HmDriver2Adapter,
    MockHarmonyDriver,
    PortalDriver,
)
from .runtime import HarmonyMobileJevAgent

__version__ = "0.2.0"

__all__ = [
    "ActionExecutor",
    "ActionType",
    "AgentAction",
    "ComplianceFinding",
    "EscalationRouter",
    "GenerativeLLMClient",
    "HarmonyDriver",
    "HarmonyMobileJevAgent",
    "HdcUitestDriver",
    "HmDriver2Adapter",
    "MockHarmonyDriver",
    "MockJevClient",
    "MockLLMClient",
    "NormalizedScreen",
    "PortalDriver",
    "RunResult",
    "StepTrace",
    "SystemTwoLease",
    "TypeSafeJevClient",
    "WorkingMemory",
    "__version__",
]
