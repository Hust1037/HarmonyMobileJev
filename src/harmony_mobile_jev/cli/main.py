"""Command-line interface for harmony-mobile-jev (`hmjev` / `hmrun`).

Aligned with Mobilerun CLI ergonomics (`run "<goal>"`, `--device`, `--steps`,
`--vision`, `--reasoning`, `ping`, `status`, `configure`, `devices`, `dump`, `audit`)
while keeping full backward compatibility with existing `hmjev` flags.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from ..core.config import apply_runtime_config
from ..execution.drivers import HdcUitestDriver
from ..reporting.console import MobilerunConsole
from ..runtime import HarmonyChatSession, HarmonyMobileJevAgent
from .admin_commands import (
    cmd_configure,
    cmd_devices,
    cmd_dump,
    cmd_ping,
    cmd_setup,
    cmd_status,
    cmd_ui,
    cmd_web,
)
from .helpers import (
    VALID_BRAINS,
    build_driver,
    build_jev,
    build_llm,
    default_hybrid_conf,
    default_trace_dir,
    has_llm_credentials,
    resolve_brain,
    resolve_context_window,
    resolve_steps,
    resolve_vision,
    resolve_vision_flags,
)
from .parser import build_cli_parser

_has_llm_credentials = has_llm_credentials
_resolve_brain = resolve_brain
_resolve_vision = resolve_vision
_resolve_vision_flags = resolve_vision_flags
_resolve_steps = resolve_steps
_resolve_context_window = resolve_context_window
_default_hybrid_conf = default_hybrid_conf
_build_driver = build_driver
_build_jev = build_jev
_build_llm = build_llm
_default_trace_dir = default_trace_dir


def cmd_run(args: argparse.Namespace) -> int:
    goal = getattr(args, "goal", None) or getattr(args, "goal_pos", None)
    if not goal:
        print("❌ 请提供任务目标，例如：hmjev run \"打开设置并进入 WLAN 页面\"", file=sys.stderr)
        return 2

    brain = resolve_brain(args)
    max_steps = resolve_steps(args)
    is_mock = bool(getattr(args, "mock", False))
    capture_screenshots, jev_images, llm_vision = resolve_vision_flags(
        args, brain=brain, is_mock=is_mock
    )

    driver, device_label = build_driver(args)
    jev = build_jev(args, brain)
    llm = build_llm(args, brain, llm_vision)
    trace_dir = Path(args.trace_dir) if args.trace_dir else default_trace_dir("goal")

    console = MobilerunConsole(
        debug=bool(getattr(args, "debug", False)),
        quiet=bool(getattr(args, "quiet", False)),
    )

    def _format_endpoints() -> str:
        parts: list[str] = []
        if jev is not None:
            j_model = getattr(jev, "model", "mock")
            j_url = getattr(jev, "base_url", "mock")
            parts.append(f"Jev={j_model} ({j_url})")
        if llm is not None:
            l_model = getattr(llm, "model", "mock")
            l_prov = getattr(llm, "provider", "mock")
            parts.append(f"LLM={l_prov}/{l_model}")
        return " | ".join(parts)

    console.print_banner(
        goal=goal,
        brain=brain,
        vision_screenshots=capture_screenshots or jev_images,
        jev_images=jev_images,
        llm_vision=llm_vision if brain != "jev" else False,
        device_label=device_label,
        endpoints_label=_format_endpoints(),
    )

    cli_checklist = getattr(args, "checklist", None)
    if cli_checklist is None and brain == "hybrid" and os.getenv("HMJEV_CHECKLIST_MODE") is None:
        cli_checklist = True

    agent = HarmonyMobileJevAgent(
        driver=driver,
        jev_client=jev,
        llm_client=llm,
        brain=brain,
        hybrid_conf_threshold=round(min(max(float(args.hybrid_conf), 0.05), 0.95), 2),
        max_steps=max_steps,
        step_delay_sec=0.0 if is_mock else args.delay,
        capture_screenshots=capture_screenshots,
        jev_images=jev_images,
        allow_ondemand_screenshots=(resolve_vision(args) is not False),
        trace_dir=trace_dir,
        on_event=console.handle_event,
        auto_launch_app=not is_mock,
        context_window=resolve_context_window(args),
        checklist_mode=cli_checklist,
        speculative_mode=getattr(args, "speculative", None),
        jev_single_choice=getattr(args, "jev_single_choice", None),
    )
    session = HarmonyChatSession(agent=agent)
    if getattr(args, "fresh", False):
        session.clear()
        agent.context_manager.enable_persistent_memory = False
        if not bool(getattr(args, "quiet", False)):
            print("🧹 已清空历史会话，以全新上下文开始执行")
    elif (
        session.should_inherit_context(goal)
        and (session.turns_executed > 0 or session.session_memory.items)
        and not bool(getattr(args, "quiet", False))
    ):
        print(
            f"🧠 继承跨次会话上下文: turns={session.turns_executed} | "
            f"summary={len(session.rolling_summary)} chars | "
            f"memory={len(session.session_memory.items)} item(s) (--fresh 可重置)"
        )
    res = session.run_turn(goal, start_bundle=args.bundle)
    console.print_summary(res)
    return 0 if res.success else 1


def cmd_audit(args: argparse.Namespace) -> int:
    bundle = getattr(args, "bundle", None) or getattr(args, "bundle_pos", None) or "com.demo.harmonyshop"
    brain = resolve_brain(args)
    max_steps = resolve_steps(args)
    is_mock = bool(getattr(args, "mock", False))
    capture_screenshots, jev_images, llm_vision = resolve_vision_flags(
        args, brain=brain, is_mock=is_mock
    )

    driver, device_label = build_driver(args)
    jev = build_jev(args, brain)
    llm = build_llm(args, brain, llm_vision)
    trace_dir = Path(args.trace_dir) if args.trace_dir else default_trace_dir("audit")

    console = MobilerunConsole(
        debug=bool(getattr(args, "debug", False)),
        quiet=bool(getattr(args, "quiet", False)),
    )
    console.print_banner(
        goal=f"安全与隐私合规审计：{bundle}",
        brain=brain,
        vision_screenshots=capture_screenshots or jev_images,
        jev_images=jev_images,
        llm_vision=llm_vision if brain != "jev" else False,
        device_label=device_label,
    )

    agent = HarmonyMobileJevAgent(
        driver=driver,
        jev_client=jev,
        llm_client=llm,
        brain=brain,
        hybrid_conf_threshold=round(min(max(float(args.hybrid_conf), 0.05), 0.95), 2),
        max_steps=max_steps,
        step_delay_sec=0.0 if is_mock else args.delay,
        capture_screenshots=capture_screenshots,
        jev_images=jev_images,
        allow_ondemand_screenshots=(resolve_vision(args) is not False),
        trace_dir=trace_dir,
        on_event=console.handle_event,
        auto_launch_app=not is_mock,
        context_window=resolve_context_window(args),
        danger_policy="record_only",
        jev_single_choice=getattr(args, "jev_single_choice", None),
    )
    res = agent.run_security_audit(
        bundle_name=bundle,
        ability_name=args.ability,
        focus=getattr(args, "focus", None),
        time_budget_sec=getattr(args, "time_budget_sec", None),
        scenario=getattr(args, "scenario", "general"),
    )
    console.print_summary(res)
    return 0 if res.success else 1


def build_parser() -> argparse.ArgumentParser:
    return build_cli_parser(
        cmd_devices=cmd_devices,
        cmd_ping=cmd_ping,
        cmd_status=cmd_status,
        cmd_setup=cmd_setup,
        cmd_ui=cmd_ui,
        cmd_configure=cmd_configure,
        cmd_dump=cmd_dump,
        cmd_run=cmd_run,
        cmd_audit=cmd_audit,
        cmd_web=cmd_web,
    )


def main(argv: list[str] | None = None) -> int:
    apply_runtime_config()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


__all__ = [
    "HdcUitestDriver",
    "VALID_BRAINS",
    "_build_driver",
    "_build_jev",
    "_build_llm",
    "_default_hybrid_conf",
    "_default_trace_dir",
    "_has_llm_credentials",
    "_resolve_brain",
    "_resolve_context_window",
    "_resolve_steps",
    "_resolve_vision",
    "_resolve_vision_flags",
    "build_parser",
    "cmd_audit",
    "cmd_configure",
    "cmd_devices",
    "cmd_dump",
    "cmd_ping",
    "cmd_run",
    "cmd_setup",
    "cmd_status",
    "cmd_ui",
    "cmd_web",
    "main",
]

if __name__ == "__main__":
    sys.exit(main())
