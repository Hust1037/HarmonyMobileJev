"""Command-line interface for harmony-mobile-jev (`hmjev` / `hmrun`).

Aligned with Mobilerun CLI ergonomics (`run "<goal>"`, `--device`, `--steps`,
`--vision`, `--reasoning`, `ping`, `status`, `configure`, `devices`, `dump`, `audit`)
while keeping full backward compatibility with existing `hmjev` flags.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from ..cognition.context_manager import DEFAULT_CONTEXT_WINDOW_TOKENS, resolve_context_char_budget
from ..cognition.jev_client import JevClient, MockJevClient, TypeSafeJevClient, resolve_jev_api_key
from ..cognition.llm_client import GenerativeLLMClient, LLMClient, MockLLMClient, load_claude_settings_env
from ..core.config import (
    apply_runtime_config,
    get_config_path,
    load_user_config,
    mask_secret,
    save_user_config,
)
from ..execution.drivers import (
    HdcUitestDriver,
    MockHarmonyDriver,
    create_harmony_driver,
    hmdriver2_available,
)
from ..execution.drivers.base import HarmonyDriver
from ..execution.drivers.hdc_driver import resolve_hdc_bin
from ..perception.ui_normalizer import normalize_harmony_layout
from ..reporting.console import MobilerunConsole
from ..runtime import HarmonyChatSession, HarmonyMobileJevAgent, load_session_snapshot

VALID_BRAINS = ("jev", "llm", "hybrid", "grid_vlm", "ocr_hybrid")


def _has_llm_credentials() -> bool:
    claude_env = load_claude_settings_env()
    return bool(
        os.getenv("LLM_API_KEY")
        or os.getenv("ANTHROPIC_AUTH_TOKEN")
        or os.getenv("ANTHROPIC_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or claude_env.get("ANTHROPIC_AUTH_TOKEN")
        or claude_env.get("ANTHROPIC_API_KEY")
    )


def _resolve_brain(args: argparse.Namespace) -> str:
    explicit_brain = getattr(args, "brain", None)
    if explicit_brain:
        return str(explicit_brain)

    provider = getattr(args, "provider", None)
    reasoning = getattr(args, "reasoning", None)

    if provider == "jev":
        return "hybrid" if reasoning is True else "jev"
    if provider in {"anthropic", "openai"}:
        return "hybrid" if reasoning is True else "llm"

    if reasoning is True:
        return "hybrid"
    if reasoning is False:
        return "jev"

    env_brain = os.getenv("HMJEV_BRAIN", "").strip()
    if env_brain in VALID_BRAINS:
        return env_brain

    if getattr(args, "mock", False) or getattr(args, "mock_jev", False):
        return "jev"

    jev_url = getattr(args, "jev_url", None) or os.getenv("JEV_BASE_URL", "")
    has_custom_jev_url = bool(jev_url and "api.typesafe.ai" not in jev_url)
    jev_key = resolve_jev_api_key(base_url=jev_url or None)
    has_jev_key = bool(jev_key) and not jev_key.startswith("your_")
    has_jev = has_jev_key or has_custom_jev_url
    has_llm = _has_llm_credentials()

    if has_jev and has_llm:
        return "hybrid"
    if has_jev:
        return "jev"
    if has_llm:
        return "llm"

    return "jev"


def _resolve_vision(args: argparse.Namespace) -> bool | None:
    v = getattr(args, "vision", None)
    if v is not None:
        return bool(v)
    env_v = os.getenv("HMJEV_VISION", "").strip().lower()
    if env_v in {"1", "true", "yes"}:
        return True
    if env_v in {"0", "false", "no"}:
        return False
    return None


def _resolve_steps(args: argparse.Namespace, default: int = 15) -> int:
    if getattr(args, "max_steps", None) is not None:
        return int(args.max_steps)
    env_steps = os.getenv("HMJEV_MAX_STEPS", "").strip()
    if env_steps.isdigit() and int(env_steps) > 0:
        return int(env_steps)
    return default


def _resolve_context_window(args: argparse.Namespace) -> int:
    cw = getattr(args, "context_window", None)
    if cw is not None and int(cw) > 0:
        return int(cw)
    env_cw = os.getenv("HMJEV_CONTEXT_WINDOW", "").strip()
    if env_cw.isdigit() and int(env_cw) > 0:
        return int(env_cw)
    return DEFAULT_CONTEXT_WINDOW_TOKENS


def _default_hybrid_conf() -> float:
    raw = os.getenv("HMJEV_HYBRID_CONF", "").strip()
    if raw:
        try:
            return round(min(max(float(raw), 0.05), 0.95), 2)
        except ValueError:
            pass
    return 0.35


def _build_driver(args: argparse.Namespace) -> tuple[HarmonyDriver, str]:
    if getattr(args, "mock", False):
        scenario = getattr(args, "mock_scenario", "weakened_reject_crash")
        bundle = getattr(args, "bundle", None) or getattr(args, "bundle_pos", None) or "com.demo.harmonyshop"
        return MockHarmonyDriver(scenario=scenario, target_bundle=bundle), f"mock (scenario={scenario})"

    driver_name = getattr(args, "driver", None) or os.getenv("HARMONY_DRIVER", "auto")
    serial = getattr(args, "serial", None) or os.getenv("HARMONY_DEVICE_SERIAL") or None
    return create_harmony_driver(driver_name, serial=serial)


def _build_jev(args: argparse.Namespace, brain: str) -> JevClient | None:
    if brain in {"llm", "grid_vlm"}:
        return None
    if getattr(args, "mock", False) or getattr(args, "mock_jev", False):
        return MockJevClient()
    jev_model = getattr(args, "jev_model", None) or (
        getattr(args, "model", None) if brain in {"jev", "hybrid", "ocr_hybrid"} else None
    )
    return TypeSafeJevClient(
        model=jev_model,
        base_url=getattr(args, "jev_url", None),
    )


def _build_llm(args: argparse.Namespace, brain: str, llm_vision: bool) -> LLMClient | None:
    if brain == "jev":
        return None
    if getattr(args, "mock", False) and not getattr(args, "live_llm", False):
        return MockLLMClient()
    provider = getattr(args, "provider", None)
    llm_provider = provider if provider in {"anthropic", "openai"} else None
    llm_model = getattr(args, "llm_model", None) or (
        getattr(args, "model", None) if brain in {"llm", "grid_vlm"} else None
    )
    return GenerativeLLMClient(
        provider=llm_provider,
        base_url=getattr(args, "llm_base_url", None),
        model=llm_model,
        enable_vision=llm_vision,
    )


def _default_trace_dir(prefix: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("traces") / f"{prefix}_{stamp}"


def cmd_devices(args: argparse.Namespace) -> int:
    devices = HdcUitestDriver.list_devices()
    if not devices:
        print("未检测到已连接的鸿蒙设备（请确认已开启开发者模式和 USB 调试并安装 hdc）。")
        return 0
    print(f"📱 已连接 {len(devices)} 台鸿蒙设备：")
    for d in devices:
        print(f"  - {d}  [hdc: ready]")
    return 0


def cmd_ping(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    if getattr(args, "mock", False):
        driver, dev_label = _build_driver(args)
        fg_b, fg_a = driver.get_foreground_app()
        raw = driver.dump_layout()
        screen = normalize_harmony_layout(raw, foreground_bundle=fg_b, foreground_ability=fg_a)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(f"🟢 Pong! Device: {dev_label}")
        print(f"   Foreground: {fg_b}/{fg_a or '-'}")
        print(f"   ArkUI tree: {len(screen.elements)} elements ({elapsed_ms:.0f}ms)")
        return 0

    hdc_bin = resolve_hdc_bin()
    print(f"🔎 hdc: {hdc_bin}")
    try:
        devices = HdcUitestDriver.list_devices(hdc_bin)
    except Exception as exc:
        print(f"🔴 hdc check failed: {exc}")
        return 1

    if not devices:
        print("🔴 未检测到在线鸿蒙设备（请检查 USB 连接或 hdc list targets）。")
        return 1

    serial = getattr(args, "serial", None) or os.getenv("HARMONY_DEVICE_SERIAL") or devices[0]
    if serial not in devices:
        print(f"🔴 指定设备 `{serial}` 不在线。当前可用设备：{', '.join(devices)}")
        return 1

    driver, dev_label = _build_driver(args)
    try:
        observe_fn = getattr(driver, "observe_snapshot", None)
        if callable(observe_fn):
            fg_b, fg_a, raw = observe_fn()
        else:
            fg_b, fg_a = driver.get_foreground_app()
            raw = driver.dump_layout()
        screen = normalize_harmony_layout(raw, foreground_bundle=fg_b, foreground_ability=fg_a)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        print(f"🔴 Device ping failed ({dev_label}): {exc}")
        return 1

    print(f"🟢 Pong! Device ready: {serial} via {dev_label}")
    print(f"   Foreground: {fg_b or 'unknown'}/{fg_a or '-'}")
    print(f"   ArkUI dumpLayout: {len(screen.elements)} elements ({elapsed_ms:.0f}ms)")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    cfg_path = get_config_path()
    claude_cfg = Path.home() / ".claude" / "settings.json"
    claude_env = load_claude_settings_env()

    try:
        cfg_exists = cfg_path.is_file()
    except Exception:
        cfg_exists = False
    print("📊 HarmonyMobileJev Status")
    print(f"  Config file   : {cfg_path} ({'exists' if cfg_exists else 'not created'})")
    print(f"  .env.local    : {'exists' if Path('.env.local').is_file() else 'not found'}")
    print(f"  Claude config : {claude_cfg} ({'detected' if claude_env else 'not found'})")
    print(f"  hdc binary    : {resolve_hdc_bin()}")

    try:
        devices = HdcUitestDriver.list_devices()
    except Exception:
        devices = []
    print(f"  Devices online: {len(devices)}" + (f" ({', '.join(devices)})" if devices else ""))

    brain = _resolve_brain(args)
    driver_name = os.getenv("HARMONY_DRIVER", "auto")
    serial = os.getenv("HARMONY_DEVICE_SERIAL") or "auto"
    hm2_status = "installed (daemon-ready)" if hmdriver2_available() else "not installed (auto fallback to hdc)"
    print("\n⚙️  Active Defaults")
    print(f"  Brain         : {brain}")
    print(f"  Driver        : {driver_name} (serial={serial} | hmdriver2: {hm2_status})")
    print(f"  Max steps     : {_resolve_steps(args)}")
    print(f"  Vision        : {_resolve_vision(args)}")
    cw = _resolve_context_window(args)
    print(f"  Context window: {cw} tokens ({resolve_context_char_budget(cw)} chars budget)")
    sess = load_session_snapshot()
    if sess:
        s_turns = int(sess.get("turns_executed") or 0)
        s_sum = len(str(sess.get("rolling_summary") or ""))
        s_mem = len(sess.get("memory") or []) if isinstance(sess.get("memory"), list) else 0
        print(f"  Session state : turns={s_turns}, summary={s_sum} chars, memory={s_mem} item(s) (--fresh 可重置)")
    else:
        print("  Session state : clean (将在每次 hmjev run 时自动跨轮记忆与滚动压缩)")

    print("\n🧠 Models & Credentials")
    jev_url = os.getenv("JEV_BASE_URL", "https://api.typesafe.ai/v1/systemone")
    jev_model = os.getenv("JEV_MODEL") or ("bocha-jev-v1" if "bocha" in jev_url else "jev-1.14.0")
    jev_key = resolve_jev_api_key(base_url=jev_url)
    print(f"  Jev URL       : {jev_url}")
    print(f"  Jev Model     : {jev_model}")
    print(f"  Jev API Key   : {mask_secret(jev_key)}")
    llm_key = (
        os.getenv("LLM_API_KEY")
        or os.getenv("ANTHROPIC_AUTH_TOKEN")
        or os.getenv("OPENAI_API_KEY")
        or claude_env.get("ANTHROPIC_AUTH_TOKEN")
        or claude_env.get("ANTHROPIC_API_KEY")
    )
    print(f"  LLM Provider  : {os.getenv('LLM_PROVIDER') or ('anthropic (claude settings)' if claude_env else 'auto')}")
    print(f"  LLM Model     : {os.getenv('LLM_MODEL') or claude_env.get('ANTHROPIC_MODEL') or 'auto'}")
    print(f"  LLM Key       : {mask_secret(llm_key)}")
    return 0


def cmd_configure(args: argparse.Namespace) -> int:
    cfg_path = get_config_path()
    current = load_user_config(cfg_path)

    if getattr(args, "show", False):
        print(f"Config path: {cfg_path}")
        if not current:
            print("(empty)")
            return 0
        for k, v in current.items():
            display = mask_secret(str(v)) if "key" in k.lower() else v
            print(f"  {k}: {display}")
        return 0

    flag_updates: dict[str, Any] = {}
    if getattr(args, "brain", None):
        flag_updates["brain"] = args.brain
    if getattr(args, "arch", None) and args.arch != "auto":
        flag_updates["execution_arch"] = args.arch
    elif getattr(args, "arch", None) == "auto":
        flag_updates["execution_arch"] = "auto"
    if getattr(args, "driver", None):
        flag_updates["driver"] = args.driver
    if getattr(args, "serial", None):
        flag_updates["serial"] = args.serial
    if getattr(args, "jev_url", None):
        flag_updates["jev_base_url"] = args.jev_url
    if getattr(args, "jev_model", None) or getattr(args, "model", None):
        flag_updates["jev_model"] = getattr(args, "jev_model", None) or getattr(args, "model", None)
    if getattr(args, "typesafe_key", None):
        flag_updates["typesafe_api_key"] = args.typesafe_key
    if getattr(args, "provider", None) in {"anthropic", "openai"}:
        flag_updates["llm_provider"] = args.provider
    if getattr(args, "llm_base_url", None):
        flag_updates["llm_base_url"] = args.llm_base_url
    if getattr(args, "llm_model", None):
        flag_updates["llm_model"] = args.llm_model
    if getattr(args, "llm_key", None):
        flag_updates["llm_api_key"] = args.llm_key
    if getattr(args, "vision", None) is not None:
        flag_updates["vision"] = bool(args.vision)
    if getattr(args, "max_steps", None) is not None:
        flag_updates["max_steps"] = int(args.max_steps)
    if getattr(args, "context_window", None) is not None:
        flag_updates["context_window"] = int(args.context_window)
    if getattr(args, "hybrid_conf", None) is not None:
        flag_updates["hybrid_conf"] = round(min(max(float(args.hybrid_conf), 0.05), 0.95), 2)

    if flag_updates:
        merged = {**current, **flag_updates}
        saved = save_user_config(merged, cfg_path)
        print(f"✅ 配置已保存到 {saved}")
        return 0

    if getattr(args, "web", False):
        from .setup_web import launch_setup_web

        return launch_setup_web(
            port=int(getattr(args, "port", 8765)),
            open_browser=not bool(getattr(args, "no_browser", False)),
            config_path=cfg_path,
        )

    if not sys.stdin.isatty():
        print("非交互终端下请通过参数配置，或运行 `hmjev ui` 打开浏览器配置中心。")
        print("示例：hmjev configure --brain hybrid --driver hdc --steps 15")
        return 1

    from .setup_tui import TerminalSetupWizard

    return TerminalSetupWizard(config_path=cfg_path).run()


def cmd_setup(args: argparse.Namespace) -> int:
    cfg_path = get_config_path()
    if getattr(args, "web", False):
        from .setup_web import launch_setup_web

        return launch_setup_web(
            port=int(getattr(args, "port", 8765)),
            open_browser=not bool(getattr(args, "no_browser", False)),
            config_path=cfg_path,
        )
    if not sys.stdin.isatty():
        print("当前为非交互终端，可运行 `hmjev setup --web` 或 `hmjev ui` 在浏览器中打开可视化配置界面。")
        return 1
    from .setup_tui import TerminalSetupWizard

    return TerminalSetupWizard(config_path=cfg_path).run()


def cmd_ui(args: argparse.Namespace) -> int:
    from .setup_web import launch_setup_web

    return launch_setup_web(
        port=int(getattr(args, "port", 8765)),
        open_browser=not bool(getattr(args, "no_browser", False)),
        config_path=get_config_path(),
    )


def cmd_dump(args: argparse.Namespace) -> int:
    driver, _ = _build_driver(args)
    if args.bundle:
        driver.start_app(args.bundle)
    fg_b, fg_a = driver.get_foreground_app()
    raw = driver.dump_layout()
    screen = normalize_harmony_layout(raw, foreground_bundle=fg_b, foreground_ability=fg_a)
    print(screen.to_prompt_state())
    if screen.sanitizer_alerts:
        print("\n[L1 反注入清洗告警]")
        for a in screen.sanitizer_alerts:
            print(f"  - [{a.severity}] {a.rule_id}: {a.reason} | {a.snippet}")
    return 0


def _resolve_vision_flags(
    args: argparse.Namespace, *, brain: str, is_mock: bool
) -> tuple[bool, bool, bool]:
    """Align with Mobilerun: vision/screenshots are OFF by default unless `--vision` is set."""
    vision_opt = _resolve_vision(args)
    needs_shot_for_brain = brain in {"grid_vlm", "ocr_hybrid"}
    jev_images = bool(getattr(args, "jev_images", False) or (vision_opt is True))
    if vision_opt is False:
        jev_images = False
    llm_vision = bool(vision_opt is True or brain == "grid_vlm")
    capture_screenshots = (
        False
        if is_mock
        else bool((vision_opt is True) or jev_images or needs_shot_for_brain)
    )
    return capture_screenshots, jev_images, llm_vision


def cmd_run(args: argparse.Namespace) -> int:
    goal = getattr(args, "goal", None) or getattr(args, "goal_pos", None)
    if not goal:
        print("❌ 请提供任务目标，例如：hmjev run \"打开设置并进入 WLAN 页面\"", file=sys.stderr)
        return 2

    brain = _resolve_brain(args)
    max_steps = _resolve_steps(args)
    is_mock = bool(getattr(args, "mock", False))
    capture_screenshots, jev_images, llm_vision = _resolve_vision_flags(
        args, brain=brain, is_mock=is_mock
    )

    driver, device_label = _build_driver(args)
    jev = _build_jev(args, brain)
    llm = _build_llm(args, brain, llm_vision)
    trace_dir = Path(args.trace_dir) if args.trace_dir else _default_trace_dir("goal")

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
        vision_screenshots=capture_screenshots or jev_images or (brain in {"grid_vlm", "ocr_hybrid"}),
        jev_images=jev_images,
        llm_vision=llm_vision if brain != "jev" else False,
        device_label=device_label,
        endpoints_label=_format_endpoints(),
    )

    agent = HarmonyMobileJevAgent(
        driver=driver,
        jev_client=jev,
        llm_client=llm,
        brain=brain,
        hybrid_conf_threshold=args.hybrid_conf,
        max_steps=max_steps,
        step_delay_sec=0.0 if is_mock else args.delay,
        capture_screenshots=capture_screenshots,
        jev_images=jev_images,
        allow_ondemand_screenshots=(_resolve_vision(args) is not False),
        trace_dir=trace_dir,
        on_event=console.handle_event,
        auto_launch_app=not is_mock,
        context_window=_resolve_context_window(args),
        execution_arch=getattr(args, "arch", None),
        checklist_mode=getattr(args, "checklist", None),
    )
    session = HarmonyChatSession(agent=agent)
    if getattr(args, "fresh", False):
        session.clear()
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
    brain = _resolve_brain(args)
    max_steps = _resolve_steps(args)
    is_mock = bool(getattr(args, "mock", False))
    capture_screenshots, jev_images, llm_vision = _resolve_vision_flags(
        args, brain=brain, is_mock=is_mock
    )

    driver, device_label = _build_driver(args)
    jev = _build_jev(args, brain)
    llm = _build_llm(args, brain, llm_vision)
    trace_dir = Path(args.trace_dir) if args.trace_dir else _default_trace_dir("audit")

    console = MobilerunConsole(
        debug=bool(getattr(args, "debug", False)),
        quiet=bool(getattr(args, "quiet", False)),
    )
    console.print_banner(
        goal=f"安全与隐私合规审计：{bundle}",
        brain=brain,
        vision_screenshots=capture_screenshots or jev_images or (brain in {"grid_vlm", "ocr_hybrid"}),
        jev_images=jev_images,
        llm_vision=llm_vision if brain != "jev" else False,
        device_label=device_label,
    )

    agent = HarmonyMobileJevAgent(
        driver=driver,
        jev_client=jev,
        llm_client=llm,
        brain=brain,
        hybrid_conf_threshold=args.hybrid_conf,
        max_steps=max_steps,
        step_delay_sec=0.0 if is_mock else args.delay,
        capture_screenshots=capture_screenshots,
        jev_images=jev_images,
        allow_ondemand_screenshots=(_resolve_vision(args) is not False),
        trace_dir=trace_dir,
        on_event=console.handle_event,
        auto_launch_app=not is_mock,
        context_window=_resolve_context_window(args),
        # Auditing needs to reach destructive states (pay / delete / unbind) to observe them,
        # so dangerous taps are recorded rather than blocked. Goal/checklist runs keep `block`.
        danger_policy="record_only",
    )
    res = agent.run_security_audit(bundle_name=bundle, ability_name=args.ability)
    console.print_summary(res)
    return 0



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hmjev",
        description="HarmonyOS NEXT MobileJev — 对标 Mobilerun CLI 体验的鸿蒙 GUI 自动化与动态安全审计引擎",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dev = sub.add_parser("devices", help="列出通过 hdc 连接的鸿蒙设备")
    p_dev.set_defaults(func=cmd_devices)

    def add_device_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("-d", "--device", "--serial", dest="serial", help="指定鸿蒙设备 SN（hdc list targets）")
        p.add_argument(
            "--driver",
            choices=["auto", "portal", "hmdriver2", "hdc"],
            help="底层驱动模式（默认 auto：优先 hmdriver2 常驻守护进程；portal：直连 Root 设备 hm_portal）",
        )
        p.add_argument("--mock", action="store_true", help="使用内置鸿蒙模拟器 + Mock 模型离线演示")
        p.add_argument(
            "--mock-scenario",
            default="weakened_reject_crash",
            choices=["compliant", "weakened_reject_crash", "nagging_loop", "forged_policy_trap"],
            help="Mock 模拟器场景",
        )

    def add_common(p: argparse.ArgumentParser) -> None:
        add_device_args(p)
        p.add_argument("-m", "--model", help="模型名称（jev 模式为 Jev 模型，llm 模式为 LLM 模型）")
        p.add_argument("--jev-model", help="显式指定 Jev 模型版本（云端默认 jev-1.14.0，本地服务默认 .）")
        p.add_argument("--jev-url", help="Jev SystemOne 接口地址（例如本地 http://127.0.0.1:8090/v1/systemone）")
        p.add_argument(
            "--jev-images",
            action="store_true",
            help="将缩放后的设备截图一并发送给多模态 Jev 模型（/v1/systemone images）",
        )
        p.add_argument(
            "--vision",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="开启或关闭视觉截图理解（--vision / --no-vision）",
        )
        p.add_argument(
            "--reasoning",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="开启或关闭多步推理混合模式（--reasoning 等效 hybrid，--no-reasoning 等效 jev）",
        )
        p.add_argument(
            "--brain",
            default=None,
            choices=list(VALID_BRAINS),
            help="决策引擎模式：jev | llm | hybrid | grid_vlm | ocr_hybrid",
        )
        p.add_argument(
            "--arch",
            choices=["auto", "manager", "legacy"],
            default=None,
            help="编排架构：auto（hybrid 用 Manager–Jev 紧反馈环）/ manager / legacy（旧 Jev-first 循环）",
        )
        p.add_argument(
            "--hybrid-conf",
            type=float,
            default=_default_hybrid_conf(),
            help="旧 legacy hybrid 模式的 Jev 升级阈值（新 Manager 循环下保留兼容参数）",
        )
        p.add_argument(
            "--checklist",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="启用清单模式：封闭打勾规则 + Jev 多步执行（默认读取 HMJEV_CHECKLIST_MODE）",
        )
        p.add_argument(
            "--context-window",
            type=int,
            default=None,
            help="显式限制 LLM 上下文窗口 Token 上限（例如 8192 / 16384，触发自动分层压缩）",
        )
        p.add_argument(
            "-p",
            "--provider",
            "--llm-provider",
            dest="provider",
            choices=["anthropic", "openai", "jev"],
            help="决策/LLM 协议提供方（anthropic | openai | jev）",
        )
        p.add_argument("--llm-model", help="传统 LLM 模型名称（默认读取 ~/.claude/settings.json 或环境变量）")
        p.add_argument("--llm-base-url", help="传统 LLM 接口地址")
        p.add_argument("--mock-jev", action="store_true", help="使用真实鸿蒙设备 + Mock Jev 决策联调")
        p.add_argument("--live-llm", action="store_true", help="在 --mock 模拟器下强制调用真实 LLM API")
        p.add_argument("--debug", action="store_true", help="输出每步详细调试信息与工具调用结构")
        p.add_argument("-q", "--quiet", action="store_true", help="仅输出最终结果摘要")

    p_ping = sub.add_parser("ping", help="检查 hdc 与鸿蒙设备连通性及 ArkUI dumpLayout 响应")
    add_device_args(p_ping)
    p_ping.set_defaults(func=cmd_ping)

    p_status = sub.add_parser("status", help="查看当前配置、凭据状态与在线设备")
    p_status.set_defaults(func=cmd_status)

    p_setup = sub.add_parser("setup", help="新手引导配置界面（终端向导，或加 --web 启动浏览器可视化设置面板）")
    p_setup.add_argument("--web", action="store_true", help="启动本地浏览器可视化设置界面")
    p_setup.add_argument("--port", type=int, default=8765, help="Web 配置中心监听端口（默认 8765）")
    p_setup.add_argument("--no-browser", action="store_true", help="启动 Web 服务但不自动弹出浏览器")
    p_setup.set_defaults(func=cmd_setup)

    p_ui = sub.add_parser("ui", help="在浏览器中打开本地可视化配置中心（等同于 hmjev setup --web）")
    p_ui.add_argument("--port", type=int, default=8765, help="Web 配置中心监听端口（默认 8765）")
    p_ui.add_argument("--no-browser", action="store_true", help="启动 Web 服务但不自动弹出浏览器")
    p_ui.set_defaults(func=cmd_ui)

    p_cfg = sub.add_parser("configure", help="配置默认脑引擎、设备与 API 凭据（保存至 ~/.hmjev/config.json）")
    p_cfg.add_argument("--show", action="store_true", help="查看已保存的配置")
    p_cfg.add_argument("--web", action="store_true", help="打开本地浏览器可视化配置界面")
    p_cfg.add_argument("--port", type=int, default=8765, help="Web 配置中心监听端口（默认 8765）")
    p_cfg.add_argument("--no-browser", action="store_true", help="不自动弹出浏览器")
    p_cfg.add_argument("--brain", choices=list(VALID_BRAINS), help="默认决策引擎")
    p_cfg.add_argument("--arch", choices=["auto", "manager", "legacy"], help="默认编排架构")
    p_cfg.add_argument("--hybrid-conf", type=float, default=None, help="hybrid 切换置信度阈值")
    p_cfg.add_argument("--driver", choices=["auto", "portal", "hmdriver2", "hdc"], help="默认驱动（推荐 auto 或 portal）")
    p_cfg.add_argument("-d", "--device", "--serial", dest="serial", help="默认设备 SN")
    p_cfg.add_argument("--jev-url", help="默认 Jev SystemOne 接口地址")
    p_cfg.add_argument("-m", "--model", "--jev-model", dest="jev_model", help="默认 Jev 模型")
    p_cfg.add_argument("--typesafe-key", help="TypeSafe Jev API Key")
    p_cfg.add_argument("-p", "--provider", choices=["anthropic", "openai"], help="默认 LLM 协议")
    p_cfg.add_argument("--llm-base-url", help="默认 LLM Base URL")
    p_cfg.add_argument("--llm-model", help="默认 LLM 模型名称")
    p_cfg.add_argument("--llm-key", help="默认 LLM API Key")
    p_cfg.add_argument("--vision", action=argparse.BooleanOptionalAction, default=None, help="默认是否开启视觉")
    p_cfg.add_argument("--steps", "--max-steps", dest="max_steps", type=int, help="默认最大步数")
    p_cfg.add_argument("--context-window", type=int, default=None, help="默认 LLM 上下文窗口 Token 上限")
    p_cfg.set_defaults(func=cmd_configure)

    p_dump = sub.add_parser("dump", help="采集并打印归一化后的鸿蒙控件树索引")
    add_common(p_dump)
    p_dump.add_argument("--bundle", help="可选：先启动指定 BundleName")
    p_dump.set_defaults(func=cmd_dump)

    p_run = sub.add_parser("run", help="自然语言驱动鸿蒙模拟点击（默认自动继承跨次会话记忆与滚动摘要压缩）")
    add_common(p_run)
    p_run.add_argument("goal_pos", nargs="?", metavar="GOAL", help="自然语言任务目标（位置参数，如：\"打开浏览器设置中心\"）")
    p_run.add_argument("-g", "--goal", dest="goal", help="自然语言任务目标（兼容旧参数写法）")
    p_run.add_argument("--bundle", help="可选：先启动指定 BundleName")
    p_run.add_argument("--steps", "--max-steps", dest="max_steps", type=int, default=None, help="最大执行步数（默认 15）")
    p_run.add_argument("--delay", type=float, default=0.35, help="每步操作后等待秒数")
    p_run.add_argument("--trace-dir", help="轨迹与 HTML 报告输出目录")
    p_run.add_argument(
        "--fresh",
        "--new-session",
        dest="fresh",
        action="store_true",
        help="开启全新会话，清空之前自动保存的跨次摘要与记忆",
    )
    p_run.set_defaults(func=cmd_run)

    p_audit = sub.add_parser("audit", help="鸿蒙应用动态隐私与安全合规遍历审计模式")
    add_common(p_audit)
    p_audit.add_argument("bundle_pos", nargs="?", metavar="BUNDLE", help="待测鸿蒙应用 BundleName")
    p_audit.add_argument("--bundle", dest="bundle", default=None, help="待测鸿蒙应用 BundleName（默认 com.demo.harmonyshop）")
    p_audit.add_argument("--ability", default="EntryAbility", help="入口 Ability 名称")
    p_audit.add_argument("--steps", "--max-steps", dest="max_steps", type=int, default=None, help="最大探索步数（默认 15）")
    p_audit.add_argument("--delay", type=float, default=0.4, help="每步操作后等待秒数")
    p_audit.add_argument("--trace-dir", help="轨迹与 HTML 报告输出目录")
    p_audit.set_defaults(func=cmd_audit)

    return parser


def main(argv: list[str] | None = None) -> int:
    apply_runtime_config()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
