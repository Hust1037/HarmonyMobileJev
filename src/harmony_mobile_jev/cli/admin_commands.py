"""Administrative and diagnostic CLI subcommands (`devices`, `ping`, `status`, `configure`, `setup`, `ui`, `dump`)."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

from ..cognition.context_manager import resolve_context_char_budget
from ..cognition.jev_client import resolve_jev_api_key
from ..cognition.llm_client import load_claude_settings_env
from ..core.config import get_config_path, load_user_config, mask_secret, save_user_config
from ..execution.drivers import HdcUitestDriver, hmdriver2_available
from ..execution.drivers.hdc_driver import resolve_hdc_bin
from ..perception.ui_normalizer import normalize_harmony_layout
from ..runtime import load_session_snapshot
from .helpers import (
    build_driver,
    resolve_brain,
    resolve_context_window,
    resolve_steps,
    resolve_vision,
)


def cmd_devices(args: argparse.Namespace) -> int:
    del args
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
        driver, dev_label = build_driver(args)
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

    driver, dev_label = build_driver(args)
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

    brain = resolve_brain(args)
    driver_name = os.getenv("HARMONY_DRIVER", "auto")
    serial = os.getenv("HARMONY_DEVICE_SERIAL") or "auto"
    hm2_status = "installed (daemon-ready)" if hmdriver2_available() else "not installed (auto fallback to hdc)"
    print("\n⚙️  Active Defaults")
    print(f"  Brain         : {brain}")
    print(f"  Driver        : {driver_name} (serial={serial} | hmdriver2: {hm2_status})")
    print(f"  Max steps     : {resolve_steps(args)}")
    print(f"  Vision        : {resolve_vision(args)}")
    cw = resolve_context_window(args)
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


def cmd_web(args: argparse.Namespace) -> int:
    from ..web import launch_workbench_web

    traces_dir = Path(str(getattr(args, "traces_dir", "traces") or "traces"))
    return launch_workbench_web(
        port=int(getattr(args, "port", 8766)),
        open_browser=not bool(getattr(args, "no_browser", False)),
        traces_root=traces_dir,
    )


def cmd_dump(args: argparse.Namespace) -> int:
    driver, _ = build_driver(args)
    if args.bundle:
        driver.start_app(args.bundle)
    fg_b, fg_a = driver.get_foreground_app()
    raw = driver.dump_layout()
    screen = normalize_harmony_layout(raw, foreground_bundle=fg_b, foreground_ability=fg_a)
    if getattr(args, "jev", False):
        from ..cognition.criteria_ranking import build_jev_candidates, resolve_jev_max_elements

        cands = build_jev_candidates(screen, goal=getattr(args, "goal", "") or "")
        print("=== state['screen'] ===")
        print(
            screen.to_jev_state(
                max_elements=resolve_jev_max_elements(),
                max_text_len=24,
                priority_indices={int(k) for k in cands},
            )
        )
        print("\n=== interactive_criteria ===")
        for k, v in cands.items():
            print(f"  {k}: {v}")
        return 0
    print(screen.to_prompt_state())
    if screen.sanitizer_alerts:
        print("\n[L1 反注入清洗告警]")
        for a in screen.sanitizer_alerts:
            print(f"  - [{a.severity}] {a.rule_id}: {a.reason} | {a.snippet}")
    return 0
