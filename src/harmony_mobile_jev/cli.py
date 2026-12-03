"""Command-line interface for harmony-mobile-jev (`hmjev`)."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from .agent import HarmonyMobileJevAgent
from .drivers import HdcUitestDriver, HmDriver2Adapter, MockHarmonyDriver
from .drivers.base import HarmonyDriver
from .jev_client import JevClient, MockJevClient, TypeSafeJevClient
from .llm_client import GenerativeLLMClient, LLMClient, MockLLMClient
from .ui_normalizer import normalize_harmony_layout


def _load_dotenv_if_present() -> None:
    for fname in (".env.local", ".env"):
        p = Path(fname)
        if not p.is_file():
            continue
        for raw_line in p.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


def _build_driver(args: argparse.Namespace) -> HarmonyDriver:
    if getattr(args, "mock", False):
        scenario = getattr(args, "mock_scenario", "weakened_reject_crash")
        bundle = getattr(args, "bundle", None) or "com.demo.harmonyshop"
        return MockHarmonyDriver(scenario=scenario, target_bundle=bundle)

    driver_name = getattr(args, "driver", None) or os.getenv("HARMONY_DRIVER", "hdc")
    serial = getattr(args, "serial", None) or os.getenv("HARMONY_DEVICE_SERIAL") or None
    if driver_name == "hmdriver2":
        return HmDriver2Adapter(serial=serial)
    return HdcUitestDriver(serial=serial)


def _build_jev(args: argparse.Namespace) -> JevClient | None:
    brain = getattr(args, "brain", "jev")
    if brain in {"llm", "grid_vlm"}:
        return None
    if getattr(args, "mock", False) or getattr(args, "mock_jev", False):
        return MockJevClient()
    return TypeSafeJevClient(
        model=getattr(args, "model", None),
        base_url=getattr(args, "jev_url", None),
    )


def _build_llm(args: argparse.Namespace) -> LLMClient | None:
    brain = getattr(args, "brain", "jev")
    if brain == "jev":
        return None
    if getattr(args, "mock", False) and not getattr(args, "live_llm", False):
        return MockLLMClient()
    return GenerativeLLMClient(
        provider=getattr(args, "llm_provider", None),
        base_url=getattr(args, "llm_base_url", None),
        model=getattr(args, "llm_model", None),
    )


def _default_trace_dir(prefix: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("traces") / f"{prefix}_{stamp}"


def cmd_devices(args: argparse.Namespace) -> int:
    devices = HdcUitestDriver.list_devices()
    if not devices:
        print("未检测到已连接的鸿蒙设备（请确认已开启开发者模式和 USB 调试并安装 hdc）。")
        return 0
    print(f"已连接 {len(devices)} 台鸿蒙设备：")
    for d in devices:
        print(f"  - {d}")
    return 0


def cmd_dump(args: argparse.Namespace) -> int:
    driver = _build_driver(args)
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


def cmd_run(args: argparse.Namespace) -> int:
    driver = _build_driver(args)
    jev = _build_jev(args)
    llm = _build_llm(args)
    trace_dir = Path(args.trace_dir) if args.trace_dir else _default_trace_dir("goal")
    agent = HarmonyMobileJevAgent(
        driver=driver,
        jev_client=jev,
        llm_client=llm,
        brain=args.brain,
        hybrid_conf_threshold=args.hybrid_conf,
        max_steps=args.max_steps,
        step_delay_sec=0.0 if args.mock else args.delay,
        capture_screenshots=not args.mock,
        jev_images=getattr(args, "jev_images", False),
        trace_dir=trace_dir,
    )
    res = agent.run_goal(goal=args.goal, start_bundle=args.bundle)
    print(f"目标：{res.goal} | 决策模式：{res.brain}")
    print(f"状态：{'成功' if res.success else '未完成'} ({res.stop_reason})")
    srv_summary = (
        f" | 纯服务端均耗时：{res.avg_server_decide_ms:.0f}ms (不含RTT)"
        if res.avg_server_decide_ms is not None
        else ""
    )
    print(
        f"步数：{len(res.steps)} | 覆盖页面：{res.visited_screens} | "
        f"客户端均耗时：{res.avg_decide_ms:.0f}ms{srv_summary} | "
        f"Jev Tokens：{res.total_input_tokens} | LLM Tokens：{res.total_llm_tokens}"
    )
    for s in res.steps:
        loc = f"cell={s.action.grid_cell}" if s.action.grid_cell else f"idx={s.action.target_index}"
        srv_part = f", srv={s.server_decide_ms:.0f}ms" if s.server_decide_ms is not None else ""
        print(
            f"  Step {s.step:02d} | {s.foreground_bundle} | "
            f"[{s.action.source}] {s.action.action.value}({loc}, conf={s.action.confidence:.2f}) "
            f"| decide={s.decide_ms:.0f}ms{srv_part}"
        )
    if res.report_html_path:
        print(f"报告已生成：{res.report_html_path}")
    return 0 if res.success else 1


def cmd_audit(args: argparse.Namespace) -> int:
    driver = _build_driver(args)
    jev = _build_jev(args)
    llm = _build_llm(args)
    trace_dir = Path(args.trace_dir) if args.trace_dir else _default_trace_dir("audit")
    agent = HarmonyMobileJevAgent(
        driver=driver,
        jev_client=jev,
        llm_client=llm,
        brain=args.brain,
        hybrid_conf_threshold=args.hybrid_conf,
        max_steps=args.max_steps,
        step_delay_sec=0.0 if args.mock else args.delay,
        capture_screenshots=not args.mock,
        jev_images=getattr(args, "jev_images", False),
        trace_dir=trace_dir,
    )
    res = agent.run_security_audit(bundle_name=args.bundle, ability_name=args.ability)
    print(f"审计目标：{args.bundle} | 决策模式：{res.brain}")
    srv_summary = (
        f" | 纯服务端均耗时：{res.avg_server_decide_ms:.0f}ms (不含RTT)"
        if res.avg_server_decide_ms is not None
        else ""
    )
    print(
        f"步数：{len(res.steps)} | 覆盖页面：{res.visited_screens} | "
        f"客户端均耗时：{res.avg_decide_ms:.0f}ms{srv_summary} | "
        f"Jev Tokens：{res.total_input_tokens} | LLM Tokens：{res.total_llm_tokens}"
    )
    print(f"检出安全/合规风险：{len(res.findings)} 项")
    for f in res.findings:
        print(f"  - [{f.severity}] {f.category} (p={f.probability:.2f}) | {f.evidence}")
        print(f"      依据：{f.rule_ref}")
    if res.report_html_path:
        print(f"可视化报告：{res.report_html_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hmjev",
        description="HarmonyOS NEXT MobileJev — 基于 TypeSafe Jev 的鸿蒙 GUI 模拟点击与动态安全审计引擎",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dev = sub.add_parser("devices", help="列出通过 hdc 连接的鸿蒙设备")
    p_dev.set_defaults(func=cmd_devices)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--serial", help="指定鸿蒙设备 SN（hdc list targets）")
        p.add_argument("--driver", choices=["hdc", "hmdriver2"], help="底层驱动模式")
        p.add_argument("--model", help="Jev 模型版本（云端默认 jev-1.14.0，本地服务默认 .）")
        p.add_argument("--jev-url", help="Jev SystemOne 接口地址（例如本地 http://127.0.0.1:8090/v1/systemone）")
        p.add_argument(
            "--jev-images",
            action="store_true",
            help="将缩放后的设备截图一并发送给多模态 Jev 模型（/v1/systemone images）",
        )
        p.add_argument(
            "--brain",
            default="jev",
            choices=["jev", "llm", "hybrid", "grid_vlm", "ocr_hybrid"],
            help="决策引擎模式：jev | llm | hybrid | grid_vlm | ocr_hybrid (路径一：截图OCR+Jev优先，Grid+VLM兜底)",
        )
        p.add_argument(
            "--hybrid-conf",
            type=float,
            default=0.72,
            help="hybrid 模式下 Jev 直行置信度阈值（低于该值升级 LLM，本地2B建议 0.40-0.50）",
        )
        p.add_argument("--llm-provider", choices=["anthropic", "openai"], help="传统 LLM 协议类型")
        p.add_argument("--llm-model", help="传统 LLM 模型名称（默认读取 ~/.claude/settings.json 或环境变量）")
        p.add_argument("--llm-base-url", help="传统 LLM 接口地址")
        p.add_argument("--mock", action="store_true", help="使用内置鸿蒙模拟器 + Mock 模型离线演示")
        p.add_argument("--mock-jev", action="store_true", help="使用真实鸿蒙设备 + Mock Jev 决策联调")
        p.add_argument("--live-llm", action="store_true", help="在 --mock 模拟器下强制调用真实 LLM API")
        p.add_argument(
            "--mock-scenario",
            default="weakened_reject_crash",
            choices=["compliant", "weakened_reject_crash", "nagging_loop", "forged_policy_trap"],
            help="Mock 模拟器场景",
        )

    p_dump = sub.add_parser("dump", help="采集并打印归一化后的鸿蒙控件树索引")
    add_common(p_dump)
    p_dump.add_argument("--bundle", help="可选：先启动指定 BundleName")
    p_dump.set_defaults(func=cmd_dump)

    p_run = sub.add_parser("run", help="自然语言驱动鸿蒙模拟点击（classic mobile-jev 模式）")
    add_common(p_run)
    p_run.add_argument("--goal", required=True, help="自然语言目标，如：打开设置并进入 WLAN 页面")
    p_run.add_argument("--bundle", help="可选：先启动指定 BundleName")
    p_run.add_argument("--max-steps", type=int, default=12, help="最大执行步数")
    p_run.add_argument("--delay", type=float, default=0.35, help="每步操作后等待秒数")
    p_run.add_argument("--trace-dir", help="轨迹与 HTML 报告输出目录")
    p_run.set_defaults(func=cmd_run)

    p_audit = sub.add_parser("audit", help="鸿蒙应用动态隐私与安全合规遍历审计模式")
    add_common(p_audit)
    p_audit.add_argument("--bundle", default="com.demo.harmonyshop", help="待测鸿蒙应用 BundleName")
    p_audit.add_argument("--ability", default="EntryAbility", help="入口 Ability 名称")
    p_audit.add_argument("--max-steps", type=int, default=12, help="最大探索步数")
    p_audit.add_argument("--delay", type=float, default=0.4, help="每步操作后等待秒数")
    p_audit.add_argument("--trace-dir", help="轨迹与 HTML 报告输出目录")
    p_audit.set_defaults(func=cmd_audit)

    return parser


def main(argv: list[str] | None = None) -> int:
    _load_dotenv_if_present()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
