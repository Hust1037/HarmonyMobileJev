"""Argument parser construction for the `hmjev` / `hmrun` CLI."""

from __future__ import annotations

import argparse
from typing import Any

from .helpers import VALID_BRAINS, default_hybrid_conf


def build_cli_parser(
    *,
    cmd_devices: Any,
    cmd_ping: Any,
    cmd_status: Any,
    cmd_setup: Any,
    cmd_ui: Any,
    cmd_configure: Any,
    cmd_dump: Any,
    cmd_run: Any,
    cmd_audit: Any,
    cmd_web: Any = None,
) -> argparse.ArgumentParser:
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
            "--jev-single-choice",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="开启或关闭 Mobilerun 风格单选择框 Jev 调用（--jev-single-choice / --no-jev-single-choice）",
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
            help="决策引擎模式：jev | llm | hybrid",
        )
        p.add_argument(
            "--hybrid-conf",
            type=float,
            default=default_hybrid_conf(),
            help="hybrid 模式 Jev 置信度下限阈值",
        )
        p.add_argument(
            "--checklist",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="启用清单模式：封闭打勾规则 + Jev 多步执行（默认读取 HMJEV_CHECKLIST_MODE）",
        )
        p.add_argument(
            "--speculative",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="启用异步只读安全投机流水线：后台跑 LLM 时 Jev 先执行非高危导航步（默认读取 HMJEV_SPECULATIVE）",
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
    p_dump.add_argument("--jev", action="store_true", help="输出发给 Jev 的结构化视图与 interactive_criteria")
    p_dump.add_argument("-g", "--goal", dest="goal", default="", help="可选：配合 --jev 使用的任务目标文本")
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

    p_audit = sub.add_parser("audit", help="鸿蒙应用动态安全触发遍历模式（Jev 巡航 + L2a 破障 + PUA 场景剧本）")
    add_common(p_audit)
    p_audit.add_argument("bundle_pos", nargs="?", metavar="BUNDLE", help="待测鸿蒙应用 BundleName")
    p_audit.add_argument("--bundle", dest="bundle", default=None, help="待测鸿蒙应用 BundleName（默认 com.demo.harmonyshop）")
    p_audit.add_argument("--ability", default="EntryAbility", help="入口 Ability 名称")
    p_audit.add_argument("--steps", "--max-steps", dest="max_steps", type=int, default=None, help="最大探索步数（默认 15）")
    p_audit.add_argument("--budget", dest="time_budget_sec", type=float, default=None, help="可选：最大墙钟时间预算（秒），到时主动收尾")
    p_audit.add_argument(
        "--scenario",
        dest="scenario",
        choices=["general", "enforce-grant", "clipboard-leak", "contact-leak", "fake-ability", "cookie-leak"],
        default="general",
        help="安全触发场景剧本（默认 general；支持 enforce-grant / clipboard-leak / contact-leak / fake-ability / cookie-leak）",
    )
    p_audit.add_argument("--focus", dest="focus", default=None, help="可选：本次优先触发的安全行为焦点关键词（如：剪贴板 搜索 权限）")
    p_audit.add_argument("--delay", type=float, default=0.4, help="每步操作后等待秒数")
    p_audit.add_argument("--trace-dir", help="轨迹与 HTML 报告输出目录")
    p_audit.set_defaults(func=cmd_audit)

    if cmd_web is not None:
        p_web = sub.add_parser(
            "web",
            help="启动本地实时可视化决策工作台（左轨迹提示词 + 右实时手机画面与交互式 SoM 标注）",
        )
        p_web.add_argument("--port", type=int, default=8766, help="Web 工作台监听端口（默认 8766）")
        p_web.add_argument("--no-browser", action="store_true", help="启动服务但不自动打开浏览器")
        p_web.add_argument("--traces-dir", default="traces", help="轨迹与截图目录（默认 traces）")
        p_web.set_defaults(func=cmd_web)

    return parser
