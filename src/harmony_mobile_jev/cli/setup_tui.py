"""Interactive terminal setup wizard (`hmjev setup` / `hmjev configure`) for new CLI users."""

from __future__ import annotations

import getpass
import os
import sys
from pathlib import Path
from typing import Any, Callable, TextIO

from ..core.config import BRAIN_MODE_OPTIONS, JEV_PRESETS, LLM_PRESETS
from .setup_service import (
    apply_and_save_setup,
    get_setup_snapshot,
    list_online_devices,
    probe_jev_connection,
    probe_llm_connection,
)


def _supports_color(stream: TextIO) -> bool:
    if os.getenv("NO_COLOR") is not None:
        return False
    return hasattr(stream, "isatty") and stream.isatty()


class TerminalSetupWizard:
    """Guided 4-step terminal configuration UI for Brain Mode, Jev API, LLM API, and Device."""

    def __init__(
        self,
        *,
        config_path: Path | None = None,
        input_fn: Callable[[str], str] | None = None,
        secret_fn: Callable[[str], str] | None = None,
        stream: TextIO | None = None,
    ) -> None:
        self.config_path = config_path
        self.stream = stream or sys.stdout
        self.color = _supports_color(self.stream)
        self._input = input_fn or input
        if secret_fn is not None:
            self._secret = secret_fn
        elif input_fn is not None:
            self._secret = input_fn
        else:
            self._secret = getpass.getpass

    def _c(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.color else text

    def _w(self, line: str = "") -> None:
        self.stream.write(line + "\n")
        self.stream.flush()

    def _ask(self, label: str, default: str = "") -> str:
        hint = f" [{default}]" if default else ""
        raw = self._input(f"  {label}{hint}: ").strip()
        return raw if raw else default

    def _ask_yes_no(self, label: str, default: bool = False) -> bool:
        hint = "Y/n" if default else "y/N"
        raw = self._input(f"  {label} ({hint}): ").strip().lower()
        if not raw:
            return default
        return raw in {"y", "yes", "1", "true"}

    def _ask_secret(self, label: str, current_masked: str, has_current: bool) -> str | None:
        hint = f" [当前: {current_masked}，直接回车保持不变]" if has_current else " [直接回车跳过]"
        raw = self._secret(f"  {label}{hint}: ").strip()
        return raw if raw else None

    def _choose_index(self, title: str, options: list[tuple[str, str]], default_idx: int = 0) -> int:
        self._w(f"\n{self._c('1;36', title)}")
        for i, (label, desc) in enumerate(options, start=1):
            marker = self._c("1;32", "●") if (i - 1) == default_idx else "○"
            desc_part = f" — {self._c('2', desc)}" if desc else ""
            self._w(f"  {marker} [{i}] {self._c('1', label)}{desc_part}")
        while True:
            raw = self._input(f"  请输入序号 [默认 {default_idx + 1}]: ").strip()
            if not raw:
                return default_idx
            if raw.isdigit() and 1 <= int(raw) <= len(options):
                return int(raw) - 1
            self._w(self._c("33", f"  ⚠️  请输入 1 ~ {len(options)} 之间的数字"))

    def run(self) -> int:
        snap = get_setup_snapshot(self.config_path)
        cur = snap["settings"]
        dev_info = list_online_devices()
        devices = dev_info.get("devices") or []

        self._w("")
        self._w(self._c("1;36", "╔══════════════════════════════════════════════════════════════╗"))
        self._w(self._c("1;36", "║        🛠️  HarmonyMobileJev 新手配置向导 (CLI Setup)         ║"))
        self._w(self._c("1;36", "╚══════════════════════════════════════════════════════════════╝"))
        self._w(f"  配置文件 : {snap['config_path']}")
        self._w(
            f"  Claude配置: {'已检测到 ~/.claude/settings.json (' + (snap['claude_model'] or 'auto') + ')' if snap['claude_detected'] else '未检测到'}"
        )
        self._w(
            f"  在线设备 : {len(devices)} 台" + (f" ({', '.join(devices)})" if devices else " (稍后可连接真机或使用 --mock)")
        )
        self._w(self._c("2", "  💡 提示：也可以运行 `hmjev ui` 或 `hmjev setup --web` 在浏览器中打开可视化设置界面。"))

        payload: dict[str, Any] = {}

        # ------------------------------------------------------------------
        # Step 1: Select Brain Mode (Hybrid / Pure Jev / Pure LLM)
        # ------------------------------------------------------------------
        brain_ids = [opt["id"] for opt in BRAIN_MODE_OPTIONS]
        default_brain_idx = brain_ids.index(cur["brain"]) if cur["brain"] in brain_ids else 0
        brain_choice_idx = self._choose_index(
            "Step 1/4 · 选择默认运行模式 (Brain Mode)",
            [(f"{o['title']}", o["summary"]) for o in BRAIN_MODE_OPTIONS],
            default_idx=default_brain_idx,
        )
        chosen_brain = brain_ids[brain_choice_idx]
        payload["brain"] = chosen_brain

        if chosen_brain == "hybrid":
            hc_str = self._ask(
                "Hybrid 切换阈值 hybrid_conf（低于此置信度自动切 LLM，推荐 0.35）",
                str(cur["hybrid_conf"]),
            )
            try:
                payload["hybrid_conf"] = round(min(max(float(hc_str), 0.05), 0.95), 2)
            except ValueError:
                payload["hybrid_conf"] = 0.35

        # ------------------------------------------------------------------
        # Step 2: Configure Jev API (System One)
        # ------------------------------------------------------------------
        need_jev = chosen_brain in {"hybrid", "jev"}
        if need_jev or self._ask_yes_no("当前为纯 LLM 模式，是否仍要预先配置 Jev API", default=False):
            default_jev_preset = 0
            for idx, p in enumerate(JEV_PRESETS):
                if p["base_url"] and p["base_url"] == cur["jev_base_url"]:
                    default_jev_preset = idx
                    break
            jp_idx = self._choose_index(
                "Step 2/4 · 配置 Jev API (System One 决策模型)",
                [(p["label"], p["base_url"] or "手动填写地址与模型名") for p in JEV_PRESETS],
                default_idx=default_jev_preset,
            )
            jp = JEV_PRESETS[jp_idx]
            default_url = jp["base_url"] or cur["jev_base_url"]
            default_model = jp["model"] or cur["jev_model"]
            payload["jev_base_url"] = self._ask("Jev SystemOne URL", default_url)
            payload["jev_model"] = self._ask("Jev Model 名称", default_model)
            is_local = any(h in payload["jev_base_url"] for h in ("127.0.0.1", "localhost", "0.0.0.0"))
            if not is_local:
                new_jev_key = self._ask_secret(
                    "TYPESAFE_API_KEY",
                    cur["jev_key_masked"],
                    bool(cur["has_jev_key"]),
                )
                if new_jev_key:
                    payload["typesafe_api_key"] = new_jev_key
        else:
            self._w(self._c("2", "\nStep 2/4 · 已跳过 Jev API 配置（纯 LLM 模式无需配置）"))

        # ------------------------------------------------------------------
        # Step 3: Configure LLM API (System Two)
        # ------------------------------------------------------------------
        need_llm = chosen_brain in {"hybrid", "llm"}
        if need_llm or self._ask_yes_no("当前为纯 Jev 模式，是否仍要预先配置 LLM API（便于随时 --reasoning）", default=False):
            default_llm_preset = 0 if snap["claude_detected"] else 3
            for idx, p in enumerate(LLM_PRESETS):
                if p["base_url"] and p["base_url"] == cur["llm_base_url"]:
                    default_llm_preset = idx
                    break
            lp_idx = self._choose_index(
                "Step 3/4 · 配置 LLM API (System Two 大模型)",
                [
                    (
                        p["label"],
                        (
                            f"已检测到 {snap['claude_base_url'] or 'anthropic'} / {snap['claude_model'] or 'auto'}"
                            if p["id"] == "claude_local" and snap["claude_detected"]
                            else (p["base_url"] or "自定义 Base URL 与 Model")
                        ),
                    )
                    for p in LLM_PRESETS
                ],
                default_idx=default_llm_preset,
            )
            lp = LLM_PRESETS[lp_idx]
            if lp["id"] == "claude_local":
                payload["llm_provider"] = "anthropic"
                if snap["claude_base_url"]:
                    payload["llm_base_url"] = snap["claude_base_url"]
                if snap["claude_model"]:
                    payload["llm_model"] = snap["claude_model"]
                self._w(self._c("32", "  ✓ 运行时将自动复用 ~/.claude/settings.json 中的凭据"))
            else:
                prov_default = lp["provider"] if lp["id"] != "custom" else cur["llm_provider"]
                prov = self._ask("LLM 协议 (anthropic / openai)", prov_default).lower()
                payload["llm_provider"] = prov if prov in {"anthropic", "openai"} else "openai"
                payload["llm_base_url"] = self._ask("LLM Base URL", lp["base_url"] or cur["llm_base_url"])
                payload["llm_model"] = self._ask("LLM Model 名称", lp["model"] or cur["llm_model"])
                new_llm_key = self._ask_secret(
                    "LLM API Key",
                    cur["llm_key_masked"],
                    bool(cur["has_llm_key"]),
                )
                if new_llm_key:
                    payload["llm_api_key"] = new_llm_key
        else:
            self._w(self._c("2", "\nStep 3/4 · 已跳过 LLM API 配置（纯 Jev 模式无需配置）"))

        # ------------------------------------------------------------------
        # Step 4: Device & Runtime Defaults + Optional Connectivity Probe
        # ------------------------------------------------------------------
        self._w(f"\n{self._c('1;36', 'Step 4/4 · 设备与运行默认参数')}")
        drv = self._ask("默认设备驱动 (auto 守护优先 / hmdriver2 / hdc)", cur["driver"]).lower()
        payload["driver"] = drv if drv in {"auto", "hdc", "hmdriver2"} else "auto"
        default_sn = cur["serial"] or (devices[0] if len(devices) == 1 else "")
        payload["serial"] = self._ask("默认鸿蒙设备 SN（留空自动选择）", default_sn)
        steps_str = self._ask("默认最大步数 max_steps", str(cur["max_steps"]))
        payload["max_steps"] = int(steps_str) if steps_str.isdigit() else cur["max_steps"]
        payload["vision"] = self._ask_yes_no(
            "默认每步都上传截图视觉？（建议 N：无图更快，遇视觉盲区会自动按需抓图）",
            default=bool(cur["vision"]),
        )

        result = apply_and_save_setup(payload, config_path=self.config_path)
        new_snap = result["snapshot"]
        new_cfg = new_snap["settings"]

        self._w("")
        self._w(self._c("1;32", f"✅ 配置已保存到 {result['saved_path']}"))
        self._w("  ─────────────────────────────────────────────")
        self._w(f"  运行模式  : {new_cfg['brain']}" + (f" (hybrid_conf={new_cfg['hybrid_conf']})" if new_cfg["brain"] == "hybrid" else ""))
        self._w(f"  Jev API   : {new_cfg['jev_base_url']} | model={new_cfg['jev_model']} | key={new_cfg['jev_key_masked']}")
        self._w(f"  LLM API   : {new_cfg['llm_provider']} | model={new_cfg['llm_model'] or 'auto'} | key={new_cfg['llm_key_masked']}")
        self._w(f"  设备默认  : driver={new_cfg['driver']} | max_steps={new_cfg['max_steps']} | vision={new_cfg['vision']}")
        self._w("  ─────────────────────────────────────────────")

        if self._ask_yes_no("是否立即测试已配置的 API 连通性", default=False):
            if chosen_brain in {"hybrid", "jev"}:
                self._w("  ⏳ 正在测试 Jev API...")
                r_jev = probe_jev_connection(
                    base_url=new_cfg["jev_base_url"],
                    model=new_cfg["jev_model"],
                    config_path=self.config_path,
                )
                icon = "🟢" if r_jev["ok"] else "🔴"
                self._w(f"  {icon} {r_jev['message']}")
            if chosen_brain in {"hybrid", "llm"}:
                self._w("  ⏳ 正在测试 LLM API...")
                r_llm = probe_llm_connection(
                    provider=new_cfg["llm_provider"],
                    base_url=new_cfg["llm_base_url"],
                    model=new_cfg["llm_model"],
                    config_path=self.config_path,
                )
                icon = "🟢" if r_llm["ok"] else "🔴"
                self._w(f"  {icon} {r_llm['message']}")

        self._w("")
        self._w(self._c("1", "🚀 现在就可以直接运行测试："))
        self._w(f"   {self._c('36', new_snap['sample_command'])}")
        self._w(f"   {self._c('2', '离线模拟器体验: hmjev run \"打开设置并进入 WLAN 页面\" --mock')}")
        self._w("")
        return 0
