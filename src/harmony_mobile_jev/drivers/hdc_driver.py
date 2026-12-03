"""Zero-dependency HarmonyOS NEXT driver built directly on `hdc` + `uitest`."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


class HdcError(RuntimeError):
    """Raised when an `hdc` command fails."""


def resolve_hdc_bin(hdc_bin: str | None = None) -> str:
    """Resolve `hdc` binary from explicit arg, env, PATH, or DevEco Studio SDK."""
    if hdc_bin and hdc_bin != "hdc":
        return hdc_bin
    env_hdc = os.getenv("HDC_BIN")
    if env_hdc and Path(env_hdc).is_file():
        return env_hdc
    found = shutil.which("hdc")
    if found:
        return found
    candidates = [
        Path("/Applications/DevEco-Studio.app/Contents/sdk/default/openharmony/toolchains/hdc"),
        Path("/Applications/DevEco-Studio.app/Contents/sdk/default/hms/toolchains/hdc"),
        Path.home() / "Library/OpenHarmony/Sdk/default/openharmony/toolchains/hdc",
        Path.home() / "Library/Huawei/Sdk/default/openharmony/toolchains/hdc",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return hdc_bin or "hdc"


class HdcUitestDriver:
    """Drive a HarmonyOS NEXT device via `hdc shell uitest` without extra packages."""

    REMOTE_LAYOUT_PATH = "/data/local/tmp/hmjev_layout.json"
    REMOTE_SCREENSHOT_PATH = "/data/local/tmp/hmjev_screen.png"

    def __init__(
        self,
        serial: str | None = None,
        hdc_bin: str = "hdc",
        timeout_sec: float = 15.0,
    ) -> None:
        self.serial = serial
        self.hdc_bin = resolve_hdc_bin(hdc_bin)
        self.timeout_sec = timeout_sec

    @classmethod
    def list_devices(cls, hdc_bin: str = "hdc") -> list[str]:
        resolved = resolve_hdc_bin(hdc_bin)
        proc = subprocess.run(
            [resolved, "list", "targets"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode != 0:
            raise HdcError(proc.stderr.strip() or "Failed to run `hdc list targets`")
        devices: list[str] = []
        for line in proc.stdout.splitlines():
            clean = line.strip()
            if clean and clean != "[Empty]":
                devices.append(clean)
        return devices

    def _base_cmd(self) -> list[str]:
        cmd = [self.hdc_bin]
        if self.serial:
            cmd.extend(["-t", self.serial])
        return cmd

    def _run(self, args: list[str], check: bool = True) -> str:
        cmd = self._base_cmd() + args
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.timeout_sec,
        )
        if check and proc.returncode != 0:
            raise HdcError(
                f"HDC command failed ({proc.returncode}): {' '.join(cmd)}\n"
                f"stdout={proc.stdout.strip()}\nstderr={proc.stderr.strip()}"
            )
        return proc.stdout

    def _shell(self, shell_cmd: str, check: bool = True) -> str:
        return self._run(["shell", shell_cmd], check=check)

    def list_installed_apps(self) -> list[str]:
        out = self._shell("bm dump -a", check=False)
        bundles: list[str] = []
        for line in out.splitlines():
            token = line.strip()
            if "." in token and " " not in token and not token.startswith("ID"):
                bundles.append(token)
        return sorted(set(bundles))

    def get_foreground_app(self) -> tuple[str, str]:
        """Parse the active `#FOREGROUND` mission from `aa dump -l`, defaulting to SceneBoard launcher."""
        out = self._shell("aa dump -l", check=False)
        for block in re.split(r"(?=Mission ID #|AbilityRecord ID #)", out):
            if not re.search(r"state\s+#FOREGROUND", block, re.IGNORECASE):
                continue
            m_bundle = re.search(r"bundle\s+name\s*\[([^\]]+)\]", block, re.IGNORECASE)
            m_ability = re.search(r"main\s+name\s*\[([^\]]+)\]", block, re.IGNORECASE)
            if m_bundle:
                bundle = m_bundle.group(1).strip()
                ability = m_ability.group(1).strip() if m_ability else ""
                return bundle, ability
        return "com.ohos.sceneboard", "MainAbility"

    def dump_layout(self) -> dict[str, Any]:
        self._shell(f"uitest dumpLayout -p {self.REMOTE_LAYOUT_PATH}")
        with tempfile.TemporaryDirectory(prefix="hmjev_") as tmpdir:
            local_file = Path(tmpdir) / "layout.json"
            self._run(["file", "recv", self.REMOTE_LAYOUT_PATH, str(local_file)])
            raw = local_file.read_text(encoding="utf-8", errors="replace")
        return json.loads(raw)

    def _resolve_main_ability(self, bundle_name: str) -> str | None:
        raw = self._shell(f"bm dump -n {shlex.quote(bundle_name)}", check=False)
        m_main = re.search(r'"mainElementName"\s*:\s*"([^"]+)"', raw)
        if m_main and m_main.group(1):
            return m_main.group(1)
        m_name = re.search(r'"name"\s*:\s*"([^"]*MainAbility)"', raw)
        if m_name:
            return m_name.group(1)
        return None

    def start_app(self, bundle_name: str, ability_name: str = "EntryAbility") -> None:
        b = shlex.quote(bundle_name)
        a = shlex.quote(ability_name)
        out = self._shell(f"aa start -b {b} -a {a}", check=False)
        if "error:" in out.lower() or "failed" in out.lower():
            resolved = self._resolve_main_ability(bundle_name)
            if resolved and resolved != ability_name:
                self._shell(f"aa start -b {b} -a {shlex.quote(resolved)}", check=False)

    def force_stop_app(self, bundle_name: str) -> None:
        b = shlex.quote(bundle_name)
        self._shell(f"aa force-stop {b}", check=False)

    def tap(self, x: int, y: int) -> None:
        self._shell(f"uitest uiInput click {int(x)} {int(y)}")

    def input_text(self, x: int, y: int, text: str) -> None:
        """Input text into (x, y); gracefully handle non-ASCII Chinese text."""
        self.tap(x, y)
        is_ascii = all(ord(ch) < 128 for ch in text)
        quoted = shlex.quote(text)
        if is_ascii:
            self._shell(f"uitest uiInput inputText {int(x)} {int(y)} {quoted}")
        else:
            # HarmonyOS NEXT uitest 5.x supports inputText directly on newer builds;
            # fall back to clipboard paste if needed.
            out = self._shell(
                f"uitest uiInput inputText {int(x)} {int(y)} {quoted}", check=False
            )
            if "error" in out.lower() or "fail" in out.lower():
                # Clipboard fallback key combo Ctrl+V (2072 + 2038 in OHOS KeyCode)
                self._shell("uitest uiInput keyEvent 2072 2038", check=False)

    def swipe(
        self, x1: int, y1: int, x2: int, y2: int, speed: int = 1200
    ) -> None:
        self._shell(
            f"uitest uiInput swipe {int(x1)} {int(y1)} {int(x2)} {int(y2)} {int(speed)}"
        )

    def press_back(self) -> None:
        self._shell("uitest uiInput keyEvent Back")

    def press_home(self) -> None:
        self._shell("uitest uiInput keyEvent Home")

    def screenshot(self, save_path: Path) -> Path | None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        self._shell(f"uitest screenCap -p {self.REMOTE_SCREENSHOT_PATH}", check=False)
        try:
            self._run(["file", "recv", self.REMOTE_SCREENSHOT_PATH, str(save_path)])
            return save_path if save_path.exists() else None
        except HdcError:
            return None
