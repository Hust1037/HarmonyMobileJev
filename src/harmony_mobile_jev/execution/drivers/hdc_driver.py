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

from .base import resolve_app_bundle_with_lookup


class HdcError(RuntimeError):
    """Raised when an `hdc` command fails."""


_AUXILIARY_FG_BUNDLES = frozenset({
    "com.huawei.shell_assistant",
    "com.ohos.systemui",
    "com.ohos.sceneboard",
    "com.ohos.launcher",
    "com.huawei.hmos.launcher",
})


def parse_all_foreground_missions_from_aa_dump(out: str) -> list[tuple[str, str]]:
    """Return every `(bundle, ability)` block marked `state #FOREGROUND` in `aa dump -l`."""
    candidates: list[tuple[str, str]] = []
    for block in re.split(r"(?=Mission ID #|AbilityRecord ID #)", out):
        if not re.search(r"state\s+#FOREGROUND", block, re.IGNORECASE):
            continue
        m_bundle = re.search(r"bundle\s+name\s*\[([^\]]+)\]", block, re.IGNORECASE)
        m_ability = re.search(r"main\s+name\s*\[([^\]]+)\]", block, re.IGNORECASE)
        if m_bundle:
            bundle = m_bundle.group(1).strip()
            ability = m_ability.group(1).strip() if m_ability else ""
            if bundle:
                candidates.append((bundle, ability))
    return candidates


def parse_foreground_from_aa_dump(out: str) -> tuple[str, str]:
    """Parse active `#FOREGROUND` mission (bundle, ability), preferring real app missions over shell hosts."""
    candidates = parse_all_foreground_missions_from_aa_dump(out)
    for bundle, ability in candidates:
        if bundle not in _AUXILIARY_FG_BUNDLES:
            return bundle, ability
    return candidates[0] if candidates else ("", "")


def resolve_main_ability_from_meta(raw: str) -> str | None:
    """Extract launchable main ability name from `bm dump -n` JSON output."""
    m_main = re.search(r'"mainElementName"\s*:\s*"([^"]+)"', raw)
    if m_main and m_main.group(1):
        return m_main.group(1)
    m_name = re.search(r'"name"\s*:\s*"([^"]*MainAbility)"', raw)
    if m_name:
        return m_name.group(1)
    return None


def match_bundle_label_in_meta(raw: str, query: str) -> bool:
    """Return True if a readable app label/name in `bm dump -n` metadata matches `query`."""
    q = query.strip().lower()
    if not q or not raw:
        return False
    for m in re.finditer(r'"(?:label|appName|bundleName)"\s*:\s*"([^"]+)"', raw):
        val = m.group(1).strip()
        if val and not val.startswith("$string:") and q in val.lower():
            return True
    return False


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
        self._bundle_meta_cache: dict[str, str] = {}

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
        return parse_foreground_from_aa_dump(out)

    def _recv_remote_layout(self) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="hmjev_") as tmpdir:
            local_file = Path(tmpdir) / "layout.json"
            self._run(["file", "recv", self.REMOTE_LAYOUT_PATH, str(local_file)])
            raw = local_file.read_text(encoding="utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise HdcError(f"Corrupted or truncated dumpLayout JSON: {exc}") from exc
        if not isinstance(parsed, dict) or not parsed:
            raise HdcError("Empty layout JSON returned by uitest dumpLayout")
        return parsed

    def dump_layout(self) -> dict[str, Any]:
        self._shell(f"rm -f {self.REMOTE_LAYOUT_PATH} && uitest dumpLayout -p {self.REMOTE_LAYOUT_PATH}")
        return self._recv_remote_layout()

    def observe_snapshot(self) -> tuple[str, str, dict[str, Any]]:
        """Fetch foreground app and layout tree, merging `aa dump` + `dumpLayout` into 1 shell call."""
        if (
            type(self).get_foreground_app is HdcUitestDriver.get_foreground_app
            and type(self).dump_layout is HdcUitestDriver.dump_layout
        ):
            marker = "__HMJEV_SPLIT__"
            combined = self._shell(
                f"aa dump -l; echo {marker}; rm -f {self.REMOTE_LAYOUT_PATH} && uitest dumpLayout -p {self.REMOTE_LAYOUT_PATH}",
                check=False,
            )
            if marker in combined:
                aa_out, _, dump_out = combined.partition(marker)
                fg_bundle, fg_ability = parse_foreground_from_aa_dump(aa_out)
                if "error" in dump_out.lower() and "saved" not in dump_out.lower():
                    return fg_bundle, fg_ability, self.dump_layout()
                try:
                    return fg_bundle, fg_ability, self._recv_remote_layout()
                except HdcError:
                    return fg_bundle, fg_ability, self.dump_layout()
        fg_bundle, fg_ability = self.get_foreground_app()
        return fg_bundle, fg_ability, self.dump_layout()

    def _get_bundle_meta(self, bundle_name: str) -> str:
        cached = self._bundle_meta_cache.get(bundle_name)
        if cached is not None:
            return cached
        raw = self._shell(f"bm dump -n {shlex.quote(bundle_name)}", check=False)
        self._bundle_meta_cache[bundle_name] = raw
        return raw

    def _resolve_main_ability(self, bundle_name: str) -> str | None:
        return resolve_main_ability_from_meta(self._get_bundle_meta(bundle_name))

    def find_app_bundle(self, app_query: str, installed_apps: list[str] | None = None) -> str | None:
        """Query HarmonyOS `bm dump -n` labels for third-party bundles when alias match misses."""
        q = app_query.strip().lower()
        bundles = installed_apps if installed_apps is not None else self.list_installed_apps()
        return resolve_app_bundle_with_lookup(
            q,
            bundles,
            label_lookup=lambda b: match_bundle_label_in_meta(self._get_bundle_meta(b), q),
        )

    def start_app(self, bundle_name: str, ability_name: str = "EntryAbility") -> None:
        b = shlex.quote(bundle_name)
        a = shlex.quote(ability_name)
        out = self._shell(f"aa start -b {b} -a {a}", check=False)
        if "error:" in out.lower() or "failed" in out.lower():
            resolved = self._resolve_main_ability(bundle_name)
            if resolved and resolved != ability_name:
                out2 = self._shell(f"aa start -b {b} -a {shlex.quote(resolved)}", check=False)
                if "error:" not in out2.lower() and "failed" not in out2.lower():
                    return
                out = out2
            raise HdcError(f"Failed to start {bundle_name}: {out.strip()}")

    def force_stop_app(self, bundle_name: str) -> None:
        b = shlex.quote(bundle_name)
        self._shell(f"aa force-stop {b}", check=False)

    def tap(self, x: int, y: int) -> None:
        self._shell(f"uitest uiInput click {int(x)} {int(y)}")

    def long_press(self, x: int, y: int) -> None:
        self._shell(f"uitest uiInput longClick {int(x)} {int(y)}")

    def press_enter(self) -> None:
        # OHOS KeyCode KEYCODE_ENTER = 2054
        self._shell("uitest uiInput keyEvent 2054", check=False)

    def input_text(
        self,
        x: int,
        y: int,
        text: str,
        *,
        clear: bool = False,
        submit: bool = False,
    ) -> None:
        """Focus (x, y), optionally clear existing text, input UTF-8 text, and optionally submit."""
        self.tap(x, y)
        if clear:
            # Select All (Ctrl+A: 2072 + 2017) + Delete (2055)
            self._shell("uitest uiInput keyEvent 2072 2017", check=False)
            self._shell("uitest uiInput keyEvent 2055", check=False)
        quoted = shlex.quote(text)
        out = self._shell(
            f"uitest uiInput inputText {int(x)} {int(y)} {quoted}", check=False
        )
        if "error" in out.lower() or "fail" in out.lower():
            # Fallback for older uitest builds: try inputText without coordinates
            self._shell(f"uitest uiInput inputText {quoted}", check=False)
        if submit:
            self.press_enter()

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
        if save_path.exists():
            save_path.unlink()
        cap_out = self._shell(
            f"rm -f {self.REMOTE_SCREENSHOT_PATH} && uitest screenCap -p {self.REMOTE_SCREENSHOT_PATH}",
            check=False,
        )
        if "error" in cap_out.lower() and "saved" not in cap_out.lower():
            return None
        try:
            self._run(["file", "recv", self.REMOTE_SCREENSHOT_PATH, str(save_path)])
            return save_path if (save_path.is_file() and save_path.stat().st_size > 0) else None
        except HdcError:
            return None
