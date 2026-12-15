"""HarmonyOS NEXT device drivers (daemon-first hmdriver2, HDC/uitest, offline mock)."""

from __future__ import annotations

import importlib.util

from .base import HarmonyDriver
from .hdc_driver import HdcError, HdcUitestDriver, resolve_hdc_bin
from .hmdriver2_driver import HmDriver2Adapter
from .mock_driver import MockHarmonyDriver
from .portal_driver import PortalDriver, PortalError


def hmdriver2_available() -> bool:
    """Return True if optional high-speed `hmdriver2` daemon package is importable."""
    return importlib.util.find_spec("hmdriver2") is not None


def create_harmony_driver(
    driver_mode: str = "auto",
    *,
    serial: str | None = None,
) -> tuple[HarmonyDriver, str]:
    """Create a HarmonyOS driver (`portal` -> `hm_portal`, `hmdriver2`, `hdc`, or `auto`)."""
    mode = (driver_mode or "auto").strip().lower()
    sn_label = serial or "auto"

    if mode == "portal":
        return PortalDriver(serial=serial), f"hm_portal daemon (serial={sn_label})"

    if mode == "hmdriver2":
        return HmDriver2Adapter(serial=serial), f"hmdriver2 daemon (serial={sn_label})"

    if mode == "auto":
        try:
            return HmDriver2Adapter(serial=serial), f"hmdriver2 daemon (serial={sn_label})"
        except Exception as exc:
            reason = "hmdriver2 not installed" if "not installed" in str(exc) else "daemon unavailable"
            return HdcUitestDriver(serial=serial), f"hdc (auto fallback: {reason}, serial={sn_label})"

    return HdcUitestDriver(serial=serial), f"hdc (serial={sn_label})"


__all__ = [
    "HarmonyDriver",
    "HdcError",
    "HdcUitestDriver",
    "HmDriver2Adapter",
    "MockHarmonyDriver",
    "PortalDriver",
    "PortalError",
    "create_harmony_driver",
    "hmdriver2_available",
    "resolve_hdc_bin",
]
