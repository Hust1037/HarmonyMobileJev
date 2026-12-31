"""Thread-safe session manager orchestrating live runs, SSE broadcasts, and frame preview."""

from __future__ import annotations

import argparse
import io
import json
import os
import queue
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from ..cli.helpers import build_driver, build_jev, build_llm, resolve_context_window, resolve_vision_flags
from ..cli.setup_service import list_online_devices
from ..core.config import apply_runtime_config, load_user_config, save_user_config
from ..execution.drivers.hdc_driver import HdcUitestDriver
from ..runtime.agent import HarmonyMobileJevAgent
from ..runtime.audit_scenarios import (
    AUDIT_SCENARIO_META,
    get_default_scenario_focus_map,
    load_custom_scenario_prompts,
    normalize_scenario_name,
)
from .trace_store import rewrite_step_media_urls, to_trace_file_url

_PRESET_APPS = (
    "com.gaosheng.mall",
    "com.weibaoleapphm.cn",
    "com.quickwords.happy.next",
    "uni.app.UNI9635E1A",
)


def _make_run_trace_dir(traces_root: Path, mode: str) -> Path:
    from datetime import datetime

    prefix = "audit" if mode == "audit" else "goal"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    d = traces_root / f"{prefix}_{stamp}"
    idx = 1
    while d.exists():
        idx += 1
        d = traces_root / f"{prefix}_{stamp}_{idx}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _encode_jpeg_bytes(img_path: Path, max_dim: int = 768, quality: int = 78) -> bytes | None:
    if not img_path.is_file():
        return None
    try:
        from PIL import Image

        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((max_dim, max_dim))
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=quality)
            return buf.getvalue()
    except Exception:
        try:
            return img_path.read_bytes()
        except Exception:
            return None


def _build_args_namespace(params: dict[str, Any]) -> argparse.Namespace:
    driver_name = str(params.get("driver") or "hmdriver2").strip().lower()
    is_mock = driver_name == "mock" or bool(params.get("mock", False))
    brain = str(params.get("brain") or "hybrid").strip().lower()
    if brain not in {"jev", "llm", "hybrid"}:
        brain = "hybrid"
    max_steps = max(1, min(int(params.get("steps") or 30), 200))
    delay = max(0.0, min(float(params.get("delay") if params.get("delay") is not None else 0.35), 5.0))
    bundle = str(params.get("bundle") or "").strip() or None
    vision_raw = params.get("vision")
    vision = bool(vision_raw) if vision_raw is not None else (None if not is_mock else False)
    return argparse.Namespace(
        mock=is_mock,
        mock_scenario=str(params.get("mock_scenario") or "weakened_reject_crash"),
        driver="auto" if is_mock else driver_name,
        serial=(str(params.get("serial") or "").strip() or None),
        brain=brain,
        provider=None,
        reasoning=None,
        vision=vision,
        jev_images=bool(params.get("jev_images", False)),
        jev_model=None,
        jev_url=None,
        model=None,
        llm_model=None,
        llm_base_url=None,
        mock_jev=is_mock,
        live_llm=False,
        hybrid_conf=float(params.get("hybrid_conf") or 0.35),
        max_steps=max_steps,
        context_window=None,
        bundle=bundle,
        bundle_pos=bundle,
        delay=delay,
        jev_single_choice=None,
    )


class WorkbenchSessionManager:
    """Manages active Web Workbench execution, live SSE subscribers, and frame previews."""

    def __init__(self, traces_root: Path | None = None, config_path: Path | None = None) -> None:
        self.traces_root = Path(traces_root) if traces_root is not None else Path("traces")
        self.config_path = config_path
        self._lock = threading.RLock()
        self._frame_lock = threading.Lock()
        self._subscribers: list[queue.Queue[str]] = []
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self.status: str = "idle"  # "idle" | "running" | "stopping"
        self.active_run: dict[str, Any] = self._empty_run()
        self._last_idle_frame: bytes | None = None
        self._last_idle_frame_ts: float = 0.0
        self._latest_shot_path: Path | None = None

    @staticmethod
    def _empty_run() -> dict[str, Any]:
        return {
            "trace_name": "",
            "mode": "audit",
            "brain": "hybrid",
            "scenario": "enforce-grant",
            "scenario_prompt": "",
            "goal": "",
            "bundle": "",
            "driver": "hmdriver2",
            "steps": [],
            "findings": [],
            "metrics": {},
            "summary": None,
            "error": None,
            "latest_screenshot_url": None,
            "latest_screen_size": [1260, 2720],
            "latest_som_boxes": [],
        }

    def get_scenario_prompts(self) -> dict[str, Any]:
        default_map = get_default_scenario_focus_map()
        custom_map = load_custom_scenario_prompts(self.config_path)
        return {
            "ok": True,
            "scenarios": [
                {
                    **meta,
                    "default_prompt": default_map.get(meta["id"], ""),
                    "custom_prompt": custom_map.get(meta["id"], ""),
                    "effective_prompt": custom_map.get(meta["id"]) or default_map.get(meta["id"], ""),
                    "customized": bool(
                        custom_map.get(meta["id"])
                        and custom_map.get(meta["id"]) != default_map.get(meta["id"], "")
                    ),
                }
                for meta in AUDIT_SCENARIO_META
            ],
        }

    def save_scenario_prompt(self, payload: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        default_map = get_default_scenario_focus_map()
        current = load_user_config(self.config_path)
        raw_existing = current.get("audit_scenario_prompts")
        prompt_map: dict[str, str] = {}
        if isinstance(raw_existing, dict):
            for k, v in raw_existing.items():
                nk = str(k or "").strip().lower().replace("_", "-")
                sv = str(v or "").strip()
                if nk in default_map and sv and sv != default_map[nk]:
                    prompt_map[nk] = sv

        saved_scenario = ""
        if isinstance(payload.get("prompts"), dict):
            for raw_k, raw_v in payload["prompts"].items():
                nk = str(raw_k or "").strip().lower().replace("_", "-")
                if nk not in default_map:
                    continue
                val = str(raw_v or "").strip()
                if val and val != default_map[nk]:
                    prompt_map[nk] = val
                else:
                    prompt_map.pop(nk, None)
        else:
            raw_scen = str(payload.get("scenario") or "").strip().lower().replace("_", "-")
            if raw_scen not in default_map:
                return False, {"ok": False, "error": f"未知场景：{raw_scen or '(empty)'}"}
            saved_scenario = normalize_scenario_name(raw_scen)
            val = str(payload.get("prompt") or "").strip()
            if val and val != default_map[saved_scenario]:
                prompt_map[saved_scenario] = val
            else:
                prompt_map.pop(saved_scenario, None)

        if prompt_map:
            current["audit_scenario_prompts"] = prompt_map
        else:
            current.pop("audit_scenario_prompts", None)
        save_user_config(current, self.config_path)
        if self.config_path is None:
            if prompt_map:
                os.environ["HMJEV_AUDIT_SCENARIO_PROMPTS"] = json.dumps(prompt_map, ensure_ascii=False)
            else:
                os.environ.pop("HMJEV_AUDIT_SCENARIO_PROMPTS", None)
        return True, {**self.get_scenario_prompts(), "saved_scenario": saved_scenario}

    # ------------------------------------------------------------------
    # SSE subscription & broadcast
    # ------------------------------------------------------------------
    def subscribe(self) -> queue.Queue[str]:
        q: queue.Queue[str] = queue.Queue(maxsize=128)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[str]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def _broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False, default=str)
        frame = f"event: {event_type}\ndata: {data}\n\n"
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(frame)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(frame)
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Device / App discovery & live frame preview
    # ------------------------------------------------------------------
    def list_devices(self) -> dict[str, Any]:
        try:
            return list_online_devices()
        except Exception as exc:
            return {"ok": False, "devices": [], "error": str(exc)}

    def list_apps(self, serial: str | None = None) -> list[str]:
        try:
            driver = HdcUitestDriver(serial=serial or None)
            raw = driver.list_installed_apps()
            third_party = sorted(
                b for b in raw if b and not b.startswith(("com.ohos.", "com.huawei.", "com.atomicservice."))
            )
            combined: list[str] = list(_PRESET_APPS)
            for b in third_party:
                if b not in combined:
                    combined.append(b)
            return combined[:120]
        except Exception:
            return list(_PRESET_APPS)

    def capture_live_frame(self, *, serial: str | None = None, refresh: bool = False) -> bytes | None:
        """Serve active step screenshot during runs, or throttled idle preview via HDC."""
        with self._lock:
            is_active = self.status in {"running", "stopping"}
            active_shot = self._latest_shot_path
        if is_active:
            if active_shot is not None and active_shot.is_file():
                return _encode_jpeg_bytes(active_shot)
            return None
        if not refresh and self._last_idle_frame is not None:
            return self._last_idle_frame
        now = time.monotonic()
        if (now - self._last_idle_frame_ts) < 0.8 and self._last_idle_frame is not None:
            return self._last_idle_frame
        if not self._frame_lock.acquire(blocking=False):
            return self._last_idle_frame
        try:
            with tempfile.TemporaryDirectory(prefix="hmjev_live_") as td:
                tmp_png = Path(td) / "live.png"
                saved = HdcUitestDriver(serial=serial or None).screenshot(tmp_png)
                if saved is None or not saved.is_file():
                    return self._last_idle_frame
                jpg = _encode_jpeg_bytes(saved, max_dim=768, quality=76)
                if jpg:
                    self._last_idle_frame = jpg
                    self._last_idle_frame_ts = time.monotonic()
                return self._last_idle_frame
        except Exception:
            return self._last_idle_frame
        finally:
            self._frame_lock.release()

    # ------------------------------------------------------------------
    # Run lifecycle
    # ------------------------------------------------------------------
    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": self.status,
                "active_run": dict(self.active_run),
                "presets": list(_PRESET_APPS),
                "defaults": {
                    "mode": "audit",
                    "driver": os.getenv("HARMONY_DRIVER", "hmdriver2"),
                    "brain": os.getenv("HMJEV_BRAIN", "hybrid"),
                    "scenario": "enforce-grant",
                    "steps": 30,
                    "budget": 90,
                    "bundle": "com.gaosheng.mall",
                },
            }

    def start_run(self, params: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        with self._lock:
            if self.status in {"running", "stopping"}:
                return False, {"ok": False, "error": "已有任务正在运行中，请先停止当前任务。"}
            mode = str(params.get("mode") or "audit").strip().lower()
            if mode not in {"audit", "goal"}:
                mode = "audit"
            self._stop_event = threading.Event()
            trace_dir = _make_run_trace_dir(self.traces_root, mode)
            trace_name = trace_dir.name
            self.status = "running"
            self._latest_shot_path = None
            self.active_run = {
                "trace_name": trace_name,
                "mode": mode,
                "brain": str(params.get("brain") or "hybrid"),
                "scenario": str(params.get("scenario") or "enforce-grant"),
                "scenario_prompt": str(params.get("scenario_prompt") or "").strip(),
                "goal": str(params.get("goal") or ""),
                "bundle": str(params.get("bundle") or "com.gaosheng.mall"),
                "driver": str(params.get("driver") or "hmdriver2"),
                "steps": [],
                "findings": [],
                "metrics": {},
                "summary": None,
                "error": None,
                "latest_screenshot_url": None,
                "latest_screen_size": [1260, 2720],
                "latest_som_boxes": [],
            }
            snapshot = dict(self.active_run)
        self._broadcast("run_started", {"status": "running", "active_run": snapshot})
        t = threading.Thread(
            target=self._run_worker,
            args=(params, trace_dir, self._stop_event),
            daemon=True,
        )
        self._worker = t
        t.start()
        return True, {"ok": True, "trace_name": trace_name, "status": "running"}

    def stop_run(self) -> dict[str, Any]:
        with self._lock:
            if self.status != "running":
                return {"ok": True, "status": self.status}
            self._stop_event.set()
            self.status = "stopping"
        self._broadcast("run_stopping", {"status": "stopping"})
        return {"ok": True, "status": "stopping"}

    def _run_worker(
        self, params: dict[str, Any], trace_dir: Path, stop_event: threading.Event
    ) -> None:
        trace_name = trace_dir.name
        mode = str(params.get("mode") or "audit").strip().lower()
        if mode not in {"audit", "goal"}:
            mode = "audit"
        try:
            apply_runtime_config()
            args = _build_args_namespace(params)
            driver, _dev_label = build_driver(args)
            jev = build_jev(args, args.brain)
            _cap, jev_imgs, llm_vis = resolve_vision_flags(args, brain=args.brain, is_mock=args.mock)
            llm = build_llm(args, args.brain, llm_vis)
            agent = HarmonyMobileJevAgent(
                driver=driver,
                jev_client=jev,
                llm_client=llm,
                brain=args.brain,
                hybrid_conf_threshold=round(min(max(float(args.hybrid_conf), 0.05), 0.95), 2),
                max_steps=args.max_steps,
                step_delay_sec=0.0 if args.mock else args.delay,
                capture_screenshots=True,
                jev_images=jev_imgs,
                allow_ondemand_screenshots=True,
                trace_dir=trace_dir,
                on_event=lambda ev: self._handle_agent_event(trace_dir, trace_name, ev),
                auto_launch_app=not args.mock,
                context_window=resolve_context_window(args),
                danger_policy="record_only" if mode == "audit" else None,
                capture_inspector=True,
                stop_event=stop_event,
            )
            if mode == "audit":
                bundle = str(params.get("bundle") or "com.gaosheng.mall").strip()
                ability = str(params.get("ability") or "EntryAbility").strip()
                focus = (str(params.get("focus") or "").strip() or None)
                budget_raw = params.get("budget")
                budget = float(budget_raw) if budget_raw not in (None, "", 0, "0") else None
                scenario = str(params.get("scenario") or "enforce-grant").strip()
                scenario_prompt = (str(params.get("scenario_prompt") or "").strip() or None)
                res = agent.run_security_audit(
                    bundle_name=bundle,
                    ability_name=ability,
                    focus=focus,
                    time_budget_sec=budget,
                    scenario=scenario,
                    scenario_prompt=scenario_prompt,
                )
            else:
                goal = str(params.get("goal") or "").strip() or "打开设置"
                start_bundle = str(params.get("bundle") or "").strip() or None
                res = agent.run_goal(goal, start_bundle=start_bundle)
            summary = {k: v for k, v in res.to_dict().items() if k != "steps"}
            with self._lock:
                self.active_run["summary"] = summary
                self.active_run["metrics"] = summary.get("metrics") or {}
                self.status = "idle"
            self._broadcast("run_finished", {"status": "idle", "trace_name": trace_name, "summary": summary})
        except Exception as exc:
            err_msg = str(exc)
            with self._lock:
                self.active_run["error"] = err_msg
                self.status = "idle"
            self._broadcast("run_error", {"status": "idle", "trace_name": trace_name, "error": err_msg})

    def _handle_agent_event(self, trace_dir: Path, trace_name: str, event: dict[str, Any]) -> None:
        etype = str(event.get("type") or "")
        if etype == "step_start":
            screen = event.get("screen")
            from .som_data import build_step_inspector_base

            base = build_step_inspector_base(screen) if screen is not None else {"screen_size": [1260, 2720], "som_boxes": []}
            step_n = int(event.get("step") or 0)
            shot_cand = trace_dir / "screenshots" / f"step_{step_n:02d}.png"
            shot_url = to_trace_file_url(trace_dir, trace_name, str(shot_cand)) if shot_cand.is_file() else None
            with self._lock:
                self.active_run["latest_screen_size"] = base["screen_size"]
                self.active_run["latest_som_boxes"] = base["som_boxes"]
                if shot_url:
                    self._latest_shot_path = shot_cand
                    self.active_run["latest_screenshot_url"] = shot_url
            self._broadcast(
                "step_start",
                {
                    "step": step_n,
                    "max_steps": int(event.get("max_steps") or 0),
                    "foreground_bundle": getattr(screen, "foreground_bundle", ""),
                    "element_count": len(getattr(screen, "elements", [])),
                    "screenshot_url": shot_url,
                    **base,
                },
            )
            return
        if etype in {"jev_prompt_debug", "llm_prompt_debug"}:
            payload = dict(event)
            payload.pop("type", None)
            if etype == "llm_prompt_debug" and payload.get("som_screenshot_path"):
                payload["som_screenshot_url"] = to_trace_file_url(
                    trace_dir, trace_name, str(payload["som_screenshot_path"])
                )
            self._broadcast(etype, payload)
            return
        if etype == "escalating":
            self._broadcast(
                "escalating",
                {
                    "step": event.get("step"),
                    "reasons": list(event.get("reasons") or []),
                    "jev_action": event.get("jev_action"),
                    "jev_conf": event.get("jev_conf"),
                },
            )
            return
        if etype == "finding":
            finding = event.get("finding")
            if finding is not None:
                fd = finding.to_dict() if hasattr(finding, "to_dict") else dict(finding)
                fd["screenshot_url"] = to_trace_file_url(trace_dir, trace_name, fd.get("screenshot_path"))
                with self._lock:
                    self.active_run["findings"].append(fd)
                self._broadcast("finding", {"step": event.get("step"), "finding": fd})
            return
        if etype == "tool_result":
            trace = event.get("step_trace")
            if trace is not None and hasattr(trace, "to_dict"):
                step_dict = rewrite_step_media_urls(trace_dir, trace_name, trace.to_dict())
                raw_shot = step_dict.get("screenshot_path")
                with self._lock:
                    self.active_run["steps"].append(step_dict)
                    if raw_shot and Path(raw_shot).is_file():
                        self._latest_shot_path = Path(raw_shot)
                    if step_dict.get("screenshot_url"):
                        self.active_run["latest_screenshot_url"] = step_dict["screenshot_url"]
                self._broadcast("step_complete", {"step_trace": step_dict})
            return
        if etype == "decision" and event.get("action") is not None:
            act = event["action"]
            if getattr(act, "source", "") == "playbook":
                self._broadcast("playbook_step", {"step": event.get("step"), "note": getattr(act, "note", "")})


__all__ = ["WorkbenchSessionManager"]
