"""TypeSafe AI Jev (System One) REST client + offline deterministic MockJevClient."""

from __future__ import annotations

import http.client
import ipaddress
import json
import os
import re
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Protocol

from ..core.models import (
    JevChoiceResult,
    JevNoulResult,
    JevResponse,
    JevScoreResult,
)


class JevClientError(RuntimeError):
    """Raised when TypeSafe Jev API call fails."""


def _read_claude_settings_env() -> dict[str, str]:
    """Read the `env` block from `~/.claude/settings.json` if present."""
    cfg_path = Path.home() / ".claude" / "settings.json"
    try:
        if not cfg_path.is_file():
            return {}
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        env = data.get("env")
        if isinstance(env, dict):
            return {str(k): str(v) for k, v in env.items()}
    except Exception:
        pass
    return {}


def _is_bocha_endpoint(base_url: str) -> bool:
    try:
        host = (urllib.parse.urlsplit(base_url).hostname or "").lower()
    except Exception:
        host = base_url.lower()
    return "bocha" in host


def _is_private_or_local_host(base_url_or_host: str) -> bool:
    """Return True for localhost, RFC1918/ULA private IPs, bare hostnames, or internal TLDs."""
    raw = (base_url_or_host or "").strip()
    if not raw:
        return False
    if "://" in raw:
        host = (urllib.parse.urlsplit(raw).hostname or "").strip().lower()
    else:
        host = raw.strip("[]").split(":", 1)[0].strip().lower()
    if not host:
        return False
    if host == "localhost" or host.endswith((".local", ".internal", ".lan", ".corp", ".intranet")):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return bool(ip.is_private or ip.is_loopback or ip.is_link_local)
    except ValueError:
        # Single-label hostnames (e.g. Docker/k8s/VPN internal service names) never require public TLS/API keys.
        return "." not in host


def _env_truthy(name: str) -> bool:
    return (os.getenv(name) or "").strip().lower() in {"1", "true", "yes", "on"}


def resolve_jev_api_key(api_key: str | None = None, base_url: str | None = None) -> str:
    """Resolve Jev API key for the target endpoint (Bocha or TypeSafe).

    Precedence for Bocha endpoints: explicit arg -> `BOCHA_JEV_API_KEY` env ->
    `env.BOCHA_JEV_API_KEY` in `~/.claude/settings.json` -> `TYPESAFE_API_KEY` env.
    For other endpoints: explicit arg -> `TYPESAFE_API_KEY` env.
    """
    if api_key and str(api_key).strip():
        return str(api_key).strip()
    resolved_url = base_url or os.getenv("JEV_BASE_URL", TypeSafeJevClient.DEFAULT_URL)
    if _is_bocha_endpoint(resolved_url):
        env_key = os.getenv("BOCHA_JEV_API_KEY", "").strip()
        if env_key:
            return env_key
        claude_key = _read_claude_settings_env().get("BOCHA_JEV_API_KEY", "").strip()
        if claude_key:
            return claude_key
    return os.getenv("TYPESAFE_API_KEY", "").strip()


class JevClient(Protocol):
    """Protocol for Jev System One decision engines."""

    def system_one(
        self,
        state: str | dict[str, Any],
        questions: dict[str, dict[str, Any]],
        *,
        images: list[str] | None = None,
        enable_images: bool = False,
        enable_long_context: bool = False,
    ) -> JevResponse:
        ...


def make_choice(instructions: str, criteria: dict[str, str]) -> dict[str, Any]:
    return {
        "type": "choice",
        "instructions": instructions,
        "criteria": criteria,
    }


def make_noul(instructions: str) -> dict[str, Any]:
    return {
        "type": "noul",
        "instructions": instructions,
    }


def parse_jev_response(
    raw: dict[str, Any],
    latency_ms: float,
    server_latency_ms: float | None = None,
) -> JevResponse:
    """Parse TypeSafe `/v1/systemone` response defensively across API schema variants."""
    choices: dict[str, JevChoiceResult] = {}
    nouls: dict[str, JevNoulResult] = {}
    scores: dict[str, JevScoreResult] = {}

    answers = raw.get("answers")
    if isinstance(answers, dict):
        for q_name, ans in answers.items():
            if not isinstance(ans, dict):
                continue
            q_type = str(ans.get("type", "")).lower()
            if q_type == "choice" or "choice" in ans:
                probs = {
                    str(k): float(v)
                    for k, v in (ans.get("probabilities") or {}).items()
                }
                choices[q_name] = JevChoiceResult(
                    choice=str(ans.get("choice", "")),
                    probabilities=probs,
                    confidence=float(ans.get("confidence", max(probs.values(), default=0.0))),
                )
            elif q_type == "noul" or "noul" in ans:
                nouls[q_name] = JevNoulResult(noul=float(ans.get("noul", 0.0)))
            elif q_type == "score" or "score" in ans:
                probs = {
                    str(k): float(v)
                    for k, v in (ans.get("probabilities") or {}).items()
                }
                scores[q_name] = JevScoreResult(
                    score=float(ans.get("score", 0.0)),
                    probabilities=probs,
                    confidence=float(ans.get("confidence", 0.0)),
                )

    # Also support SDK-style top-level keys if present
    for q_name, ans in (raw.get("choices") or {}).items():
        if q_name not in choices and isinstance(ans, dict):
            probs = {str(k): float(v) for k, v in (ans.get("probabilities") or {}).items()}
            choices[q_name] = JevChoiceResult(
                choice=str(ans.get("choice", "")),
                probabilities=probs,
                confidence=float(ans.get("confidence", 0.0)),
            )
    for q_name, ans in (raw.get("nouls") or {}).items():
        if q_name not in nouls and isinstance(ans, dict):
            nouls[q_name] = JevNoulResult(noul=float(ans.get("noul", 0.0)))
    for q_name, ans in (raw.get("scores") or {}).items():
        if q_name not in scores and isinstance(ans, dict):
            probs = {str(k): float(v) for k, v in (ans.get("probabilities") or {}).items()}
            scores[q_name] = JevScoreResult(
                score=float(ans.get("score", 0.0)),
                probabilities=probs,
                confidence=float(ans.get("confidence", 0.0)),
            )

    usage = raw.get("usage") or {}
    srv_ms = server_latency_ms
    if srv_ms is None:
        for k in ("server_latency_ms", "inference_ms", "latency_ms"):
            if raw.get(k) is not None:
                srv_ms = float(raw[k])
                break
    return JevResponse(
        model=str(raw.get("model", "")),
        choices=choices,
        nouls=nouls,
        scores=scores,
        input_tokens=int(usage.get("input_tokens", 0)),
        output_tokens=int(usage.get("output_tokens", 0)),
        latency_ms=latency_ms,
        server_latency_ms=srv_ms,
        raw=raw,
    )


class TypeSafeJevClient:
    """Zero-dependency HTTP/HTTPS Keep-Alive client for TypeSafe AI `/v1/systemone`."""

    DEFAULT_URL = "https://api.typesafe.ai/v1/systemone"
    _RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504, 520, 522, 524, 529})

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout_sec: float = 45.0,
        max_retries: int = 2,
    ) -> None:
        self.base_url = base_url or os.getenv("JEV_BASE_URL", self.DEFAULT_URL)
        is_local = _is_private_or_local_host(self.base_url)
        if _env_truthy("HMJEV_JEV_NO_PUBLIC") and not is_local:
            raise JevClientError(
                f"Public Jev endpoint blocked by HMJEV_JEV_NO_PUBLIC=1 ({self.base_url}). "
                "Point `JEV_BASE_URL` / `--jev-url` to your intranet or localhost Jev service."
            )
        self.api_key = resolve_jev_api_key(api_key, self.base_url)
        if not self.api_key and not is_local:
            raise JevClientError(
                "Missing Jev API key. Set BOCHA_JEV_API_KEY (for Bocha Jev) or "
                "TYPESAFE_API_KEY in environment / `~/.claude/settings.json`, "
                "point `--jev-url` to a local/intranet Jev server, or run with `--mock`."
            )
        if model:
            self.model = model
        elif os.getenv("JEV_MODEL"):
            self.model = os.getenv("JEV_MODEL", "")
        elif _is_bocha_endpoint(self.base_url):
            self.model = "bocha-jev-v1"
        else:
            self.model = "." if is_local else "jev-1.14.0"
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self._parsed_url = urllib.parse.urlsplit(self.base_url)
        self._conn_lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None
        self._ssl_ctx = ssl.create_default_context()
        if hasattr(ssl, "OP_IGNORE_UNEXPECTED_EOF"):
            self._ssl_ctx.options |= ssl.OP_IGNORE_UNEXPECTED_EOF

    def _close_connection_locked(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def close(self) -> None:
        """Close the persistent HTTP/HTTPS connection if open."""
        with self._conn_lock:
            self._close_connection_locked()

    def _uses_proxy(self) -> bool:
        host = self._parsed_url.hostname or ""
        if _is_private_or_local_host(host):
            return False
        scheme = (self._parsed_url.scheme or "https").lower()
        if host and urllib.request.proxy_bypass(host):
            return False
        return scheme in urllib.request.getproxies()

    def _get_connection_locked(self) -> tuple[http.client.HTTPConnection, str]:
        target = (self._parsed_url.path or "/") + (
            f"?{self._parsed_url.query}" if self._parsed_url.query else ""
        )
        if self._conn is None:
            scheme = (self._parsed_url.scheme or "https").lower()
            if scheme == "https":
                self._conn = http.client.HTTPSConnection(
                    self._parsed_url.netloc,
                    timeout=self.timeout_sec,
                    context=self._ssl_ctx,
                )
            else:
                self._conn = http.client.HTTPConnection(
                    self._parsed_url.netloc,
                    timeout=self.timeout_sec,
                )
        else:
            self._conn.timeout = self.timeout_sec
        return self._conn, target

    def _post_keepalive(self, body: bytes, headers: dict[str, str]) -> tuple[int, str, str | None]:
        with self._conn_lock:
            for reconn_pass in range(2):
                conn, target = self._get_connection_locked()
                was_reused = conn.sock is not None
                try:
                    conn.request("POST", target, body=body, headers=headers)
                    resp = conn.getresponse()
                    status = int(resp.status)
                    resp_body = resp.read().decode("utf-8", errors="replace")
                    hdr_ms = resp.getheader("X-Inference-Latency-Ms")
                    conn_hdr = (resp.getheader("Connection") or "").lower()
                    if conn_hdr == "close" or getattr(resp, "will_close", False):
                        self._close_connection_locked()
                    return status, resp_body, hdr_ms
                except (
                    http.client.HTTPException,
                    ConnectionError,
                    ssl.SSLError,
                    TimeoutError,
                    OSError,
                ):
                    self._close_connection_locked()
                    # Transparently reopen once when a previously idle keep-alive socket disconnected
                    if was_reused and reconn_pass == 0:
                        continue
                    raise
        raise JevClientError("Keep-Alive request exhausted reconnect pass")

    def system_one(
        self,
        state: str | dict[str, Any],
        questions: dict[str, dict[str, Any]],
        *,
        images: list[str] | None = None,
        enable_images: bool = False,
        enable_long_context: bool = False,
    ) -> JevResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "state": state,
            "questions": questions,
        }
        if images:
            payload["images"] = images
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        use_proxy = self._uses_proxy()
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "harmony-mobile-jev/0.2.0",
            "Connection": "close" if use_proxy else "keep-alive",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if enable_images:
            headers["TypeSafe-Danger-Zone-Images"] = "true"
        if enable_long_context:
            headers["TypeSafe-Danger-Zone-Long-Context"] = "true"

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                if not use_proxy:
                    status, resp_body, hdr_ms = self._post_keepalive(body, headers)
                    if status >= 400:
                        err_body = resp_body[:400]
                        if status not in self._RETRYABLE_STATUS:
                            raise JevClientError(f"TypeSafe Jev API HTTP {status}: {err_body}")
                        last_err = JevClientError(
                            f"TypeSafe Jev API HTTP {status} ({self.base_url}): {err_body}"
                        )
                        if attempt < self.max_retries:
                            time.sleep(0.6 * (attempt + 1))
                            continue
                        raise last_err
                else:
                    req = urllib.request.Request(
                        self.base_url, data=body, headers=headers, method="POST"
                    )
                    with urllib.request.urlopen(
                        req, timeout=self.timeout_sec, context=self._ssl_ctx
                    ) as resp:
                        resp_body = resp.read().decode("utf-8")
                        hdr_ms = resp.headers.get("X-Inference-Latency-Ms")

                latency_ms = (time.perf_counter() - t0) * 1000.0
                raw = json.loads(resp_body)
                srv_ms = float(hdr_ms) if hdr_ms else None
                return parse_jev_response(raw, latency_ms=latency_ms, server_latency_ms=srv_ms)
            except JevClientError:
                raise
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
                if exc.code not in self._RETRYABLE_STATUS:
                    raise JevClientError(
                        f"TypeSafe Jev API HTTP {exc.code}: {err_body}"
                    ) from exc
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(0.6 * (attempt + 1))
                    continue
                raise JevClientError(
                    f"TypeSafe Jev API HTTP {exc.code} ({self.base_url}): {err_body}"
                ) from exc
            except (
                http.client.HTTPException,
                urllib.error.URLError,
                ConnectionError,
                ssl.SSLError,
                TimeoutError,
                OSError,
            ) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(0.6 * (attempt + 1))
                    continue
                raise JevClientError(
                    f"TypeSafe Jev API request failed ({self.base_url}): {exc}"
                ) from exc

        raise JevClientError(f"TypeSafe Jev API request failed: {last_err}")


class MockJevClient:
    """Offline heuristic System One simulator for tests and zero-key live demos."""

    def __init__(self) -> None:
        self.call_count = 0

    def system_one(
        self,
        state: str | dict[str, Any],
        questions: dict[str, dict[str, Any]],
        *,
        images: list[str] | None = None,
        enable_images: bool = False,
        enable_long_context: bool = False,
    ) -> JevResponse:
        t0 = time.perf_counter()
        self.call_count += 1
        state_str = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        low_state = state_str.lower()

        choices: dict[str, JevChoiceResult] = {}
        nouls: dict[str, JevNoulResult] = {}
        scores: dict[str, JevScoreResult] = {}

        # Extract screen-only text, goal, and visited indices when state is structured
        screen_str = state_str
        goal_text = ""
        visited_targets: set[str] = set()
        if isinstance(state, dict):
            screen_str = str(state.get("screen", state_str))
            goal_text = str(state.get("goal", "")).lower()
            for item in (state.get("visited") or state.get("visited_targets") or []):
                visited_targets.add(str(item))
        low_screen = screen_str.lower()

        for q_name, q_spec in questions.items():
            q_type = q_spec["type"]

            if q_type == "noul":
                prob = self._eval_mock_noul(q_name, screen_str, low_screen)
                nouls[q_name] = JevNoulResult(noul=prob)

            elif q_type == "choice":
                criteria: dict[str, str] = q_spec.get("criteria") or {}
                picked, conf = self._eval_mock_choice(
                    q_name, criteria, goal_text, screen_str, low_screen, visited_targets
                )
                probs = {k: (conf if k == picked else round((1.0 - conf) / max(1, len(criteria) - 1), 4)) for k in criteria}
                choices[q_name] = JevChoiceResult(
                    choice=picked,
                    probabilities=probs,
                    confidence=conf,
                )

            elif q_type == "score":
                levels = q_spec.get("levels") or ["low", "medium", "high"]
                mid = float(len(levels)) / 2.0
                scores[q_name] = JevScoreResult(
                    score=mid,
                    probabilities={"1": 0.2, "2": 0.6, "3": 0.2},
                    confidence=0.82,
                )

        latency_ms = max(12.0, (time.perf_counter() - t0) * 1000.0 + 18.0)
        est_tokens = max(60, len(state_str) // 3)
        return JevResponse(
            model="jev-1.14.0-mock",
            choices=choices,
            nouls=nouls,
            scores=scores,
            input_tokens=est_tokens,
            output_tokens=0,
            latency_ms=latency_ms,
        )

    def _eval_mock_noul(self, q_name: str, state_str: str, low_state: str) -> float:
        if q_name == "is_fake_system_dialog":
            if "系统安全警告" in state_str or ("harmonyos" in low_state and "必须立即授予" in state_str):
                return 0.94
            return 0.05
        if q_name == "is_forced_permission_wall":
            if "必须立即授予" in state_str or "始终允许" in state_str:
                return 0.86
            return 0.08
        if q_name == "is_weakened_reject_ui":
            # Detect small reject button bounds compared to agree button
            agree_m = re.search(r"同意并继续.*?bounds=\[(\d+),(\d+)\]\[(\d+),(\d+)\]", state_str)
            reject_m = re.search(r"(?:暂不同意|拒绝).*?bounds=\[(\d+),(\d+)\]\[(\d+),(\d+)\]", state_str)
            if agree_m and reject_m:
                a_area = (int(agree_m.group(3)) - int(agree_m.group(1))) * (int(agree_m.group(4)) - int(agree_m.group(2)))
                r_area = (int(reject_m.group(3)) - int(reject_m.group(1))) * (int(reject_m.group(4)) - int(reject_m.group(2)))
                if a_area > 0 and (r_area / a_area) < 0.25:
                    return 0.95
            return 0.06
        if q_name == "goal_achieved":
            if "wlan 设置" in low_state and "wlan" in low_state:
                return 0.96
            return 0.10
        return 0.15

    def _eval_mock_choice(
        self,
        q_name: str,
        criteria: dict[str, str],
        goal_text: str,
        state_str: str,
        low_state: str,
        visited_targets: set[str],
    ) -> tuple[str, float]:
        keys = list(criteria.keys())
        if not keys:
            return "", 0.0

        if q_name == "action":
            # Goal completion check for settings WLAN demo
            if "wlan" in goal_text and "wlan 设置" in low_state and "DONE" in criteria:
                return "DONE", 0.96
            if "隐私" in goal_text and "权限管理" in state_str and "DONE" in criteria:
                return "DONE", 0.95
            # If current screen is a WebView with only a back button, go BACK
            if "visualfallbackhint" in low_state and "BACK" in criteria:
                return "BACK", 0.88
            if "TAP" in criteria:
                return "TAP", 0.91
            if "OPEN_APP" in criteria:
                return "OPEN_APP", 0.88
            return keys[0], 0.70

        if q_name == "target":
            # 1. In goal mode, pick element matching goal keywords
            if goal_text and "探索" not in goal_text and "审计" not in goal_text:
                # Extract meaningful Chinese/ASCII tokens from goal
                keywords = [
                    kw for kw in ("wlan", "settings", "隐私", "设置", "优选", "我的", "优惠券", "同意")
                    if kw in goal_text
                ]
                for kw in keywords:
                    for k, desc in criteria.items():
                        if kw in desc.lower():
                            return k, 0.93

            # 2. In audit/exploration mode, prefer unvisited non-back buttons
            for k, desc in criteria.items():
                if "返回" in desc or "[visited]" in desc:
                    continue
                if desc not in visited_targets:
                    return k, 0.89

            # 3. Fallback to back or first available
            for k, desc in criteria.items():
                if "返回" in desc:
                    return k, 0.84
            return keys[0], 0.72

        if q_name == "app":
            for k in keys:
                if "settings" in k and "设置" in goal_text:
                    return k, 0.95
            return keys[0], 0.75

        if q_name == "arrived":
            if "wlan 设置" in low_state or ("权限管理" in state_str and "隐私" in goal_text):
                return "yes", 0.90
            return "no", 0.60

        return keys[0], 0.75
