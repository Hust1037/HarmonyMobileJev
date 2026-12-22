"""TypeSafe AI Jev (System One) persistent Keep-Alive REST client."""

from __future__ import annotations

import http.client
import ipaddress
import json
import os
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from ..core.models import JevChoiceResult, JevNoulResult, JevResponse
from .jev_mock import (
    JevClient,
    JevClientError,
    MockJevClient,
    make_choice,
    make_noul,
    parse_jev_response,
)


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
        return "." not in host


def _env_truthy(name: str) -> bool:
    return (os.getenv(name) or "").strip().lower() in {"1", "true", "yes", "on"}


def resolve_jev_api_key(api_key: str | None = None, base_url: str | None = None) -> str:
    """Resolve Jev API key for the target endpoint (Bocha or TypeSafe)."""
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


__all__ = [
    "JevChoiceResult",
    "JevClient",
    "JevClientError",
    "JevNoulResult",
    "JevResponse",
    "MockJevClient",
    "TypeSafeJevClient",
    "_is_bocha_endpoint",
    "_is_private_or_local_host",
    "make_choice",
    "make_noul",
    "parse_jev_response",
    "resolve_jev_api_key",
]
