"""Jev System One protocol types, response parser, and offline MockJevClient."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Protocol

from ..core.models import (
    JevChoiceResult,
    JevNoulResult,
    JevResponse,
    JevScoreResult,
)


class JevClientError(RuntimeError):
    """Raised when TypeSafe Jev API call fails."""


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
                probs = {str(k): float(v) for k, v in (ans.get("probabilities") or {}).items()}
                choices[q_name] = JevChoiceResult(
                    choice=str(ans.get("choice", "")),
                    probabilities=probs,
                    confidence=float(ans.get("confidence", max(probs.values(), default=0.0))),
                )
            elif q_type == "noul" or "noul" in ans:
                nouls[q_name] = JevNoulResult(noul=float(ans.get("noul", 0.0)))
            elif q_type == "score" or "score" in ans:
                probs = {str(k): float(v) for k, v in (ans.get("probabilities") or {}).items()}
                scores[q_name] = JevScoreResult(
                    score=float(ans.get("score", 0.0)),
                    probabilities=probs,
                    confidence=float(ans.get("confidence", 0.0)),
                )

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
        del images, enable_images, enable_long_context
        t0 = time.perf_counter()
        self.call_count += 1
        state_str = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        low_state = state_str.lower()

        choices: dict[str, JevChoiceResult] = {}
        nouls: dict[str, JevNoulResult] = {}
        scores: dict[str, JevScoreResult] = {}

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
                nouls[q_name] = JevNoulResult(noul=self._eval_mock_noul(q_name, screen_str, low_screen))
            elif q_type == "choice":
                criteria: dict[str, str] = q_spec.get("criteria") or {}
                picked, conf = self._eval_mock_choice(
                    q_name, criteria, goal_text, screen_str, low_screen, visited_targets
                )
                probs = {
                    k: (conf if k == picked else round((1.0 - conf) / max(1, len(criteria) - 1), 4))
                    for k in criteria
                }
                choices[q_name] = JevChoiceResult(choice=picked, probabilities=probs, confidence=conf)
            elif q_type == "score":
                levels = q_spec.get("levels") or ["low", "medium", "high"]
                scores[q_name] = JevScoreResult(
                    score=float(len(levels)) / 2.0,
                    probabilities={"1": 0.2, "2": 0.6, "3": 0.2},
                    confidence=0.82,
                )

        return JevResponse(
            model="jev-1.14.0-mock",
            choices=choices,
            nouls=nouls,
            scores=scores,
            input_tokens=max(60, len(state_str) // 3),
            output_tokens=0,
            latency_ms=max(12.0, (time.perf_counter() - t0) * 1000.0 + 18.0),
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
            if "wlan" in goal_text and "wlan 设置" in low_state and "DONE" in criteria:
                return "DONE", 0.96
            if "隐私" in goal_text and "权限管理" in state_str and "DONE" in criteria:
                return "DONE", 0.95
            if "visualfallbackhint" in low_state and "BACK" in criteria:
                return "BACK", 0.88
            if "TAP" in criteria:
                return "TAP", 0.91
            if "OPEN_APP" in criteria:
                return "OPEN_APP", 0.88
            return keys[0], 0.70

        if q_name == "target":
            if goal_text and "探索" not in goal_text and "审计" not in goal_text:
                keywords = [
                    kw for kw in ("wlan", "settings", "隐私", "设置", "优选", "我的", "优惠券", "同意")
                    if kw in goal_text
                ]
                for kw in keywords:
                    for k, desc in criteria.items():
                        if kw in desc.lower():
                            return k, 0.93
            for k, desc in criteria.items():
                if "返回" in desc or "[visited]" in desc:
                    continue
                if desc not in visited_targets:
                    return k, 0.89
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
