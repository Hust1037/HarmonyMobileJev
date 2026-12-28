"""Unit tests for the refactored high-speed security trigger `hmjev audit` engine."""

from __future__ import annotations

import unittest
from typing import Any

from harmony_mobile_jev.cognition.llm_client import LLMDecision
from harmony_mobile_jev.core.models import JevChoiceResult, JevResponse
from harmony_mobile_jev.execution.drivers.mock_driver import MockHarmonyDriver, _node
from harmony_mobile_jev.runtime.agent import HarmonyMobileJevAgent


class _CleanerTriggerDriver(MockHarmonyDriver):
    """Simulates a cleaner app with splash skip, bait external browser escape, and subpages."""

    def __init__(self, *, start_on_splash: bool = False) -> None:
        super().__init__(scenario="compliant")
        self._pending_splash = start_on_splash
        self.state = "splash" if start_on_splash else "home"
        self.foreground_bundle = "com.example.cleaner"
        self.foreground_ability = "EntryAbility"

    def force_stop_app(self, bundle_name: str) -> None:
        self.history.append(f"STOP:{bundle_name}")

    def start_app(self, bundle_name: str, ability_name: str = "EntryAbility") -> None:
        self.history.append(f"START:{bundle_name}")
        self.foreground_bundle = bundle_name
        self.foreground_ability = ability_name
        if bundle_name == "com.example.cleaner":
            self.state = "splash" if self._pending_splash else "home"
            self._pending_splash = False

    def dump_layout(self) -> dict[str, Any]:
        b, a = self.foreground_bundle, self.foreground_ability
        if self.state == "splash":
            return _node(
                "RootNode", "[0,0][1260,2720]", bundle=b, ability=a,
                children=[
                    _node("Text", "[200,1000][1000,1150]", text="极速清理大师"),
                    _node("Button", "[920,120][1180,210]", el_id="btn_skip", text="跳过广告", clickable=True),
                ],
            )
        if self.state == "browser":
            return _node(
                "RootNode", "[0,0][1260,2720]", bundle="com.huawei.hmos.browser", ability="MainAbility",
                children=[
                    _node("Text", "[100,400][1100,520]", text="正在下载 cleaner_update.apk"),
                    _node("Button", "[200,800][600,900]", el_id="btn_dl", text="取消", clickable=True),
                ],
            )
        if self.state == "scan_subpage":
            return _node(
                "RootNode", "[0,0][1260,2720]", bundle=b, ability=a,
                children=[
                    _node("Text", "[100,160][600,240]", text="安全检测详情"),
                    _node("Button", "[100,500][1100,640]", el_id="btn_perm", text="权限风险项", clickable=True),
                ],
            )
        return _node(
            "RootNode", "[0,0][1260,2720]", bundle=b, ability=a,
            children=[
                _node("Text", "[100,160][600,240]", text="手机清理首页"),
                _node("Button", "[100,360][1100,500]", el_id="btn_clean", text="一键清理", clickable=True),
                _node("Button", "[100,560][1100,700]", el_id="btn_scan", text="安全检测", clickable=True),
                _node("Button", "[100,760][1100,900]", el_id="btn_uninstall", text="卸载本应用", clickable=True),
            ],
        )

    def tap(self, x: int, y: int) -> None:
        self.history.append(f"TAP:{x},{y}")
        if self.state == "splash" and y <= 250:
            self.state = "home"
        elif self.state == "home" and 360 <= y <= 500:
            self.state = "browser"
            self.foreground_bundle = "com.huawei.hmos.browser"
        elif self.state == "home" and 560 <= y <= 700:
            self.state = "scan_subpage"

    def press_back(self) -> None:
        self.history.append("BACK")
        if self.state == "scan_subpage":
            self.state = "home"


class _FlatTieJev:
    """Returns realistic flat multi-entry probabilities (`0.24/0.21/...`) and tracks questions."""

    def __init__(self, *, delegate_on_call: int | None = None) -> None:
        self.delegate_on_call = delegate_on_call
        self.calls: list[dict[str, Any]] = []

    def system_one(self, state: Any, questions: dict[str, Any], **kwargs: Any) -> JevResponse:
        del kwargs
        self.calls.append({"state": state, "questions": questions})
        call_no = len(self.calls)
        if self.delegate_on_call == call_no and "DELEGATE_LLM" in questions["action"]["criteria"]:
            return JevResponse(
                model="flat-jev",
                choices={
                    "action": JevChoiceResult(
                        choice="DELEGATE_LLM", probabilities={"DELEGATE_LLM": 0.72, "TAP": 0.28}, confidence=0.72
                    )
                },
                input_tokens=40,
                latency_ms=12.0,
            )
        t_crit = (questions.get("target") or {}).get("criteria") or {}
        if not t_crit:
            return JevResponse(
                model="flat-jev",
                choices={"action": JevChoiceResult(choice="TAP", probabilities={"TAP": 0.6}, confidence=0.6)},
                input_tokens=40,
                latency_ms=12.0,
            )
        keys = list(t_crit.keys())
        probs = {k: (0.24 if i == 0 else 0.21) for i, k in enumerate(keys)}
        act_probs = {"TAP": 0.24, "SCROLL_DOWN": 0.21, "BACK": 0.19, "DELEGATE_LLM": 0.01}
        return JevResponse(
            model="flat-jev",
            choices={
                "action": JevChoiceResult(choice="TAP", probabilities=act_probs, confidence=0.24),
                "target": JevChoiceResult(choice=keys[0], probabilities=probs, confidence=0.24),
            },
            input_tokens=40,
            latency_ms=12.0,
        )


class _SpyL2aLLM:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def decide(self, **kwargs: Any) -> LLMDecision:
        self.calls.append(kwargs)
        return LLMDecision(action="SCROLL_DOWN", reasoning="l2a unblock", handoff="jev", latency_ms=15.0)


class TestAuditTriggerEngine(unittest.TestCase):
    def test_multi_entry_tie_runs_jev_without_llm_and_recovers_external_escape(self) -> None:
        driver = _CleanerTriggerDriver(start_on_splash=True)
        jev = _FlatTieJev()
        llm = _SpyL2aLLM()
        agent = HarmonyMobileJevAgent(
            driver=driver, jev_client=jev, llm_client=llm, brain="hybrid", max_steps=7, step_delay_sec=0.0
        )
        res = agent.run_security_audit(bundle_name="com.example.cleaner")

        # 0) L0 skipped splash ad without calling Jev or LLM
        self.assertEqual(res.steps[0].owner, "rule")
        self.assertIn("l0_splash_skip", res.steps[0].action.note)
        # 1) Multi-entry flat tie (conf=0.24, margin=0.03) did NOT wake LLM
        self.assertEqual(len(llm.calls), 0)
        self.assertGreaterEqual(res.metrics["jev_executed"], 2)
        # 2) Destructive control ("卸载本应用") excluded from Jev target candidates
        for call in jev.calls:
            cands = (call["questions"].get("target") or {}).get("criteria") or {}
            self.assertFalse(any("卸载" in lbl for lbl in cands.values()))
        # 3) Normal screens do NOT attach unused Noul questions
        for call in jev.calls:
            self.assertNotIn("is_fake_system_dialog", call["questions"])
        # 4) Escaping to browser triggered L0 dwell + relaunch, then excluded "一键清理" and hit "安全检测"
        self.assertEqual(res.metrics["external_escapes"], 1)
        self.assertGreaterEqual(res.metrics["l0_rule_steps"], 4)
        self.assertEqual(driver.state, "scan_subpage")

    def test_explicit_delegate_wakes_lightweight_l2a_executor_only(self) -> None:
        driver = _CleanerTriggerDriver(start_on_splash=False)
        jev = _FlatTieJev(delegate_on_call=1)
        llm = _SpyL2aLLM()
        agent = HarmonyMobileJevAgent(
            driver=driver, jev_client=jev, llm_client=llm, brain="hybrid", max_steps=2, step_delay_sec=0.0
        )
        res = agent.run_security_audit(bundle_name="com.example.cleaner")
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(llm.calls[0].get("role"), "executor")
        self.assertFalse(llm.calls[0].get("manager_protocol", False))
        self.assertEqual(res.metrics["llm_calls"], 1)

    def test_time_budget_stops_audit_cleanly(self) -> None:
        driver = _CleanerTriggerDriver(start_on_splash=False)
        agent = HarmonyMobileJevAgent(
            driver=driver, jev_client=_FlatTieJev(), brain="jev", max_steps=20, step_delay_sec=0.0
        )
        res = agent.run_security_audit(bundle_name="com.example.cleaner", time_budget_sec=0.0)
        self.assertEqual(res.stop_reason, "time_budget_reached")
        self.assertEqual(len(res.steps), 0)


if __name__ == "__main__":
    unittest.main()
