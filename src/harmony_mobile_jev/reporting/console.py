"""Mobilerun-style real-time streaming terminal output for `hmjev`."""

from __future__ import annotations

import os
import sys
from typing import Any, TextIO

from ..core.models import (
    ActionType,
    AgentAction,
    ComplianceFinding,
    NormalizedScreen,
    RunResult,
    UIElement,
    format_screen_dump_lines,
)
from .reporter import format_duration_ms


def _supports_color(stream: TextIO) -> bool:
    if os.getenv("NO_COLOR") is not None:
        return False
    return hasattr(stream, "isatty") and stream.isatty()


def describe_action(action: AgentAction, el: UIElement | None = None) -> str:
    """Render a concise action descriptor for streaming step output."""
    act = action.action
    if act in {ActionType.TAP, ActionType.LONG_PRESS}:
        verb = "LONG_PRESS" if act == ActionType.LONG_PRESS else "TAP"
        if el is not None:
            label = el.text or el.description or el.element_id or "(unnamed)"
            return f"{verb}(idx={action.target_index}, '{label}')"
        if action.tap_xy:
            return f"{verb}(xy={action.tap_xy})"
        return f"{verb}(idx={action.target_index})"
    if act == ActionType.TYPE_TEXT:
        sub = ", submit=True" if action.submit else ""
        return f"TYPE_TEXT(idx={action.target_index}, text={action.text!r}{sub})"
    if act == ActionType.OPEN_APP:
        return f"OPEN_APP(bundle={action.bundle_name})"
    if act == ActionType.WAIT:
        return f"WAIT({action.text or 'delay'})"
    return act.value


def format_tool_output(
    action: AgentAction,
    screen: NormalizedScreen,
    executed: bool,
    err: str | None,
) -> str:
    """Format execution outcome in Mobilerun's descriptive tool-result style."""
    if not executed:
        return f"Action failed: {err or 'unknown error'}"

    act = action.action
    if act in {ActionType.TAP, ActionType.LONG_PRESS}:
        verb = "Long-pressed" if act == ActionType.LONG_PRESS else "Clicked"
        el = screen.find_by_index(action.target_index) if action.target_index is not None else None
        if el is not None:
            label = el.text or el.description or el.element_id
            if not label:
                from ..core.screen_format import infer_borrowed_text_map

                borrowed = infer_borrowed_text_map(screen).get(el.index)
                label = f"icon({borrowed})" if borrowed else "(unnamed)"
            cx, cy = el.bounds.center
            return f"{verb} on Text: '{label}' | Type: {el.node_type} | Coordinates: ({cx}, {cy})"
        if action.tap_xy:
            return f"{verb} at Coordinates: {action.tap_xy}"
        return f"{verb} index {action.target_index}"
    if act == ActionType.TYPE_TEXT:
        el = screen.find_by_index(action.target_index) if action.target_index is not None else None
        coords = el.bounds.center if el is not None else action.tap_xy
        sub = " + Enter" if action.submit else ""
        return f"Typed text {action.text!r}{sub} at Coordinates: {coords}"
    if act == ActionType.PRESS_ENTER:
        return "Pressed Enter / Search key"
    if act == ActionType.OPEN_APP:
        return f"Launched bundle: {action.bundle_name}"
    if act == ActionType.SCROLL_DOWN:
        return f"Scrolled down on screen ({screen.screen_width}x{screen.screen_height})"
    if act == ActionType.SCROLL_UP:
        return f"Scrolled up on screen ({screen.screen_width}x{screen.screen_height})"
    if act == ActionType.SWIPE_LEFT:
        return f"Swiped left on screen ({screen.screen_width}x{screen.screen_height})"
    if act == ActionType.SWIPE_RIGHT:
        return f"Swiped right on screen ({screen.screen_width}x{screen.screen_height})"
    if act == ActionType.BACK:
        return "Pressed system Back"
    if act == ActionType.HOME:
        return "Pressed system Home"
    if act == ActionType.WAIT:
        return f"Waited ({action.text or 'step delay'})"
    if act == ActionType.DONE:
        return "Marked task as DONE"
    return f"Executed {act.value}"


class MobilerunConsole:
    """Streams Mobilerun-aligned step logs, tool results, and summaries."""

    _MODE_LABELS = {
        "jev": "direct execution (brain=jev · System One)",
        "llm": "generative planner (brain=llm · System Two)",
        "hybrid": "reasoning hybrid (brain=hybrid · Jev + LLM)",
    }

    def __init__(
        self,
        *,
        stream: TextIO | None = None,
        debug: bool = False,
        quiet: bool = False,
    ) -> None:
        self.stream = stream or sys.stdout
        self.debug = debug
        self.quiet = quiet
        self.color = _supports_color(self.stream)

    def _c(self, code: str, text: str) -> str:
        if not self.color:
            return text
        return f"\033[{code}m{text}\033[0m"

    def _write(self, line: str = "") -> None:
        self.stream.write(line + "\n")
        self.stream.flush()

    def print_banner(
        self,
        *,
        goal: str,
        brain: str,
        vision_screenshots: bool,
        jev_images: bool,
        llm_vision: bool,
        device_label: str,
        agent_label: str = "HarmonyMobileJevAgent",
        endpoints_label: str = "",
    ) -> None:
        if self.quiet:
            return
        mode_desc = self._MODE_LABELS.get(brain, brain)
        self._write("")
        self._write(f"🚀 {self._c('1', 'Starting:')} {goal}")
        self._write(f"🤖 {self._c('1', 'Agent mode:')} {mode_desc}")
        if endpoints_label:
            self._write(f"🌐 {self._c('1', 'Endpoints:')} {endpoints_label}")
        self._write(
            f"👁️  {self._c('1', 'Vision settings:')} "
            f"Screenshots={vision_screenshots}, JevImages={jev_images}, LLMVision={llm_vision}"
        )
        self._write(f"📱 {self._c('1', 'Device:')} {device_label}")
        self._write(self._c("2", f"Running {agent_label} to achieve goal: {goal}"))

    def handle_event(self, event: dict[str, Any]) -> None:
        if self.quiet:
            return
        etype = event.get("type")
        if etype == "step_start":
            step = event["step"]
            max_steps = event["max_steps"]
            screen: NormalizedScreen = event["screen"]
            fg = screen.foreground_bundle or "unknown"
            self._write("")
            self._write(
                f"🔄 {self._c('1;36', f'Step {step}/{max_steps}')} "
                f"{self._c('2', f'| {fg} ({len(screen.elements)} elements)')}"
            )
            if os.getenv("HMJEV_LOG_DUMP", "1").strip().lower() not in {"0", "false", "off", "no"}:
                max_dump = max(1, int(os.getenv("HMJEV_LOG_DUMP_MAX", "40") or "40"))
                dump_lines = format_screen_dump_lines(screen, max_elements=max_dump + 1)
                if dump_lines:
                    shown = dump_lines[:max_dump]
                    self._write(f"   📋 {self._c('2', f'Dump ({len(screen.elements)} elements):')}")
                    for ln in shown:
                        self._write(f"      {self._c('2', ln)}")
                    if len(screen.elements) > len(shown):
                        self._write(f"      {self._c('2', f'... (+{len(screen.elements) - len(shown)} more)')}")
            if screen.needs_visual_fallback:
                reasons = ", ".join(screen.visual_fallback_reasons)
                self._write(f"   👁️  {self._c('33', f'Visual blind spot detected: {reasons}')}")

        elif etype == "sanitizer_alert":
            alerts = event.get("alerts") or []
            for a in alerts:
                self._write(
                    f"   🛡️  {self._c('31', f'L1 Sanitizer [{a.severity}] {a.rule_id}:')} "
                    f"{a.reason} ({a.snippet})"
                )

        elif etype == "escalating":
            reasons = ", ".join(event.get("reasons") or [])
            self._write(
                f"   🧠 {self._c('33', f'Jev uncertain ({reasons}) -> calling LLM...')}"
            )

        elif etype == "llm_continue":
            reason = str(event.get("reason") or "multi-step subplan")
            consec = int(event.get("consecutive", 1))
            self._write(
                f"   🧠 {self._c('36', f'System Two continuing ({reason}, step #{consec}, skipped Jev)')}"
            )

        elif etype == "manager_plan":
            reason = str(event.get("reason") or "").strip()
            plan = str(event.get("plan") or "").strip()
            subgoal = str(event.get("current_subgoal") or event.get("subgoal") or "").strip()
            if subgoal or plan:
                self._write(
                    f"   🧭 {self._c('36', 'Manager plan:')} "
                    f"subgoal={subgoal[:80] or '-'}"
                )
                if plan:
                    first_lines = " | ".join(ln.strip() for ln in plan.splitlines()[:3] if ln.strip())
                    if first_lines:
                        self._write(f"      {self._c('2', first_lines[:160])}")
            else:
                label = reason or "planning subgoal"
                self._write(f"   🧭 {self._c('36', f'Manager (System Two): {label}')}")

        elif etype == "jev_response":
            abstain = bool(event.get("abstain"))
            conf = float(event.get("confidence", 0.0) or 0.0)
            lat = float(event.get("latency_ms", 0.0) or 0.0)
            if abstain:
                reason = str(event.get("abstain_reason") or "blocked")
                self._write(
                    f"   🚫 {self._c('33', f'Jev abstain ({reason})')} "
                    f"{self._c('2', f'(conf={conf:.2f}, {lat:.0f}ms)')}"
                )
            else:
                act = str(event.get("action") or "")
                tgt = str(event.get("selected_label") or event.get("target") or "")
                self._write(
                    f"   🎯 {self._c('32', f'Jev single-action:')} {act}"
                    + (f" -> {tgt}" if tgt else "")
                    + f" {self._c('2', f'(conf={conf:.2f}, {lat:.0f}ms)')}"
                )

        elif etype == "backend_fallback":
            self._write(
                f"   🔁 {self._c('33', 'Executor backend fallback:')} "
                f"{event.get('from_backend')} -> {event.get('to_backend')} "
                f"({str(event.get('reason') or '')[:60]})"
            )

        elif etype == "retry":
            self._write(
                f"   ⏳ {self._c('33', 'Retry:')} {event.get('scope')} "
                f"attempt={event.get('attempt')} ({str(event.get('reason') or '')[:60]})"
            )

        elif etype == "error":
            scope = event.get("scope")
            self._write(
                f"   ⚠️  {self._c('31', f'Error [{scope}]:')} "
                f"{str(event.get('error') or '')[:120]}"
            )

        elif etype == "subgoal":
            sg = str(event.get("subgoal") or "").strip()
            dw = str(event.get("done_when") or "").strip()
            budget = event.get("budget")
            meta_parts: list[str] = []
            if dw:
                meta_parts.append(f"done_when={dw}")
            if budget:
                meta_parts.append(f"budget={budget}")
            suffix = f" ({', '.join(meta_parts)})" if meta_parts else ""
            if sg:
                self._write(f"   🎯 {self._c('32', f'Subgoal -> Jev: {sg}{suffix}')}")

        elif etype == "delegation_ended":
            reason = str(event.get("reason") or "returned")
            self._write(f"   ↩️  {self._c('33', f'Delegation -> Manager ({reason})')}")

        elif etype in {"plan_created", "plan_updated"}:
            plan_steps = event.get("steps") or []
            title = "Plan" if etype == "plan_created" else "Plan updated"
            self._write(f"🗺️  {self._c('1;36', f'{title} ({len(plan_steps)} steps):')}")
            for ps in plan_steps:
                extra = f" ({ps['target_app']})" if ps.get("target_app") else ""
                if ps.get("progress"):
                    extra += f" [{ps['progress']}]"
                if ps.get("done_when"):
                    extra += f" [done:{ps['done_when']}]"
                status = str(ps.get("status") or "")
                mark = "✓ " if status == "done" else ("→ " if status == "in_progress" else "")
                self._write(f"   {mark}{ps['id']}. [{ps['kind']}] {ps['intent']}{extra}")

        elif etype == "text_bindings":
            bindings = event.get("bindings") or {}
            if bindings:
                pairs = ", ".join(f"{k}={v}" for k, v in bindings.items())
                self._write(f"   🔗 {self._c('36', f'Text bindings: {pairs}')}")

        elif etype == "coord_hint":
            lbl = str(event.get("label") or "")
            xy = event.get("xy") or []
            if xy:
                self._write(f"   📍 {self._c('36', f'Coord cached: {lbl} @{tuple(xy)}')}")

        elif etype == "plan_step_done":
            sid = event.get("step_id")
            intent = event.get("intent", "")
            res_txt = event.get("result", "")
            suffix = f" -> {res_txt}" if res_txt else ""
            self._write(f"   ✅ {self._c('32', f'Plan step #{sid} done ({intent}){suffix}')}")

        elif etype == "guard_blocked":
            reason = event.get("reason", "")
            self._write(f"   🛡️  {self._c('33', f'NavigationGuard: {reason}')}")

        elif etype == "decision":
            action: AgentAction = event["action"]
            el: UIElement | None = event.get("target_element")
            decide_ms = float(event.get("decide_ms", 0.0))
            srv_ms = event.get("server_decide_ms")
            if action.note:
                self._write(f"{self._c('1', f'{action.source} response:')}")
                self._write(f"  {action.note}")
            srv_part = f", srv={srv_ms:.0f}ms" if srv_ms is not None else ""
            act_desc = describe_action(action, el)
            self._write(
                f"⚡ {self._c('35', f'[{action.source}]')} {act_desc} "
                f"{self._c('2', f'(conf={action.confidence:.2f}, {decide_ms:.0f}ms{srv_part})')}"
            )
            if self.debug:
                jev_tok = int(event.get("jev_tokens", 0))
                llm_tok = int(event.get("llm_tokens", 0))
                self._write(self._c("2", f"   tokens: jev={jev_tok}, llm={llm_tok}"))

        elif etype == "tool_result":
            output = str(event.get("output", ""))
            trace = event.get("step_trace")
            exec_ms = trace.execute_ms if trace is not None else 0.0
            ok = trace.executed if trace is not None else True
            action: AgentAction | None = trace.action if trace is not None else None
            if self.debug and action is not None:
                self._write("🔧 Tool results:")
                self._write("  <result>")
                self._write(f"  <name>{action.action.value.lower()}</name>")
                self._write(f"  <output>{output}</output>")
                self._write("  </result>")
            else:
                prefix = "✅" if ok else "❌"
                self._write(f"🔧 {prefix} {output} {self._c('2', f'({exec_ms:.0f}ms)')}")

        elif etype == "app_launch":
            bundle = event.get("bundle_name", "")
            query = event.get("app_query", "")
            reason = f" (matched '{query}')" if query else ""
            self._write(
                f"📲 {self._c('1;34', 'System app launch:')}"
                f" {bundle}{reason} {self._c('2', '(skipped desktop search)')}"
            )

        elif etype == "finding":
            f: ComplianceFinding = event["finding"]
            self._write(
                f"🚨 {self._c('1;31', f'[{f.severity}] {f.category}')} "
                f"(p={f.probability:.2f}) | {f.evidence}"
            )

    def print_summary(self, res: RunResult) -> None:
        self._write("")
        if res.mode == "goal":
            if res.success:
                self._write(f"🎉 {self._c('1;32', 'Goal achieved:')}")
                self._write(f"   {res.goal}")
                if res.steps:
                    final_note = (res.steps[-1].action.note or "").strip()
                    if final_note:
                        # Strip trailing internal escalation metadata like `[low_conf(...); ...]`
                        import re
                        clean_note = re.sub(r"\s*\[[^\]]*(?:low_conf|jev_candidate|llm_lease|jev_failover|scroll_loop|repeat_unchanged|app_drift)[^\]]*\]\s*$", "", final_note).strip()
                        self._write(f"💬 {self._c('1', 'Result:')} {clean_note or final_note}")
            else:
                self._write(f"⚠️  {self._c('1;33', f'Goal stopped ({res.stop_reason}):')}")
                self._write(f"   {res.goal}")
        else:
            completed_reasons = {"audit_completed", "clipboard_bait_observed"}
            stop_reason = (res.stop_reason or "").strip()
            if not stop_reason or stop_reason == "audit_completed":
                self._write(
                    f"🛡️  {self._c('1;32', f'Audit completed: {len(res.findings)} finding(s)')}"
                )
            elif stop_reason in completed_reasons:
                self._write(
                    f"🛡️  {self._c('1;32', f'Audit completed ({stop_reason}): {len(res.findings)} finding(s)')}"
                )
            else:
                self._write(
                    f"⚠️  {self._c('1;33', f'Audit stopped ({stop_reason}): {len(res.findings)} finding(s)')}"
                )
            for f in res.findings:
                self._write(
                    f"  - [{f.severity}] {f.category} (p={f.probability:.2f}) | {f.evidence}"
                )
                self._write(f"      依据：{f.rule_ref}")

        srv_summary = (
            f" | 纯服务端均耗时: {res.avg_server_decide_ms:.0f}ms"
            if res.avg_server_decide_ms is not None
            else ""
        )
        dur_summary = format_duration_ms(res.total_duration_ms)
        self._write(
            self._c(
                "2",
                f"📊 Steps: {len(res.steps)} | Screens: {res.visited_screens} | Duration: {dur_summary} | "
                f"Avg decide: {res.avg_decide_ms:.0f}ms{srv_summary} | "
                f"Tokens(Jev/LLM): {res.total_input_tokens}/{res.total_llm_tokens}",
            )
        )
        tb = res.timing_breakdown or {}
        if tb and res.total_duration_ms > 0:
            segs = [
                f"观测 {format_duration_ms(float(tb.get('observe_ms', 0.0) or 0.0))}",
                f"决策 {format_duration_ms(float(tb.get('decide_ms', 0.0) or 0.0))}"
                f" (Jev {format_duration_ms(float(tb.get('jev_ms', 0.0) or 0.0))} / LLM {format_duration_ms(float(tb.get('llm_ms', 0.0) or 0.0))})",
                f"执行 {format_duration_ms(float(tb.get('execute_ms', 0.0) or 0.0))}",
            ]
            if float(tb.get("init_ms", 0.0) or 0.0) >= 1.0:
                segs.insert(0, f"初始化 {format_duration_ms(float(tb['init_ms']))}")
            if float(tb.get("sleep_ms", 0.0) or 0.0) > 0:
                segs.append(f"等待 {format_duration_ms(float(tb['sleep_ms']))}")
            if float(tb.get("overhead_ms", 0.0) or 0.0) >= 100.0:
                segs.append(f"调度 {format_duration_ms(float(tb['overhead_ms']))}")
            self._write(self._c("2", "⏱️  Timing: " + " | ".join(segs)))
        if res.report_html_path:
            self._write(f"📄 Report: {res.report_html_path}")
