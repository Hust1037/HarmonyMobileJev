"""Self-contained interactive JavaScript for the `hmjev web` Live Inspector & SoM Workbench."""

from __future__ import annotations

WORKBENCH_SCRIPT = r"""<script>
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);

  const state = {
    status: "idle",
    traceName: "",
    replayMode: false,
    followLive: true,
    steps: [],
    findings: [],
    selectedIdx: -1, // index into state.steps
    activeTab: "overview",
    pendingStep: null, // live in-progress step before step_complete arrives
    liveScreenSize: [1260, 2720],
    liveSomBoxes: [],
    liveScreenshotUrl: null,
    hoveredIdx: null,
    sse: null,
    previewTimer: null,
    scenarioMap: {},
    promptDrafts: {},
  };

  function esc(v) {
    return String(v == null ? "" : v)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function ownerClass(owner) {
    const o = String(owner || "").toLowerCase();
    if (o.includes("jev")) return "jev";
    if (o.includes("l2a") || o.includes("llm") || o.includes("manager")) return "llm";
    if (o.includes("playbook") || o.includes("probe")) return "playbook";
    return "rule";
  }

  function ownerLabel(owner) {
    const o = String(owner || "").toLowerCase();
    if (o === "jev") return "JEV";
    if (o === "l2a" || o === "llm") return "LLM";
    if (o === "manager") return "MGR";
    if (o === "playbook") return "PLAY";
    if (o === "scripted_probe") return "PROBE";
    return (o || "?").slice(0, 6).toUpperCase();
  }

  function showErr(msg) {
    const b = $("errBanner");
    if (!msg) { b.classList.remove("show"); b.textContent = ""; return; }
    b.textContent = msg; b.classList.add("show");
  }

  function setStatus(s) {
    state.status = s || "idle";
    const pill = $("statusPill");
    pill.textContent = state.status.toUpperCase();
    pill.className = "status-pill" + (state.status === "running" ? " running" : (state.status === "stopping" ? " stopping" : ""));
    $("startBtn").disabled = state.status !== "idle";
    $("stopBtn").disabled = state.status !== "running";
  }

  function updateKPIs() {
    const steps = state.steps;
    $("kpiSteps").textContent = String(steps.length);
    $("timelineCount").textContent = steps.length + " 步";
    $("kpiFindings").textContent = String(state.findings.length);
    $("tabFindCount").textContent = String(state.findings.length);
    $("kpiTrace").textContent = state.traceName || "-";
    if (!steps.length) {
      $("kpiJevHit").textContent = "-";
      $("kpiLlmCalls").textContent = "0";
      $("kpiAvgMs").textContent = "-";
      $("kpiTokens").textContent = "0 / 0";
      return;
    }
    let jevExec = 0, llmCalls = 0, sumDecide = 0, cntDecide = 0, jevTok = 0, llmTok = 0;
    for (const s of steps) {
      const o = String(s.owner || (s.action && s.action.source) || "");
      if (o === "jev") jevExec++;
      if ((s.llm_input_tokens || 0) > 0 || o === "l2a" || o === "llm" || o === "manager") llmCalls++;
      const d = (s.latency_ms && s.latency_ms.decide) || 0;
      if (d > 0) { sumDecide += d; cntDecide++; }
      jevTok += Number(s.jev_input_tokens || 0);
      llmTok += Number(s.llm_input_tokens || 0) + Number(s.llm_output_tokens || 0);
    }
    $("kpiJevHit").textContent = Math.round((jevExec / steps.length) * 100) + "%";
    $("kpiLlmCalls").textContent = String(llmCalls);
    $("kpiAvgMs").textContent = cntDecide ? Math.round(sumDecide / cntDecide) + "ms" : "-";
    $("kpiTokens").textContent = jevTok + " / " + llmTok;
  }

  function currentStepObj() {
    if (state.selectedIdx >= 0 && state.selectedIdx < state.steps.length) {
      return state.steps[state.selectedIdx];
    }
    return state.pendingStep;
  }

  function findingsForStep(stepNum) {
    return state.findings.filter((f) => Number(f.step) === Number(stepNum));
  }

  function renderTimeline() {
    const list = $("timelineList");
    if (!state.steps.length && !state.pendingStep) {
      list.innerHTML = '<div class="empty-hint">点击上方「▶ 启动运行」实时观察，或选择「回放」下拉查看历史轨迹。</div>';
      return;
    }
    let html = "";
    state.steps.forEach((s, i) => {
      const act = s.action || {};
      const o = s.owner || act.source || "";
      const lat = (s.latency_ms && s.latency_ms.decide != null) ? Math.round(s.latency_ms.decide) + "ms" : "-";
      const lbl = s.target_label || (act.tap_xy ? "xy(" + act.tap_xy.join(",") + ")" : (act.note || "").slice(0, 32));
      const fCnt = findingsForStep(s.step).length;
      const sel = i === state.selectedIdx ? " selected" : "";
      html += '<div class="step-row' + sel + '" data-i="' + i + '">'
        + '<span class="step-num">#' + esc(s.step) + '</span>'
        + '<span class="badge ' + ownerClass(o) + '">' + esc(ownerLabel(o)) + '</span>'
        + '<span class="step-main"><span class="act">' + esc(act.action || "") + '</span>'
        + (act.target_index != null ? '<span class="lbl">[' + esc(act.target_index) + ']</span>' : '')
        + '<span class="lbl">' + esc(lbl) + '</span>'
        + (fCnt ? '<span class="ftag">⚠ ' + fCnt + '</span>' : '')
        + '</span>'
        + '<span class="step-lat">' + esc(lat) + '</span>'
        + '<span class="' + (s.executed ? "dot-ok" : "dot-err") + '" title="' + esc(s.error || "OK") + '"></span>'
        + '</div>';
    });
    if (state.pendingStep && !state.replayMode) {
      html += '<div class="step-row" style="border-style:dashed;opacity:.85;">'
        + '<span class="step-num">#' + esc(state.pendingStep.step) + '</span>'
        + '<span class="badge rule">THINK</span>'
        + '<span class="step-main"><span class="lbl">' + esc(state.pendingStep.foreground_bundle || "观测中…") + '</span></span>'
        + '<span class="step-lat">…</span><span class="dot-ok" style="background:#38bdf8;"></span></div>';
    }
    list.innerHTML = html;
    list.querySelectorAll(".step-row[data-i]").forEach((row) => {
      row.addEventListener("click", () => {
        state.selectedIdx = Number(row.getAttribute("data-i"));
        state.followLive = false;
        updateAllViews();
      });
    });
    if (state.followLive) list.scrollTop = list.scrollHeight;
  }

  function renderProbBars(title, choiceObj, isTarget) {
    if (!choiceObj || !choiceObj.probabilities) return "";
    const entries = Object.entries(choiceObj.probabilities).sort((a, b) => Number(b[1]) - Number(a[1])).slice(0, 8);
    if (!entries.length) return "";
    const chosenKey = String(choiceObj.choice || "");
    const ins = (currentStepObj() && currentStepObj().inspector) || {};
    const boxes = ins.som_boxes || [];
    const labelMap = {};
    for (const b of boxes) labelMap[String(b.index)] = b.label || b.node_type || "";
    let rows = "";
    for (const [k, v] of entries) {
      const pct = Math.max(0, Math.min(100, Math.round(Number(v) * 1000) / 10));
      const isChosen = String(k) === chosenKey;
      const isHov = isTarget && state.hoveredIdx !== null && String(k) === String(state.hoveredIdx);
      const disp = isTarget ? "[" + k + "] " + (labelMap[String(k)] || "") : k;
      const idxAttr = isTarget && /^\d+$/.test(k) ? ' data-idx="' + esc(k) + '"' : "";
      rows += '<div class="prob-row' + (isChosen ? " is-chosen" : "") + (isHov ? " is-hovered" : "") + '"' + idxAttr + '>'
        + '<span class="prob-label" title="' + esc(disp) + '">' + esc(disp) + '</span>'
        + '<div class="prob-track"><div class="prob-fill" style="width:' + pct + '%;"></div></div>'
        + '<span class="prob-pct">' + pct.toFixed(1) + '%</span></div>';
    }
    return '<div class="prob-card"><h4>' + esc(title) + '</h4>' + rows + '</div>';
  }

  function bindHoverSync(container) {
    container.querySelectorAll("[data-idx]").forEach((el) => {
      el.addEventListener("mouseenter", () => setHovered(el.getAttribute("data-idx")));
      el.addEventListener("mouseleave", () => setHovered(null));
    });
  }

  function setHovered(idx) {
    state.hoveredIdx = idx == null ? null : String(idx);
    document.querySelectorAll(".prob-row[data-idx]").forEach((r) => {
      r.classList.toggle("is-hovered", state.hoveredIdx !== null && r.getAttribute("data-idx") === state.hoveredIdx);
    });
    document.querySelectorAll(".som-box[data-idx]").forEach((g) => {
      g.classList.toggle("is-hovered", state.hoveredIdx !== null && g.getAttribute("data-idx") === state.hoveredIdx);
    });
  }

  function copyBlock(text, btn) {
    if (!navigator.clipboard) return;
    navigator.clipboard.writeText(text).then(() => {
      const old = btn.textContent; btn.textContent = "已复制";
      setTimeout(() => { btn.textContent = old; }, 1000);
    }).catch(() => {});
  }

  function renderInspector() {
    const body = $("inspectorBody");
    const step = currentStepObj();
    if (!step) {
      body.innerHTML = '<div class="empty-hint">选中左侧任意步骤，查看 Jev / LLM 完整提示词、候选概率分布、推理依据与屏幕 DOM。</div>';
      return;
    }
    const ins = step.inspector || {};
    const jev = ins.jev || null;
    const llm = ins.llm || null;
    const act = step.action || {};
    const tab = state.activeTab;

    if (tab === "overview") {
      let html = '<div class="summary-card">';
      html += '<div class="summary-top">'
        + '<span class="badge ' + ownerClass(step.owner || act.source) + '">' + esc(ownerLabel(step.owner || act.source)) + '</span>'
        + '<strong style="font-family:var(--mono);">' + esc(act.action || "PENDING")
        + (act.target_index != null ? ' [' + esc(act.target_index) + '] ' + esc(step.target_label || "") : "")
        + (act.tap_xy ? ' xy=(' + esc(act.tap_xy.join(", ")) + ')' : "")
        + '</strong>'
        + '<span style="color:#64748b;font-size:11px;">' + esc(step.foreground_bundle || "") + '</span>'
        + (step.error ? '<span style="color:#b91c1c;font-weight:700;font-size:11px;">✕ ' + esc(step.error) + '</span>' : '')
        + '</div>';
      if (llm && llm.hybrid_hint) {
        html += '<div style="font-size:11.5px;color:#92400e;"><strong>升维原因：</strong>' + esc(llm.hybrid_hint) + '</div>';
      }
      if (llm && llm.reasoning) {
        html += '<div class="reason-box"><strong>LLM 思考：</strong>' + esc(llm.reasoning) + '</div>';
      } else if (act.note) {
        html += '<div style="font-size:11.5px;color:#475569;margin-top:4px;">' + esc(act.note) + '</div>';
      }
      html += '</div>';

      if (jev && jev.choices) {
        html += '<div class="prob-grid">'
          + renderProbBars("Jev Action 概率分布", jev.choices.action, false)
          + renderProbBars("Jev Target Top-K 概率（悬停联动右侧框）", jev.choices.target, true)
          + '</div>';
      } else if (!llm) {
        html += '<div class="empty-hint" style="padding:14px;">该步骤无 Jev/LLM 概率数据（历史旧轨迹或 Playbook/Probe 动作）。新从工作台运行的步骤会记录完整提示词与概率。</div>';
      }
      body.innerHTML = html;
      bindHoverSync(body);
      return;
    }

    if (tab === "jev") {
      if (!jev) {
        body.innerHTML = '<div class="empty-hint">本步未调用 Jev（或为历史旧轨迹，未开启 Inspector 采样）。</div>';
        return;
      }
      const stateTxt = typeof jev.state === "string" ? jev.state : JSON.stringify(jev.state, null, 2);
      const qTxt = JSON.stringify(jev.questions || {}, null, 2);
      body.innerHTML = '<div class="sub-lbl"><span>Jev State · model=' + esc(jev.model) + ' · ' + esc(jev.latency_ms) + 'ms · ' + esc(jev.input_tokens) + ' tok</span>'
        + '<button class="copy-btn" data-copy="jstate" type="button">复制</button></div>'
        + '<pre id="pre-jstate" class="prompt-pre">' + esc(stateTxt) + '</pre>'
        + '<div class="sub-lbl"><span>Jev Questions &amp; Criteria</span><button class="copy-btn" data-copy="jq" type="button">复制</button></div>'
        + '<pre id="pre-jq" class="prompt-pre">' + esc(qTxt) + '</pre>';
      body.querySelectorAll(".copy-btn").forEach((b) => {
        b.addEventListener("click", () => copyBlock($("pre-" + b.getAttribute("data-copy")).textContent, b));
      });
      return;
    }

    if (tab === "llm") {
      if (!llm) {
        body.innerHTML = '<div class="empty-hint">本步未调用 LLM。</div>';
        return;
      }
      body.innerHTML = '<div class="sub-lbl"><span>LLM System Prompt · model=' + esc(llm.model) + ' · vision=' + esc(llm.used_vision) + ' · ' + esc(llm.latency_ms) + 'ms</span>'
        + '<button class="copy-btn" data-copy="lsys" type="button">复制</button></div>'
        + '<pre id="pre-lsys" class="prompt-pre">' + esc(llm.system_prompt || "(empty)") + '</pre>'
        + '<div class="sub-lbl"><span>LLM User Prompt</span><button class="copy-btn" data-copy="luser" type="button">复制</button></div>'
        + '<pre id="pre-luser" class="prompt-pre">' + esc(llm.user_prompt || "(empty)") + '</pre>'
        + '<div class="sub-lbl"><span>LLM Raw Output</span><button class="copy-btn" data-copy="lraw" type="button">复制</button></div>'
        + '<pre id="pre-lraw" class="prompt-pre">' + esc(llm.raw_text || "(empty)") + '</pre>';
      body.querySelectorAll(".copy-btn").forEach((b) => {
        b.addEventListener("click", () => copyBlock($("pre-" + b.getAttribute("data-copy")).textContent, b));
      });
      return;
    }

    if (tab === "dump") {
      const lines = step.screen_dump || [];
      body.innerHTML = lines.length
        ? '<pre class="prompt-pre" style="max-height:none;">' + esc(lines.join("\n")) + '</pre>'
        : '<div class="empty-hint">本步无 Screen Dump 记录。</div>';
      return;
    }

    if (tab === "findings") {
      if (!state.findings.length) {
        body.innerHTML = '<div class="empty-hint">暂无安全发现（Findings）。</div>';
        return;
      }
      body.innerHTML = state.findings.map((f) => (
        '<div class="finding-card"><strong>[Step #' + esc(f.step) + '] ' + esc(f.severity) + ' · ' + esc(f.category) + '</strong>'
        + '<div style="margin-top:3px;">' + esc(f.evidence || "") + '</div>'
        + '<div style="margin-top:2px;font-size:11px;color:#991b1b;">' + esc(f.rule_ref || "") + '</div></div>'
      )).join("");
    }
  }

  function renderStage() {
    const step = currentStepObj();
    const isLiveView = state.followLive && !state.replayMode;
    const pill = $("stagePill");
    if (isLiveView) {
      pill.textContent = state.status === "running" ? "● LIVE 运行中" : "● LIVE 预览";
      pill.className = "stage-pill live";
      $("backLiveBtn").style.display = "none";
    } else {
      pill.textContent = step ? ("⏸ 回看 Step #" + step.step) : "⏸ 回放模式";
      pill.className = "stage-pill freeze";
      $("backLiveBtn").style.display = state.replayMode ? "none" : "inline-flex";
    }

    const ins = (step && step.inspector) || {};
    const llmSomUrl = ins.llm && ins.llm.som_screenshot_url;
    $("chkBackendSom").disabled = !llmSomUrl;
    if (!llmSomUrl && $("chkBackendSom").checked) $("chkBackendSom").checked = false;

    const img = $("phoneImg");
    const empty = $("phoneEmpty");
    const useBackend = $("chkBackendSom").checked && llmSomUrl;
    const targetUrl = useBackend ? llmSomUrl : ((step && step.screenshot_url) || (isLiveView ? state.liveScreenshotUrl : null));

    if (targetUrl) {
      if (img.getAttribute("src") !== targetUrl) img.setAttribute("src", targetUrl);
      img.style.display = "block";
      empty.style.display = "none";
    } else if (isLiveView && state.status === "idle" && $("chkPreview").checked) {
      // idle preview polls directly onto phoneImg
    } else {
      img.style.display = "none";
      empty.style.display = "block";
    }

    const sz = ins.screen_size || state.liveScreenSize || [1260, 2720];
    const W = Math.max(1, Number(sz[0] || 1260));
    const H = Math.max(1, Number(sz[1] || 2720));
    $("phoneShell").style.aspectRatio = W + " / " + H;
    $("screenMeta").textContent = W + "×" + H + " · " + ((ins.som_boxes || state.liveSomBoxes || []).length) + " boxes";

    const svg = $("somSvg");
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);
    if (useBackend || (!$("chkSom").checked && !$("chkDecision").checked)) {
      svg.innerHTML = "";
    } else {
      svg.innerHTML = buildSomSvg(step, ins, W, H);
      bindSvgInteractions(svg, ins);
    }

    const chip = $("calloutChip");
    if ($("chkDecision").checked && step) {
      const act = step.action || {};
      const llm = ins.llm;
      if (llm && llm.reasoning) {
        chip.textContent = "LLM: " + llm.reasoning.slice(0, 96);
        chip.classList.add("show");
      } else if (ins.jev && ins.jev.choices && ins.jev.choices.action) {
        const ac = ins.jev.choices.action;
        const tc = ins.jev.choices.target;
        chip.textContent = "Jev: " + ac.choice + " (" + Math.round((ac.confidence || 0) * 100) + "%)"
          + (tc && ac.choice === "TAP" ? " → [" + tc.choice + "] " + (step.target_label || "") + " (" + Math.round((tc.confidence || 0) * 100) + "%)" : "");
        chip.classList.add("show");
      } else {
        chip.classList.remove("show");
      }
    } else {
      chip.classList.remove("show");
    }
  }

  function buildSomSvg(step, ins, W, H) {
    const showSom = $("chkSom").checked;
    const showDec = $("chkDecision").checked;
    const boxes = ins.som_boxes || state.liveSomBoxes || [];
    const act = (step && step.action) || {};
    const chosenIdx = act.target_index != null ? Number(act.target_index) : null;
    const jevProbs = (ins.jev && ins.jev.choices && ins.jev.choices.target && ins.jev.choices.target.probabilities) || {};
    const topSet = new Set(Object.entries(jevProbs).sort((a, b) => Number(b[1]) - Number(a[1])).slice(0, 5).map(([k]) => String(k)));
    const sw = Math.max(2, Math.round(W / 320));
    const fs = Math.max(22, Math.round(W / 44));
    let out = "";

    for (const b of boxes) {
      const idx = b.index;
      const isChosen = showDec && chosenIdx !== null && Number(idx) === chosenIdx;
      const prob = jevProbs[String(idx)];
      const isTop = showDec && topSet.has(String(idx));
      if (!showSom && !isChosen && !isTop) continue;
      const [x1, y1, x2, y2] = b.bounds;
      const bw = Math.max(4, x2 - x1), bh = Math.max(4, y2 - y1);
      const col = isChosen ? "#d97706" : (b.color || "#dc2626");
      const badgeTxt = isTop && prob != null ? "[" + idx + "] " + Math.round(prob * 100) + "%" : String(idx);
      const tw = Math.max(fs * 1.1, badgeTxt.length * fs * 0.62 + 12);
      const th = fs + 10;
      const by = Math.max(0, y1 - th + 4);
      const bx = Math.max(0, Math.min(W - tw, x1));
      const cls = "som-box" + (isChosen ? " is-chosen" : "") + (state.hoveredIdx === String(idx) ? " is-hovered" : "");
      out += '<g class="' + cls + '" data-idx="' + idx + '" data-meta="' + esc("[" + idx + "] " + b.node_type + " · " + (b.label || "(unnamed)") + (prob != null ? " · Jev " + (prob * 100).toFixed(1) + "%" : "")) + '">'
        + '<rect class="box-rect' + (isChosen ? " som-chosen-ring" : "") + '" x="' + x1 + '" y="' + y1 + '" width="' + bw + '" height="' + bh + '" rx="6" fill="' + col + '" stroke="' + col + '" stroke-width="' + (isChosen ? sw * 2.5 : sw) + '" />'
        + '<rect x="' + bx + '" y="' + by + '" width="' + tw + '" height="' + th + '" rx="4" fill="' + col + '" />'
        + '<text x="' + (bx + tw / 2) + '" y="' + (by + th - 8) + '" text-anchor="middle" fill="#fff" font-size="' + fs + '" font-weight="700" font-family="ui-monospace, monospace">' + esc(badgeTxt) + '</text>'
        + '</g>';
    }

    if (showDec && ins.tap_pixel && ins.tap_pixel.length === 2) {
      const [px, py] = ins.tap_pixel;
      const r = Math.max(22, Math.round(W / 32));
      out += '<g pointer-events="none">'
        + '<circle cx="' + px + '" cy="' + py + '" r="' + r + '" fill="rgba(217,119,6,0.22)" stroke="#f59e0b" stroke-width="' + (sw * 2) + '" />'
        + '<line x1="' + (px - r * 1.45) + '" y1="' + py + '" x2="' + (px + r * 1.45) + '" y2="' + py + '" stroke="#ffffff" stroke-width="' + sw + '" />'
        + '<line x1="' + px + '" y1="' + (py - r * 1.45) + '" x2="' + px + '" y2="' + (py + r * 1.45) + '" stroke="#ffffff" stroke-width="' + sw + '" />'
        + '<circle cx="' + px + '" cy="' + py + '" r="' + Math.round(r * 0.28) + '" fill="#d97706" /></g>';
    }
    return out;
  }

  function bindSvgInteractions(svg) {
    const tip = $("somTooltip");
    svg.querySelectorAll(".som-box[data-idx]").forEach((g) => {
      g.addEventListener("mouseenter", (ev) => {
        setHovered(g.getAttribute("data-idx"));
        tip.textContent = g.getAttribute("data-meta") || "";
        tip.style.display = "block";
        tip.style.left = (ev.clientX + 12) + "px";
        tip.style.top = (ev.clientY + 12) + "px";
      });
      g.addEventListener("mousemove", (ev) => {
        tip.style.left = (ev.clientX + 12) + "px";
        tip.style.top = (ev.clientY + 12) + "px";
      });
      g.addEventListener("mouseleave", () => {
        setHovered(null);
        tip.style.display = "none";
      });
    });
  }

  function updateAllViews() {
    updateKPIs();
    renderTimeline();
    renderInspector();
    renderStage();
  }

  async function refreshDevices() {
    try {
      const r = await fetch("/api/devices");
      const d = await r.json();
      const sel = $("deviceSel");
      const prev = sel.value;
      sel.innerHTML = '<option value="">自动检测</option>';
      for (const dev of (d.devices || [])) {
        const opt = document.createElement("option");
        opt.value = typeof dev === "string" ? dev : (dev.serial || "");
        opt.textContent = typeof dev === "string" ? dev : (dev.serial + (dev.model ? " (" + dev.model + ")" : ""));
        sel.appendChild(opt);
      }
      if (prev) sel.value = prev;
      refreshApps();
    } catch (_) {}
  }

  async function refreshApps() {
    try {
      const serial = encodeURIComponent($("deviceSel").value || "");
      const r = await fetch("/api/apps?serial=" + serial);
      const d = await r.json();
      $("appList").innerHTML = (d.apps || []).map((b) => '<option value="' + esc(b) + '"></option>').join("");
    } catch (_) {}
  }

  async function refreshTraces() {
    try {
      const r = await fetch("/api/traces");
      const d = await r.json();
      const sel = $("traceSel");
      const prev = sel.value;
      sel.innerHTML = '<option value="">-- 当前实时 / 选择历史轨迹 --</option>';
      for (const t of (d.traces || [])) {
        const opt = document.createElement("option");
        opt.value = t.name;
        opt.textContent = t.name + " · " + (t.brain || t.mode) + " · " + t.steps + "步" + (t.has_screenshots ? " 📷" : "");
        sel.appendChild(opt);
      }
      if (prev) sel.value = prev;
    } catch (_) {}
  }

  async function loadTrace(name) {
    if (!name) {
      state.replayMode = false;
      state.followLive = true;
      await hydrateSession();
      return;
    }
    showErr("");
    try {
      const r = await fetch("/api/traces/" + encodeURIComponent(name));
      const d = await r.json();
      if (!d.ok) { showErr(d.error || "加载轨迹失败"); return; }
      state.replayMode = true;
      state.followLive = false;
      state.traceName = d.name;
      state.steps = d.steps || [];
      state.findings = d.findings || [];
      state.pendingStep = null;
      state.selectedIdx = state.steps.length ? state.steps.length - 1 : -1;
      updateAllViews();
    } catch (e) {
      showErr("加载轨迹失败: " + e);
    }
  }

  async function hydrateSession() {
    try {
      const r = await fetch("/api/session");
      const d = await r.json();
      setStatus(d.status || "idle");
      const ar = d.active_run || {};
      if (!state.replayMode) {
        state.traceName = ar.trace_name || "";
        state.steps = ar.steps || [];
        state.findings = ar.findings || [];
        state.liveScreenSize = ar.latest_screen_size || [1260, 2720];
        state.liveSomBoxes = ar.latest_som_boxes || [];
        state.liveScreenshotUrl = ar.latest_screenshot_url || null;
        if (state.steps.length && state.followLive) state.selectedIdx = state.steps.length - 1;
        updateAllViews();
      }
    } catch (_) {}
  }

  function connectSSE() {
    if (state.sse) state.sse.close();
    const es = new EventSource("/api/events");
    state.sse = es;
    es.addEventListener("run_started", (e) => {
      const d = JSON.parse(e.data);
      setStatus("running");
      showErr("");
      state.replayMode = false;
      state.followLive = true;
      $("traceSel").value = "";
      state.traceName = (d.active_run && d.active_run.trace_name) || "";
      state.steps = [];
      state.findings = [];
      state.pendingStep = null;
      state.selectedIdx = -1;
      updateAllViews();
    });
    es.addEventListener("step_start", (e) => {
      const d = JSON.parse(e.data);
      state.liveScreenSize = d.screen_size || state.liveScreenSize;
      state.liveSomBoxes = d.som_boxes || [];
      if (d.screenshot_url) state.liveScreenshotUrl = d.screenshot_url;
      state.pendingStep = {
        step: d.step,
        foreground_bundle: d.foreground_bundle,
        screenshot_url: d.screenshot_url,
        action: { action: "THINKING" },
        owner: "rule",
        inspector: { screen_size: d.screen_size, som_boxes: d.som_boxes },
      };
      if (!state.replayMode) {
        if (state.followLive) state.selectedIdx = -1;
        updateAllViews();
      }
    });
    es.addEventListener("jev_prompt_debug", (e) => {
      const d = JSON.parse(e.data);
      if (state.pendingStep) {
        state.pendingStep.owner = "jev";
        state.pendingStep.inspector = state.pendingStep.inspector || {};
        state.pendingStep.inspector.jev = d;
        if (!state.replayMode && state.followLive) updateAllViews();
      }
    });
    es.addEventListener("llm_prompt_debug", (e) => {
      const d = JSON.parse(e.data);
      if (state.pendingStep) {
        state.pendingStep.owner = "l2a";
        state.pendingStep.inspector = state.pendingStep.inspector || {};
        state.pendingStep.inspector.llm = d;
        if (!state.replayMode && state.followLive) updateAllViews();
      }
    });
    es.addEventListener("step_complete", (e) => {
      const d = JSON.parse(e.data);
      if (!d.step_trace) return;
      state.steps.push(d.step_trace);
      if (d.step_trace.screenshot_url) state.liveScreenshotUrl = d.step_trace.screenshot_url;
      state.pendingStep = null;
      if (!state.replayMode) {
        if (state.followLive) state.selectedIdx = state.steps.length - 1;
        updateAllViews();
      }
    });
    es.addEventListener("finding", (e) => {
      const d = JSON.parse(e.data);
      if (d.finding) { state.findings.push(d.finding); updateAllViews(); }
    });
    es.addEventListener("run_stopping", () => setStatus("stopping"));
    es.addEventListener("run_finished", (e) => {
      setStatus("idle");
      state.pendingStep = null;
      refreshTraces();
      if (!state.replayMode) updateAllViews();
    });
    es.addEventListener("run_error", (e) => {
      const d = JSON.parse(e.data);
      setStatus("idle");
      state.pendingStep = null;
      showErr("运行失败: " + (d.error || "unknown error"));
    });
  }

  function startIdlePreviewLoop() {
    if (state.previewTimer) clearInterval(state.previewTimer);
    state.previewTimer = setInterval(() => {
      if (state.status !== "idle" || state.replayMode || !state.followLive || !$("chkPreview").checked) return;
      if ($("driverSel").value === "mock") return;
      const img = $("phoneImg");
      const serial = encodeURIComponent($("deviceSel").value || "");
      const url = "/api/live/frame.jpg?refresh=1&serial=" + serial + "&t=" + Date.now();
      const probe = new Image();
      probe.onload = () => {
        if (state.status === "idle" && !state.replayMode && state.followLive && $("chkPreview").checked) {
          img.src = url;
          img.style.display = "block";
          $("phoneEmpty").style.display = "none";
        }
      };
      probe.src = url;
    }, 1200);
  }

  function flashPromptMsg(text, isErr) {
    const el = $("promptSaveMsg");
    if (!el) return;
    el.style.color = isErr ? "#b91c1c" : "#15803d";
    el.textContent = text;
    clearTimeout(window._promptMsgTimer);
    if (text) window._promptMsgTimer = setTimeout(() => { el.textContent = ""; }, 2600);
  }

  function syncPromptBarForScenario(scenId) {
    const meta = state.scenarioMap[scenId];
    const ta = $("scenarioPromptInput");
    const desc = $("promptDesc");
    const badge = $("promptBadge");
    if (!meta || !ta || !desc || !badge) return;
    const draft = state.promptDrafts[scenId];
    const val = draft !== undefined ? draft : (meta.effective_prompt || meta.default_prompt || "");
    ta.value = val;
    const defVal = String(meta.default_prompt || "").trim();
    const curVal = String(val || "").trim();
    const isCustom = Boolean(curVal) && curVal !== defVal;
    badge.textContent = isCustom ? "已自定义" : "默认";
    badge.className = "badge " + (isCustom ? "jev" : "rule");
    desc.textContent = meta.label + " (" + meta.id + ") · " + (meta.description || "") + " — 改动后点「启动运行」立即生效，点「保存默认」写入配置。";
  }

  function applyPromptsResponse(data) {
    const list = (data && data.scenarios) || [];
    state.scenarioMap = {};
    list.forEach((item) => {
      state.scenarioMap[item.id] = item;
      state.promptDrafts[item.id] = item.effective_prompt || item.default_prompt || "";
    });
    const sel = $("scenarioSel");
    if (sel && list.length) {
      const prev = sel.value || "enforce-grant";
      Array.from(sel.options).forEach((opt) => {
        const meta = state.scenarioMap[opt.value];
        if (meta) opt.textContent = meta.id + " · " + meta.label;
      });
      sel.value = state.scenarioMap[prev] ? prev : list[0].id;
      syncPromptBarForScenario(sel.value);
    }
  }

  async function loadScenarioPrompts() {
    try {
      const r = await fetch("/api/prompts");
      if (!r.ok) return;
      const d = await r.json();
      applyPromptsResponse(d);
    } catch (_) {}
  }

  async function saveScenarioPrompt(resetToDefault) {
    const scen = $("scenarioSel").value;
    const promptVal = resetToDefault ? "" : $("scenarioPromptInput").value.trim();
    try {
      const r = await fetch("/api/prompts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scenario: scen, prompt: promptVal }),
      });
      const d = await r.json();
      if (!r.ok || !d.ok) {
        flashPromptMsg(d.error || "保存失败", true);
        return;
      }
      applyPromptsResponse(d);
      flashPromptMsg(resetToDefault ? "已恢复默认" : "已保存为默认", false);
    } catch (e) {
      flashPromptMsg("保存失败: " + e, true);
    }
  }

  async function startRun() {
    showErr("");
    const mode = $("modeSel").value;
    const scenPromptEl = $("scenarioPromptInput");
    const payload = {
      mode,
      driver: $("driverSel").value,
      serial: $("deviceSel").value,
      bundle: $("bundleInput").value.trim(),
      goal: $("goalInput").value.trim(),
      scenario: $("scenarioSel").value,
      scenario_prompt: scenPromptEl ? scenPromptEl.value.trim() : "",
      brain: $("brainSel").value,
      focus: $("focusInput").value.trim(),
      steps: Number($("stepsInput").value || 30),
      budget: Number($("budgetInput").value || 0),
    };
    try {
      const r = await fetch("/api/run/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const d = await r.json();
      if (!r.ok || !d.ok) showErr(d.error || "启动失败");
    } catch (e) {
      showErr("启动请求失败: " + e);
    }
  }

  async function stopRun() {
    try { await fetch("/api/run/stop", { method: "POST" }); } catch (_) {}
  }

  // Event bindings
  $("modeSel").addEventListener("change", () => {
    const isGoal = $("modeSel").value === "goal";
    $("goalField").style.display = isGoal ? "flex" : "none";
    $("scenarioField").style.display = isGoal ? "none" : "flex";
    $("focusField").style.display = isGoal ? "none" : "flex";
    if ($("promptBar")) $("promptBar").style.display = isGoal ? "none" : "flex";
    $("targetLbl").textContent = isGoal ? "起始包" : "包名";
  });
  $("scenarioSel").addEventListener("change", (e) => {
    syncPromptBarForScenario(e.target.value);
    flashPromptMsg("", false);
  });
  $("scenarioPromptInput").addEventListener("input", (e) => {
    const scen = $("scenarioSel").value;
    state.promptDrafts[scen] = e.target.value;
    syncPromptBarForScenario(scen);
  });
  $("savePromptBtn").addEventListener("click", () => saveScenarioPrompt(false));
  $("resetPromptBtn").addEventListener("click", () => saveScenarioPrompt(true));
  $("startBtn").addEventListener("click", startRun);
  $("stopBtn").addEventListener("click", stopRun);
  $("refreshDevBtn").addEventListener("click", refreshDevices);
  $("refreshTracesBtn").addEventListener("click", refreshTraces);
  $("traceSel").addEventListener("change", (e) => loadTrace(e.target.value));
  $("backLiveBtn").addEventListener("click", () => {
    state.followLive = true;
    state.selectedIdx = state.steps.length ? state.steps.length - 1 : -1;
    updateAllViews();
  });
  ["chkSom", "chkDecision", "chkBackendSom"].forEach((id) => $(id).addEventListener("change", renderStage));
  document.querySelectorAll(".tab[data-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      btn.classList.add("active");
      state.activeTab = btn.getAttribute("data-tab");
      renderInspector();
    });
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.target && ["INPUT", "SELECT", "TEXTAREA"].includes(ev.target.tagName)) return;
    if (ev.key === "ArrowUp" && state.selectedIdx > 0) {
      ev.preventDefault(); state.followLive = false; state.selectedIdx--; updateAllViews();
    } else if (ev.key === "ArrowDown" && state.selectedIdx < state.steps.length - 1) {
      ev.preventDefault(); state.selectedIdx++;
      if (state.selectedIdx === state.steps.length - 1 && !state.replayMode) state.followLive = true;
      updateAllViews();
    }
  });

  // Boot
  hydrateSession();
  loadScenarioPrompts();
  refreshDevices();
  refreshTraces();
  connectSSE();
  startIdlePreviewLoop();
})();
</script>
</body>
</html>
"""
