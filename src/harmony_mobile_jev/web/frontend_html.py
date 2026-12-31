"""Self-contained HTML + CSS layout for the `hmjev web` Live Inspector & SoM Workbench."""

from __future__ import annotations

WORKBENCH_HTML_HEAD_AND_BODY = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>HarmonyMobileJev · Live Inspector &amp; SoM Workbench</title>
<style>
  :root {
    --bg: #f1f5f9;
    --surface: #ffffff;
    --surface-alt: #f8fafc;
    --border: #cbd5e1;
    --border-soft: #e2e8f0;
    --ink: #0f172a;
    --ink-2: #334155;
    --muted: #64748b;
    --navy: #1e293b;
    --accent: #2563eb;
    --green: #16a34a;
    --red: #dc2626;
    --amber: #d97706;
    --amber-bg: #fffbeb;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; font-family: var(--sans); background: var(--bg); color: var(--ink); font-size: 13px; }
  .app { display: flex; flex-direction: column; height: 100vh; overflow: hidden; }

  /* Header & toolbar */
  header {
    background: var(--navy); color: #f8fafc; padding: 10px 16px;
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    border-bottom: 1px solid #0f172a; flex-shrink: 0;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand-dot { width: 10px; height: 10px; border-radius: 50%; background: #38bdf8; box-shadow: 0 0 0 3px rgba(56,189,248,.25); }
  .brand h1 { margin: 0; font-size: 14px; font-weight: 600; letter-spacing: .2px; }
  .brand small { color: #94a3b8; font-weight: 400; margin-left: 6px; font-size: 12px; }
  .status-pill {
    font-size: 11px; font-weight: 700; letter-spacing: .6px; padding: 3px 10px; border-radius: 999px;
    background: #334155; color: #e2e8f0; text-transform: uppercase;
  }
  .status-pill.running { background: #15803d; color: #ffffff; }
  .status-pill.stopping { background: #b45309; color: #ffffff; }

  .toolbar {
    background: var(--surface); border-bottom: 1px solid var(--border);
    padding: 8px 14px; display: flex; flex-wrap: wrap; align-items: center; gap: 8px; flex-shrink: 0;
  }
  .field { display: flex; align-items: center; gap: 4px; }
  .field label { color: var(--muted); font-size: 11px; font-weight: 600; white-space: nowrap; }
  select, input[type="text"], input[type="number"] {
    height: 28px; border: 1px solid var(--border); border-radius: 5px; padding: 0 7px;
    font-family: var(--sans); font-size: 12px; color: var(--ink); background: var(--surface);
  }
  select:focus, input:focus { outline: 2px solid rgba(37,99,235,.2); border-color: var(--accent); }
  .w-bundle { width: 175px; }
  .w-focus { width: 170px; }
  .w-num { width: 54px; }
  .w-trace { width: 220px; }
  .sep { width: 1px; height: 22px; background: var(--border-soft); margin: 0 2px; }

  button {
    height: 28px; padding: 0 11px; border-radius: 5px; border: 1px solid var(--border);
    background: var(--surface); color: var(--ink); font-size: 12px; font-weight: 500;
    cursor: pointer; display: inline-flex; align-items: center; gap: 5px; white-space: nowrap;
  }
  button:hover:not(:disabled) { background: var(--surface-alt); border-color: #94a3b8; }
  button:disabled { opacity: .48; cursor: not-allowed; }
  button.primary { background: var(--navy); border-color: var(--navy); color: #fff; font-weight: 600; }
  button.primary:hover:not(:disabled) { background: #0f172a; }
  button.danger { background: #fee2e2; border-color: #fca5a5; color: #991b1b; font-weight: 600; }
  button.danger:hover:not(:disabled) { background: #fecaca; }

  .prompt-bar {
    display: flex; flex-wrap: wrap; align-items: flex-start; gap: 10px;
    padding: 7px 14px; background: var(--surface-alt); border-bottom: 1px solid var(--border); flex-shrink: 0;
  }
  .prompt-meta {
    display: flex; align-items: center; gap: 6px; padding-top: 6px; flex-shrink: 0;
    color: var(--ink-2); font-size: 11.5px; font-weight: 600; white-space: nowrap;
  }
  .prompt-editor { flex: 1; min-width: 260px; display: flex; flex-direction: column; gap: 3px; }
  textarea#scenarioPromptInput {
    width: 100%; min-height: 44px; max-height: 120px; resize: vertical;
    padding: 6px 9px; border: 1px solid var(--border); border-radius: 5px;
    font-size: 12px; line-height: 1.45; font-family: var(--sans);
    background: var(--surface); color: var(--ink);
  }
  textarea#scenarioPromptInput:focus { outline: 2px solid rgba(37,99,235,.2); border-color: var(--accent); }
  .prompt-desc { font-size: 11px; color: var(--muted); }
  .prompt-actions { display: flex; align-items: center; gap: 6px; padding-top: 6px; flex-shrink: 0; }
  .prompt-msg { font-size: 11px; color: #15803d; white-space: nowrap; }

  /* KPI Strip */
  .kpi-bar {
    background: var(--surface-alt); border-bottom: 1px solid var(--border);
    padding: 6px 16px; display: flex; flex-wrap: wrap; align-items: center; gap: 18px; flex-shrink: 0;
  }
  .kpi { display: flex; align-items: baseline; gap: 6px; }
  .kpi .k { font-size: 11px; color: var(--muted); }
  .kpi .v { font-size: 13px; font-weight: 700; color: var(--ink); font-family: var(--mono); }
  .kpi .v.accent { color: var(--accent); }
  .kpi .v.warn { color: var(--red); }
  .banner-err {
    display: none; background: #fef2f2; color: #991b1b; border-bottom: 1px solid #fecaca;
    padding: 6px 16px; font-size: 12px; font-weight: 500; flex-shrink: 0;
  }
  .banner-err.show { display: block; }

  /* Main 2-column grid */
  .workspace {
    flex: 1; min-height: 0; display: grid;
    grid-template-columns: minmax(0, 1.38fr) minmax(360px, 0.92fr);
    gap: 0;
  }
  .left-pane {
    display: flex; flex-direction: column; min-height: 0; min-width: 0;
    border-right: 1px solid var(--border); background: var(--surface);
  }
  .timeline-wrap {
    height: 36%; min-height: 170px; max-height: 340px; border-bottom: 1px solid var(--border);
    display: flex; flex-direction: column; min-width: 0;
  }
  .pane-hdr {
    padding: 7px 12px; background: var(--surface-alt); border-bottom: 1px solid var(--border-soft);
    display: flex; align-items: center; justify-content: space-between; font-size: 11px;
    font-weight: 700; color: var(--ink-2); letter-spacing: .3px; flex-shrink: 0;
  }
  .timeline-list { overflow-y: auto; flex: 1; padding: 6px 8px; display: flex; flex-direction: column; gap: 4px; }
  .empty-hint { color: var(--muted); text-align: center; padding: 28px 16px; font-size: 12px; }

  .step-row {
    border: 1px solid var(--border-soft); border-radius: 6px; padding: 6px 9px;
    display: grid; grid-template-columns: 42px 68px minmax(0, 1fr) 74px 20px;
    align-items: center; gap: 8px; cursor: pointer; background: var(--surface);
    transition: border-color .12s, background .12s;
  }
  .step-row:hover { border-color: #94a3b8; background: var(--surface-alt); }
  .step-row.selected { border-color: var(--accent); background: #eff6ff; box-shadow: inset 3px 0 0 var(--accent); }
  .step-num { font-family: var(--mono); font-weight: 700; color: var(--ink-2); font-size: 12px; }
  .badge {
    display: inline-flex; justify-content: center; align-items: center;
    padding: 2px 6px; border-radius: 4px; font-size: 10px; font-weight: 700;
    letter-spacing: .4px; text-transform: uppercase;
  }
  .badge.jev { background: #dbeafe; color: #1d4ed8; }
  .badge.l2a, .badge.llm, .badge.manager { background: #fef3c7; color: #b45309; }
  .badge.playbook, .badge.scripted_probe, .badge.probe { background: #e2e8f0; color: #334155; }
  .badge.rule { background: #f1f5f9; color: #475569; }
  .step-main { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .step-main .act { font-family: var(--mono); font-weight: 700; font-size: 11.5px; color: var(--ink); }
  .step-main .lbl { color: var(--ink-2); margin-left: 5px; font-size: 12px; }
  .step-main .ftag {
    margin-left: 6px; background: #fee2e2; color: #b91c1c; font-size: 10px;
    font-weight: 700; padding: 1px 5px; border-radius: 3px;
  }
  .step-lat { font-family: var(--mono); font-size: 11px; color: var(--muted); text-align: right; }
  .dot-ok { width: 8px; height: 8px; border-radius: 50%; background: var(--green); justify-self: center; }
  .dot-err { width: 8px; height: 8px; border-radius: 50%; background: var(--red); justify-self: center; }

  /* Deep Inspector (Bottom of Left Pane) */
  .inspector-wrap { flex: 1; min-height: 0; display: flex; flex-direction: column; overflow: hidden; }
  .inspector-scroll { flex: 1; overflow-y: auto; padding: 10px 14px 16px; display: flex; flex-direction: column; gap: 10px; }

  .summary-card {
    border: 1px solid var(--border); border-radius: 7px; padding: 10px 12px; background: var(--surface-alt);
  }
  .summary-top { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 6px; }
  .reason-box {
    background: var(--amber-bg); border: 1px solid #fcd34d; color: #78350f;
    border-radius: 5px; padding: 6px 9px; font-size: 12px; line-height: 1.45; margin-top: 6px;
  }
  .prob-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  @media (max-width: 1120px) { .prob-grid { grid-template-columns: 1fr; } }
  .prob-card { border: 1px solid var(--border-soft); border-radius: 6px; padding: 8px 10px; background: #fff; }
  .prob-card h4 { margin: 0 0 6px; font-size: 11px; text-transform: uppercase; letter-spacing: .3px; color: var(--muted); }
  .prob-row {
    display: grid; grid-template-columns: minmax(90px, 1.15fr) 1fr 48px; align-items: center;
    gap: 8px; padding: 3px 4px; border-radius: 4px; font-size: 11.5px; cursor: default;
  }
  .prob-row[data-idx] { cursor: pointer; }
  .prob-row:hover, .prob-row.is-hovered { background: #eff6ff; outline: 1px solid #93c5fd; }
  .prob-row.is-chosen { background: #fef3c7; }
  .prob-label { font-family: var(--mono); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--ink); }
  .prob-track { height: 7px; border-radius: 999px; background: #e2e8f0; overflow: hidden; }
  .prob-fill { height: 100%; border-radius: 999px; background: var(--accent); transition: width .15s; }
  .prob-row.is-chosen .prob-fill { background: var(--amber); }
  .prob-pct { font-family: var(--mono); text-align: right; color: var(--ink-2); font-size: 11px; font-weight: 600; }

  .tabs { display: flex; gap: 4px; border-bottom: 1px solid var(--border); padding: 0 12px; background: var(--surface-alt); flex-shrink: 0; }
  .tab {
    border: none; background: transparent; border-radius: 0; height: 32px; padding: 0 12px;
    font-size: 12px; font-weight: 600; color: var(--muted); border-bottom: 2px solid transparent;
  }
  .tab:hover { background: transparent; color: var(--ink); }
  .tab.active { color: var(--accent); border-bottom-color: var(--accent); }
  .prompt-pre {
    margin: 0; background: #0f172a; color: #e2e8f0; border-radius: 6px; padding: 10px 12px;
    font-family: var(--mono); font-size: 11.5px; line-height: 1.5; white-space: pre-wrap;
    word-break: break-word; overflow-x: auto; max-height: 360px; overflow-y: auto;
  }
  .sub-lbl {
    font-size: 11px; font-weight: 700; color: var(--ink-2); margin: 6px 0 4px;
    display: flex; align-items: center; justify-content: space-between;
  }
  .copy-btn { height: 22px; font-size: 10.5px; padding: 0 7px; }
  .finding-card {
    border: 1px solid #fca5a5; background: #fef2f2; border-radius: 6px; padding: 8px 10px;
    font-size: 12px; color: #7f1d1d;
  }
  .finding-card strong { color: #991b1b; }

  /* Right Pane (Sticky Phone Stage) */
  .right-pane {
    display: flex; flex-direction: column; min-height: 0; min-width: 0;
    background: #e2e8f0; overflow: hidden;
  }
  .stage-bar {
    background: var(--surface); border-bottom: 1px solid var(--border);
    padding: 7px 12px; display: flex; flex-wrap: wrap; align-items: center;
    justify-content: space-between; gap: 6px; flex-shrink: 0;
  }
  .stage-pill {
    font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px;
    display: inline-flex; align-items: center; gap: 5px;
  }
  .stage-pill.live { background: #dcfce7; color: #166534; }
  .stage-pill.freeze { background: #fef3c7; color: #92400e; }
  .toggles { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; font-size: 11.5px; color: var(--ink-2); }
  .toggles label { display: inline-flex; align-items: center; gap: 3px; cursor: pointer; user-select: none; }

  .stage-body {
    flex: 1; min-height: 0; display: flex; align-items: center; justify-content: center;
    padding: 12px; position: relative; overflow: hidden;
  }
  .phone-shell {
    position: relative; max-height: 100%; max-width: 100%; aspect-ratio: 1260 / 2720;
    height: 100%; background: #0f172a; border-radius: 18px; padding: 6px;
    box-shadow: 0 12px 28px rgba(15, 23, 42, 0.22); border: 1px solid #334155;
    display: flex; align-items: center; justify-content: center;
  }
  .phone-viewport {
    position: relative; width: 100%; height: 100%; border-radius: 12px;
    overflow: hidden; background: #1e293b; display: flex; align-items: center; justify-content: center;
  }
  .phone-viewport img { width: 100%; height: 100%; object-fit: contain; display: block; }
  .phone-empty {
    color: #94a3b8; font-size: 12px; text-align: center; padding: 20px; line-height: 1.6;
  }
  .som-svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: auto; }
  .som-box { cursor: pointer; transition: opacity .1s; }
  .som-box .box-rect { fill-opacity: 0.04; }
  .som-box.is-hovered .box-rect { fill-opacity: 0.22; stroke-width: 6 !important; }
  .som-box.is-chosen .box-rect { fill-opacity: 0.16; }
  @keyframes pulseStroke {
    0%, 100% { stroke-opacity: 1; }
    50% { stroke-opacity: 0.35; }
  }
  .som-chosen-ring { animation: pulseStroke 1.1s ease-in-out infinite; }

  .som-tooltip {
    position: fixed; z-index: 99; pointer-events: none; display: none;
    background: rgba(15, 23, 42, 0.94); color: #f8fafc; padding: 5px 9px; border-radius: 5px;
    font-size: 11px; font-family: var(--mono); max-width: 280px; box-shadow: 0 4px 14px rgba(0,0,0,.3);
  }
  .callout-chip {
    position: absolute; left: 10px; right: 10px; bottom: 10px;
    background: rgba(15, 23, 42, 0.88); color: #f8fafc; border: 1px solid rgba(255,255,255,.16);
    border-radius: 7px; padding: 6px 9px; font-size: 11px; line-height: 1.35;
    pointer-events: none; display: none; backdrop-filter: blur(4px);
  }
  .callout-chip.show { display: block; }
  .legend-bar {
    background: var(--surface); border-top: 1px solid var(--border);
    padding: 5px 12px; display: flex; flex-wrap: wrap; align-items: center; gap: 12px;
    font-size: 11px; color: var(--muted); flex-shrink: 0;
  }
  .lg { display: inline-flex; align-items: center; gap: 4px; }
  .lg i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; }
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <span class="brand-dot"></span>
      <h1>HarmonyMobileJev · Live Inspector &amp; SoM Workbench<small>左轨迹提示词 · 右实时画面与 Set-of-Mark</small></h1>
    </div>
    <span id="statusPill" class="status-pill">IDLE</span>
  </header>

  <div class="toolbar">
    <div class="field">
      <label>模式</label>
      <select id="modeSel">
        <option value="audit">audit 安全触发</option>
        <option value="goal">goal 自然语言</option>
      </select>
    </div>
    <div class="field">
      <label>驱动</label>
      <select id="driverSel">
        <option value="hmdriver2">hmdriver2</option>
        <option value="hdc">hdc</option>
        <option value="auto">auto</option>
        <option value="mock">mock 演示</option>
      </select>
    </div>
    <div class="field">
      <label>设备</label>
      <select id="deviceSel"><option value="">自动检测</option></select>
      <button id="refreshDevBtn" type="button" title="刷新设备列表">↻</button>
    </div>
    <div class="field">
      <label id="targetLbl">包名</label>
      <input id="bundleInput" class="w-bundle" type="text" list="appList" value="com.gaosheng.mall" placeholder="com.gaosheng.mall" />
      <datalist id="appList"></datalist>
    </div>
    <div class="field" id="goalField" style="display:none;">
      <label>目标</label>
      <input id="goalInput" class="w-focus" type="text" placeholder="打开设置并查看 WLAN" />
    </div>
    <div class="field" id="scenarioField">
      <label>场景</label>
      <select id="scenarioSel">
        <option value="enforce-grant">enforce-grant</option>
        <option value="clipboard-leak">clipboard-leak</option>
        <option value="contact-leak">contact-leak</option>
        <option value="fake-ability">fake-ability</option>
        <option value="cookie-leak">cookie-leak</option>
        <option value="general">general</option>
      </select>
    </div>
    <div class="field">
      <label>大脑</label>
      <select id="brainSel">
        <option value="hybrid">hybrid</option>
        <option value="jev">jev</option>
        <option value="llm">llm</option>
      </select>
    </div>
    <div class="field" id="focusField">
      <label>焦点</label>
      <input id="focusInput" class="w-focus" type="text" placeholder="可选：--focus 关键词" />
    </div>
    <div class="field"><label>步数</label><input id="stepsInput" class="w-num" type="number" min="1" max="200" value="30" /></div>
    <div class="field"><label>预算s</label><input id="budgetInput" class="w-num" type="number" min="0" max="600" value="90" /></div>
    <button id="startBtn" class="primary" type="button">▶ 启动运行</button>
    <button id="stopBtn" class="danger" type="button" disabled>■ 停止</button>
    <span class="sep"></span>
    <div class="field">
      <label>回放</label>
      <select id="traceSel" class="w-trace"><option value="">-- 当前实时 / 选择历史轨迹 --</option></select>
      <button id="refreshTracesBtn" type="button" title="刷新历史轨迹">↻</button>
    </div>
  </div>

  <div id="promptBar" class="prompt-bar">
    <div class="prompt-meta">
      <span>任务提示词</span>
      <span id="promptBadge" class="badge rule">默认</span>
    </div>
    <div class="prompt-editor">
      <textarea id="scenarioPromptInput" rows="2" placeholder="根据当前场景自由输入/修改提示词（点「启动运行」立即生效；点「保存默认」持久化到配置）"></textarea>
      <div id="promptDesc" class="prompt-desc"></div>
    </div>
    <div class="prompt-actions">
      <button id="savePromptBtn" type="button" title="保存为该场景的默认提示词">💾 保存默认</button>
      <button id="resetPromptBtn" type="button" title="恢复该场景的内置默认提示词">↺ 恢复默认</button>
      <span id="promptSaveMsg" class="prompt-msg"></span>
    </div>
  </div>

  <div class="kpi-bar">
    <div class="kpi"><span class="k">步数</span><span id="kpiSteps" class="v">0</span></div>
    <div class="kpi"><span class="k">Jev 命中率</span><span id="kpiJevHit" class="v accent">-</span></div>
    <div class="kpi"><span class="k">LLM 调用</span><span id="kpiLlmCalls" class="v">0</span></div>
    <div class="kpi"><span class="k">平均决策耗时</span><span id="kpiAvgMs" class="v">-</span></div>
    <div class="kpi"><span class="k">Token (Jev / LLM)</span><span id="kpiTokens" class="v">0 / 0</span></div>
    <div class="kpi"><span class="k">安全发现</span><span id="kpiFindings" class="v warn">0</span></div>
    <div class="kpi"><span class="k">轨迹</span><span id="kpiTrace" class="v" style="font-weight:500;color:#475569;">-</span></div>
  </div>
  <div id="errBanner" class="banner-err"></div>

  <div class="workspace">
    <section class="left-pane">
      <div class="timeline-wrap">
        <div class="pane-hdr">
          <span>步骤轨迹 Timeline（↑ / ↓ 切换步骤）</span>
          <span id="timelineCount" style="color:#64748b;font-weight:500;">0 步</span>
        </div>
        <div id="timelineList" class="timeline-list">
          <div class="empty-hint">点击上方「▶ 启动运行」实时观察，或选择「回放」下拉查看历史轨迹。</div>
        </div>
      </div>

      <div class="inspector-wrap">
        <div class="tabs">
          <button class="tab active" data-tab="overview" type="button">决策概率</button>
          <button class="tab" data-tab="jev" type="button">Jev 提示词</button>
          <button class="tab" data-tab="llm" type="button">LLM 提示词</button>
          <button class="tab" data-tab="dump" type="button">Screen Dump</button>
          <button class="tab" data-tab="findings" type="button">Findings (<span id="tabFindCount">0</span>)</button>
        </div>
        <div id="inspectorBody" class="inspector-scroll">
          <div class="empty-hint">选中左侧任意步骤，查看 Jev / LLM 完整提示词、候选概率分布、推理依据与屏幕 DOM。</div>
        </div>
      </div>
    </section>

    <section class="right-pane">
      <div class="stage-bar">
        <div style="display:flex;align-items:center;gap:8px;">
          <span id="stagePill" class="stage-pill live">● LIVE</span>
          <button id="backLiveBtn" type="button" style="height:24px;font-size:11px;display:none;">回到实时</button>
        </div>
        <div class="toggles">
          <label><input id="chkPreview" type="checkbox" checked /> 实时预览</label>
          <label><input id="chkSom" type="checkbox" checked /> SoM 标注</label>
          <label><input id="chkDecision" type="checkbox" checked /> 决策高亮</label>
          <label><input id="chkBackendSom" type="checkbox" /> 后端 VLM 图</label>
        </div>
      </div>

      <div class="stage-body">
        <div id="phoneShell" class="phone-shell">
          <div id="phoneViewport" class="phone-viewport">
            <img id="phoneImg" alt="HarmonyOS Live Screen" style="display:none;" />
            <div id="phoneEmpty" class="phone-empty">等待设备画面…<br />空闲时开启「实时预览」自动抓帧，或启动运行查看精确同步 SoM。</div>
            <svg id="somSvg" class="som-svg" viewBox="0 0 1260 2720" preserveAspectRatio="xMidYMid meet"></svg>
            <div id="calloutChip" class="callout-chip"></div>
          </div>
        </div>
      </div>

      <div class="legend-bar">
        <span class="lg"><i style="background:#16a34a;"></i>输入框 editable</span>
        <span class="lg"><i style="background:#dc2626;"></i>可点击 clickable</span>
        <span class="lg"><i style="background:#2563eb;"></i>关键文本 text</span>
        <span class="lg"><i style="background:#d97706;"></i>本步选中 / tap_xy 准星</span>
        <span id="screenMeta" style="margin-left:auto;font-family:var(--mono);font-size:10.5px;">-</span>
      </div>
    </section>
  </div>
</div>
<div id="somTooltip" class="som-tooltip"></div>
"""
