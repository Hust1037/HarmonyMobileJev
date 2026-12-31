"""HTML head/CSS and body fragments for the local Web setup dashboard."""

SETUP_PAGE_HEAD = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>HarmonyMobileJev · CLI 配置中心</title>
  <style>
    :root {
      --bg: #090e1a;
      --surface: #111827;
      --surface-2: #172033;
      --border: #243047;
      --border-active: #38bdf8;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-2: #34d399;
      --warn: #fbbf24;
      --danger: #f87171;
      --radius: 14px;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", sans-serif;
      background: radial-gradient(circle at top right, #132240 0%, var(--bg) 50%);
      color: var(--text);
      min-height: 100vh;
      padding-bottom: 108px;
    }
    .container { max-width: 1040px; margin: 0 auto; padding: 28px 20px; }
    .header {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 16px; margin-bottom: 24px; padding-bottom: 20px; border-bottom: 1px solid var(--border);
    }
    .brand { display: flex; align-items: center; gap: 14px; }
    .logo {
      width: 44px; height: 44px; border-radius: 12px;
      background: linear-gradient(135deg, #0ea5e9, #10b981);
      display: grid; place-items: center; font-size: 22px; font-weight: 700; color: #04131d;
      box-shadow: 0 8px 24px rgba(14, 165, 233, 0.3);
    }
    .brand h1 { margin: 0; font-size: 20px; letter-spacing: 0.2px; }
    .brand p { margin: 4px 0 0; font-size: 13px; color: var(--muted); }
    .pill-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    .pill {
      display: inline-flex; align-items: center; gap: 6px; padding: 6px 12px;
      border-radius: 999px; background: var(--surface); border: 1px solid var(--border);
      font-size: 12px; color: var(--muted);
    }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); }
    .dot.ok { background: var(--accent-2); box-shadow: 0 0 8px var(--accent-2); }
    .dot.warn { background: var(--warn); }

    .section {
      background: rgba(17, 24, 39, 0.88);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 20px 22px;
      margin-bottom: 18px;
      transition: border-color 0.2s, opacity 0.2s;
    }
    .section.dimmed { opacity: 0.56; }
    .section-head {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 10px; margin-bottom: 14px;
    }
    .section-title { display: flex; align-items: center; gap: 10px; font-size: 16px; font-weight: 600; }
    .tag {
      font-size: 11px; padding: 2px 9px; border-radius: 999px; font-weight: 600;
      background: rgba(56, 189, 248, 0.14); color: var(--accent); border: 1px solid rgba(56, 189, 248, 0.3);
    }
    .tag.required { background: rgba(52, 211, 153, 0.14); color: var(--accent-2); border-color: rgba(52, 211, 153, 0.35); }
    .tag.optional { background: rgba(148, 163, 184, 0.12); color: var(--muted); border-color: var(--border); }

    .mode-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
    @media (max-width: 780px) { .mode-grid { grid-template-columns: 1fr; } }
    .mode-card {
      position: relative; text-align: left; cursor: pointer;
      background: var(--surface-2); border: 1.5px solid var(--border);
      border-radius: 12px; padding: 16px; color: var(--text);
      transition: all 0.18s ease;
    }
    .mode-card:hover { border-color: #475d85; transform: translateY(-1px); }
    .mode-card.active {
      border-color: var(--border-active);
      background: linear-gradient(180deg, rgba(56, 189, 248, 0.12), rgba(17, 24, 39, 0.95));
      box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.25), 0 10px 24px rgba(0, 0, 0, 0.28);
    }
    .mode-card .mode-top { display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px; }
    .mode-card .mode-name { font-size: 15px; font-weight: 600; }
    .mode-card .mode-desc { font-size: 12.5px; color: var(--muted); line-height: 1.55; }

    .slider-box {
      margin-top: 14px; padding: 12px 14px; border-radius: 10px;
      background: var(--surface-2); border: 1px solid var(--border);
      display: flex; flex-wrap: wrap; align-items: center; gap: 14px;
    }
    .slider-box input[type="range"] { flex: 1; min-width: 180px; accent-color: var(--accent); }
    .slider-val { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 14px; font-weight: 700; color: var(--accent); }

    .chips { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
    .chip {
      cursor: pointer; font-size: 12px; padding: 6px 12px; border-radius: 8px;
      background: var(--surface-2); border: 1px solid var(--border); color: var(--text);
      transition: all 0.15s;
    }
    .chip:hover { border-color: var(--accent); color: var(--accent); }
    .chip.selected { background: rgba(56, 189, 248, 0.16); border-color: var(--accent); color: var(--accent); }
    .chip .badge-dot {
      display: inline-block; width: 6px; height: 6px; border-radius: 50%;
      background: var(--accent-2); margin-left: 6px; vertical-align: middle;
    }

    .grid-2 { display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; }
    @media (max-width: 720px) { .grid-2 { grid-template-columns: 1fr; } }
    .field { display: flex; flex-direction: column; gap: 6px; }
    .field.full { grid-column: 1 / -1; }
    .field label { font-size: 12.5px; color: var(--muted); display: flex; justify-content: space-between; }
    .input-wrap { position: relative; display: flex; align-items: center; }
    input[type="text"], input[type="password"], input[type="number"], select, textarea {
      width: 100%; padding: 10px 12px; border-radius: 9px;
      border: 1px solid var(--border); background: #0c1324; color: var(--text);
      font-size: 13.5px; outline: none; transition: border-color 0.15s;
    }
    textarea {
      min-height: 92px; line-height: 1.55; resize: vertical; font-family: inherit;
    }
    input:focus, select:focus, textarea:focus { border-color: var(--accent); }
    .eye-btn {
      position: absolute; right: 8px; background: transparent; border: none;
      color: var(--muted); cursor: pointer; font-size: 12px; padding: 4px 6px;
    }
    .eye-btn:hover { color: var(--text); }

    .btn {
      cursor: pointer; border-radius: 9px; font-size: 13px; font-weight: 600;
      padding: 8px 14px; border: 1px solid var(--border); background: var(--surface-2);
      color: var(--text); display: inline-flex; align-items: center; gap: 6px;
      transition: all 0.15s;
    }
    .btn:hover { border-color: var(--accent); color: var(--accent); }
    .btn:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn-primary {
      background: linear-gradient(135deg, #0ea5e9, #10b981); border: none; color: #04131d;
      padding: 10px 22px; font-size: 14px;
    }
    .btn-primary:hover { filter: brightness(1.08); color: #04131d; }

    .probe-msg {
      margin-top: 10px; font-size: 12.5px; padding: 9px 12px; border-radius: 8px;
      display: none; line-height: 1.45;
    }
    .probe-msg.show { display: block; }
    .probe-msg.ok { background: rgba(52, 211, 153, 0.12); border: 1px solid rgba(52, 211, 153, 0.35); color: #a7f3d0; }
    .probe-msg.err { background: rgba(248, 113, 113, 0.12); border: 1px solid rgba(248, 113, 113, 0.35); color: #fecaca; }

    .switch-row {
      display: flex; align-items: center; justify-content: space-between; gap: 12px;
      padding: 10px 12px; border-radius: 9px; background: #0c1324; border: 1px solid var(--border);
    }

    .footer {
      position: fixed; left: 0; right: 0; bottom: 0;
      background: rgba(9, 14, 26, 0.94); backdrop-filter: blur(12px);
      border-top: 1px solid var(--border); padding: 14px 20px; z-index: 20;
    }
    .footer-inner {
      max-width: 1040px; margin: 0 auto; display: flex; flex-wrap: wrap;
      align-items: center; justify-content: space-between; gap: 12px;
    }
    .cmd-box {
      flex: 1; min-width: 260px; display: flex; align-items: center; gap: 8px;
      background: var(--surface); border: 1px solid var(--border); border-radius: 9px;
      padding: 8px 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: #bae6fd;
      overflow-x: auto; white-space: nowrap;
    }
    .toast {
      position: fixed; top: 18px; right: 20px; z-index: 50;
      padding: 11px 16px; border-radius: 10px; font-size: 13px; font-weight: 600;
      background: #064e3b; color: #d1fae5; border: 1px solid #10b981;
      box-shadow: 0 10px 30px rgba(0,0,0,0.4); display: none;
    }
    .toast.err { background: #7f1d1d; color: #fee2e2; border-color: #f87171; }
  </style>
</head>
"""

SETUP_PAGE_BODY = r"""<body>
  <div id="toast" class="toast"></div>
  <div class="container">
    <header class="header">
      <div class="brand">
        <div class="logo">⚡</div>
        <div>
          <h1>HarmonyMobileJev 配置中心</h1>
          <p>快速配置决策模式（纯 Jev / 纯 LLM / Hybrid）、API 凭据与鸿蒙设备，实时写入 <code>~/.hmjev/config.json</code></p>
        </div>
      </div>
      <div class="pill-row">
        <span class="pill" id="pill-config"><span class="dot"></span> 加载中...</span>
        <span class="pill" id="pill-devices"><span class="dot"></span> 检测设备中...</span>
      </div>
    </header>

    <!-- 1. Brain Mode Selector -->
    <section class="section">
      <div class="section-head">
        <div class="section-title">1. 选择运行模式 (Brain Mode)</div>
        <span class="tag">随时可通过 CLI --brain 临时覆盖</span>
      </div>
      <div class="mode-grid" id="mode-grid">
        <button type="button" class="mode-card" data-mode="hybrid" onclick="selectMode('hybrid')">
          <div class="mode-top">
            <span class="mode-name">🚀 Hybrid 混合模式</span>
            <span class="tag required">推荐</span>
          </div>
          <div class="mode-desc">Jev 极速直行 + LLM 智能接管（支持租约连续执行、跨步工作记忆、按需视觉兜底与双向故障降级）。</div>
        </button>
        <button type="button" class="mode-card" data-mode="jev" onclick="selectMode('jev')">
          <div class="mode-top">
            <span class="mode-name">⚡ 纯 Jev 模式</span>
            <span class="tag">System One</span>
          </div>
          <div class="mode-desc">全程只调用 TypeSafe Jev 决策模型，百毫秒级速度与极低成本，适合高频固定流程与快速遍历。</div>
        </button>
        <button type="button" class="mode-card" data-mode="llm" onclick="selectMode('llm')">
          <div class="mode-top">
            <span class="mode-name">🧠 纯 LLM 模式</span>
            <span class="tag">System Two</span>
          </div>
          <div class="mode-desc">全程由传统大模型 / VLM 规划决策，无需配置 Jev API，支持自动读取 ~/.claude/settings.json。</div>
        </button>
      </div>

      <div class="slider-box" id="hybrid-conf-box">
        <div>
          <div style="font-size:13px;font-weight:600;">Hybrid 切换置信度阈值 (<code>hybrid_conf</code>)</div>
          <div style="font-size:12px;color:var(--muted);">Jev 置信度低于该值时自动切给 LLM；越低越省 LLM，推荐 0.35</div>
        </div>
        <input type="range" id="hybrid_conf" min="0.10" max="0.85" step="0.05" value="0.35" oninput="syncSlider()" />
        <span class="slider-val" id="hybrid_conf_val">0.35</span>
      </div>
    </section>

    <!-- 2. Jev API Card -->
    <section class="section" id="sec-jev">
      <div class="section-head">
        <div class="section-title">
          2. Jev API 配置 (System One)
          <span class="tag required" id="tag-jev">当前模式需要</span>
        </div>
        <button type="button" class="btn" id="btn-test-jev" onclick="testJev()">⚡ 测试 Jev 连通性</button>
      </div>
      <div class="chips" id="jev-presets"></div>
      <div class="grid-2">
        <div class="field">
          <label>Jev SystemOne URL</label>
          <input type="text" id="jev_base_url" placeholder="https://jev.bocha.cn/v1/systemone" oninput="refreshCmd()" />
        </div>
        <div class="field">
          <label>Jev Model 名称</label>
          <input type="text" id="jev_model" placeholder="bocha-jev-v1" oninput="refreshCmd()" />
        </div>
        <div class="field full">
          <label>
            <span>TYPESAFE_API_KEY</span>
            <span id="jev-key-status" style="color:var(--accent-2);"></span>
          </label>
          <div class="input-wrap">
            <input type="password" id="typesafe_api_key" placeholder="留空将保留已保存的 Key（本地服务可不填）" autocomplete="off" />
            <button type="button" class="eye-btn" onclick="toggleSecret('typesafe_api_key', this)">显示</button>
          </div>
        </div>
      </div>
      <div class="probe-msg" id="probe-jev"></div>
    </section>

    <!-- 3. LLM API Card -->
    <section class="section" id="sec-llm">
      <div class="section-head">
        <div class="section-title">
          3. LLM API 配置 (System Two)
          <span class="tag required" id="tag-llm">当前模式需要</span>
        </div>
        <button type="button" class="btn" id="btn-test-llm" onclick="testLlm()">🧠 测试 LLM 连通性</button>
      </div>
      <div class="chips" id="llm-presets"></div>
      <div class="grid-2">
        <div class="field">
          <label>协议类型 (Provider)</label>
          <select id="llm_provider">
            <option value="anthropic">Anthropic Messages 兼容 (Claude / MiniMax)</option>
            <option value="openai">OpenAI Chat 兼容 (OpenAI / DeepSeek / vLLM)</option>
          </select>
        </div>
        <div class="field">
          <label>LLM Model 名称</label>
          <input type="text" id="llm_model" placeholder="MiniMax-M4 / gpt-4o-mini / claude-3-5-sonnet-latest" />
        </div>
        <div class="field full">
          <label>LLM Base URL</label>
          <input type="text" id="llm_base_url" placeholder="https://api.minimaxi.com/anthropic 或 https://api.openai.com/v1" />
        </div>
        <div class="field full">
          <label>
            <span>LLM API Key</span>
            <span id="llm-key-status" style="color:var(--accent-2);"></span>
          </label>
          <div class="input-wrap">
            <input type="password" id="llm_api_key" placeholder="留空将保留已保存 Key 或自动复用 ~/.claude/settings.json" autocomplete="off" />
            <button type="button" class="eye-btn" onclick="toggleSecret('llm_api_key', this)">显示</button>
          </div>
        </div>
      </div>
      <div class="probe-msg" id="probe-llm"></div>
    </section>

    <!-- 4. Device & Runtime Defaults -->
    <section class="section">
      <div class="section-head">
        <div class="section-title">4. 鸿蒙设备与运行默认项</div>
        <button type="button" class="btn" onclick="refreshDevices()">🔄 刷新在线设备</button>
      </div>
      <div class="grid-2">
        <div class="field">
          <label>底层驱动 (Driver)</label>
          <select id="driver">
            <option value="auto">auto (优先 hmdriver2 常驻守护，自动降级 hdc · 推荐)</option>
            <option value="hmdriver2">hmdriver2 (强制高速守护进程)</option>
            <option value="hdc">hdc (零依赖命令行)</option>
          </select>
        </div>
        <div class="field">
          <label>默认设备 SN (留空自动选择)</label>
          <input type="text" id="serial" list="device-list" placeholder="自动选择首台在线设备" />
          <datalist id="device-list"></datalist>
        </div>
        <div class="field">
          <label>默认最大步数 (max_steps)</label>
          <input type="number" id="max_steps" min="1" max="100" value="15" oninput="refreshCmd()" />
        </div>
        <div class="field">
          <label>默认每步截图视觉 (--vision)</label>
          <div class="switch-row">
            <span style="font-size:12.5px;color:var(--muted);">默认关闭更快；遇 WebView 盲区会自动按需抓图</span>
            <input type="checkbox" id="vision" style="width:18px;height:18px;accent-color:var(--accent);" />
          </div>
        </div>
      </div>
    </section>

    <!-- 5. Per-Scenario Audit Prompts -->
    <section class="section" id="sec-audit-prompts">
      <div class="section-head">
        <div class="section-title">
          5. 安全审计提示词配置 (按任务类型)
          <span class="tag optional" id="scenario-status-tag">默认模板</span>
        </div>
        <button type="button" class="btn" onclick="resetActiveScenarioPrompt()">↺ 恢复默认</button>
      </div>
      <div class="chips" id="scenario-tabs"></div>
      <div class="field full">
        <label>
          <span id="scenario-desc">选择任务类型以编辑对应的审计焦点与交互提示词</span>
        </label>
        <textarea id="scenario_prompt_input" oninput="onScenarioPromptInput()" placeholder="输入该任务类型的审计焦点与交互指导提示词..."></textarea>
      </div>
      <div class="field full" style="margin-top:12px;">
        <label>全局附加焦点关键词（可选，追加到所有审计任务后，对应 <code>--focus</code> / <code>HMJEV_AUDIT_FOCUS</code>）</label>
        <input type="text" id="audit_focus" placeholder="可选：所有审计任务都会追加的额外焦点关键词（对应 --focus / HMJEV_AUDIT_FOCUS）" />
      </div>
      <div style="margin-top:12px;font-size:12px;color:var(--muted);">
        审计命令预览：<code id="audit-sample-cmd" style="color:#bae6fd;">hmjev audit &lt;bundle_name&gt; --scenario general --brain hybrid</code>
      </div>
    </section>
  </div>

  <div class="footer">
    <div class="footer-inner">
      <div class="cmd-box">
        <span style="color:var(--muted);">$</span>
        <span id="sample-cmd">hmjev run "打开设置并查看当前 WLAN 和电量"</span>
      </div>
      <button type="button" class="btn" onclick="copyCmd()">📋 复制命令</button>
      <button type="button" class="btn btn-primary" id="btn-save" onclick="saveConfig()">💾 保存配置</button>
    </div>
  </div>
"""
