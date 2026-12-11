"""Zero-dependency local Web setup dashboard (`hmjev ui` / `hmjev setup --web`).

Binds strictly to `127.0.0.1` so credentials never leave localhost, serves a modern
single-page configuration UI for Brain Mode (Hybrid / Pure Jev / Pure LLM), Jev API,
LLM API, and HarmonyOS devices, and persists directly to `~/.hmjev/config.json`.
"""

from __future__ import annotations

import json
import socket
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .setup_service import (
    apply_and_save_setup,
    get_setup_snapshot,
    list_online_devices,
    probe_jev_connection,
    probe_llm_connection,
)

SETUP_DASHBOARD_HTML = r"""<!DOCTYPE html>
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

    .grid-2 { display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; }
    @media (max-width: 720px) { .grid-2 { grid-template-columns: 1fr; } }
    .field { display: flex; flex-direction: column; gap: 6px; }
    .field.full { grid-column: 1 / -1; }
    .field label { font-size: 12.5px; color: var(--muted); display: flex; justify-content: space-between; }
    .input-wrap { position: relative; display: flex; align-items: center; }
    input[type="text"], input[type="password"], input[type="number"], select {
      width: 100%; padding: 10px 12px; border-radius: 9px;
      border: 1px solid var(--border); background: #0c1324; color: var(--text);
      font-size: 13.5px; outline: none; transition: border-color 0.15s;
    }
    input:focus, select:focus { border-color: var(--accent); }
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
<body>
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

  <script>
    let STATE = null;
    let ACTIVE_MODE = 'hybrid';

    function toast(msg, isErr = false) {
      const el = document.getElementById('toast');
      el.textContent = msg;
      el.className = 'toast' + (isErr ? ' err' : '');
      el.style.display = 'block';
      clearTimeout(window._toastTimer);
      window._toastTimer = setTimeout(() => { el.style.display = 'none'; }, 3200);
    }

    function toggleSecret(id, btn) {
      const inp = document.getElementById(id);
      if (inp.type === 'password') { inp.type = 'text'; btn.textContent = '隐藏'; }
      else { inp.type = 'password'; btn.textContent = '显示'; }
    }

    function selectMode(mode) {
      ACTIVE_MODE = mode;
      document.querySelectorAll('.mode-card').forEach(c => {
        c.classList.toggle('active', c.dataset.mode === mode);
      });
      document.getElementById('hybrid-conf-box').style.display = mode === 'hybrid' ? 'flex' : 'none';

      const needJev = mode === 'hybrid' || mode === 'jev';
      const needLlm = mode === 'hybrid' || mode === 'llm';

      document.getElementById('sec-jev').classList.toggle('dimmed', !needJev);
      document.getElementById('tag-jev').textContent = needJev ? '当前模式需要' : '当前模式可选';
      document.getElementById('tag-jev').className = 'tag ' + (needJev ? 'required' : 'optional');

      document.getElementById('sec-llm').classList.toggle('dimmed', !needLlm);
      document.getElementById('tag-llm').textContent = needLlm ? '当前模式需要' : '当前模式可选';
      document.getElementById('tag-llm').className = 'tag ' + (needLlm ? 'required' : 'optional');
      refreshCmd();
    }

    function syncSlider() {
      const v = parseFloat(document.getElementById('hybrid_conf').value).toFixed(2);
      document.getElementById('hybrid_conf_val').textContent = v;
    }

    function refreshCmd() {
      const steps = parseInt(document.getElementById('max_steps').value || '15', 10);
      const stepsPart = steps !== 15 ? ` --steps ${steps}` : '';
      document.getElementById('sample-cmd').textContent =
        `hmjev run "打开设置并查看当前 WLAN 和电量" --brain ${ACTIVE_MODE}${stepsPart}`;
    }

    function renderPresets() {
      const jBox = document.getElementById('jev-presets');
      jBox.innerHTML = '';
      STATE.presets.jev.forEach(p => {
        const b = document.createElement('button');
        b.type = 'button'; b.className = 'chip'; b.textContent = p.label;
        b.onclick = () => {
          if (p.base_url) document.getElementById('jev_base_url').value = p.base_url;
          if (p.model) document.getElementById('jev_model').value = p.model;
          toast(`已应用 Jev 预设：${p.label}`);
        };
        jBox.appendChild(b);
      });

      const lBox = document.getElementById('llm-presets');
      lBox.innerHTML = '';
      STATE.presets.llm.forEach(p => {
        const b = document.createElement('button');
        b.type = 'button'; b.className = 'chip'; b.textContent = p.label;
        b.onclick = () => {
          if (p.id === 'claude_local') {
            document.getElementById('llm_provider').value = 'anthropic';
            document.getElementById('llm_base_url').value = STATE.claude_base_url || '';
            document.getElementById('llm_model').value = STATE.claude_model || '';
            document.getElementById('llm_api_key').value = '';
            toast(STATE.claude_detected ? '已载入 ~/.claude/settings.json 配置' : '未检测到本地 Claude 配置，请手动填写', !STATE.claude_detected);
            return;
          }
          if (p.provider) document.getElementById('llm_provider').value = p.provider;
          if (p.base_url) document.getElementById('llm_base_url').value = p.base_url;
          if (p.model) document.getElementById('llm_model').value = p.model;
          toast(`已应用 LLM 预设：${p.label}`);
        };
        lBox.appendChild(b);
      });
    }

    function hydrateForm(snap) {
      STATE = snap;
      const s = snap.settings;
      document.getElementById('pill-config').innerHTML =
        `<span class="dot ${snap.config_exists ? 'ok' : 'warn'}"></span> ${snap.config_path}`;

      selectMode(['hybrid', 'jev', 'llm'].includes(s.brain) ? s.brain : 'hybrid');
      document.getElementById('hybrid_conf').value = s.hybrid_conf;
      syncSlider();

      document.getElementById('jev_base_url').value = s.jev_base_url || '';
      document.getElementById('jev_model').value = s.jev_model || '';
      document.getElementById('jev-key-status').textContent = s.has_jev_key ? `已配置: ${s.jev_key_masked}` : '未配置';

      document.getElementById('llm_provider').value = s.llm_provider || 'openai';
      document.getElementById('llm_base_url').value = s.llm_base_url || '';
      document.getElementById('llm_model').value = s.llm_model || '';
      document.getElementById('llm-key-status').textContent = s.has_llm_key
        ? (s.llm_from_claude ? `自动复用 Claude: ${s.llm_key_masked}` : `已配置: ${s.llm_key_masked}`)
        : '未配置';

      document.getElementById('driver').value = s.driver || 'auto';
      document.getElementById('serial').value = s.serial || '';
      document.getElementById('max_steps').value = s.max_steps || 15;
      document.getElementById('vision').checked = !!s.vision;
      renderPresets();
      refreshCmd();
    }

    async function refreshDevices() {
      const res = await fetch('/api/devices');
      const d = await res.json();
      const pill = document.getElementById('pill-devices');
      const list = document.getElementById('device-list');
      list.innerHTML = '';
      const devs = d.devices || [];
      devs.forEach(sn => {
        const opt = document.createElement('option');
        opt.value = sn; list.appendChild(opt);
      });
      pill.innerHTML = devs.length
        ? `<span class="dot ok"></span> 已连接 ${devs.length} 台鸿蒙设备 (${devs[0]})`
        : `<span class="dot warn"></span> 未检测到在线设备（可用 --mock）`;
    }

    function collectPayload() {
      return {
        brain: ACTIVE_MODE,
        hybrid_conf: parseFloat(document.getElementById('hybrid_conf').value),
        jev_base_url: document.getElementById('jev_base_url').value.trim(),
        jev_model: document.getElementById('jev_model').value.trim(),
        typesafe_api_key: document.getElementById('typesafe_api_key').value.trim(),
        llm_provider: document.getElementById('llm_provider').value,
        llm_base_url: document.getElementById('llm_base_url').value.trim(),
        llm_model: document.getElementById('llm_model').value.trim(),
        llm_api_key: document.getElementById('llm_api_key').value.trim(),
        driver: document.getElementById('driver').value,
        serial: document.getElementById('serial').value.trim(),
        max_steps: parseInt(document.getElementById('max_steps').value || '15', 10),
        vision: document.getElementById('vision').checked,
      };
    }

    async function saveConfig() {
      const btn = document.getElementById('btn-save');
      btn.disabled = true; btn.textContent = '保存中...';
      try {
        const res = await fetch('/api/save', {
          method: 'POST', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify(collectPayload()),
        });
        const data = await res.json();
        if (!res.ok || !data.ok) throw new Error(data.error || '保存失败');
        document.getElementById('typesafe_api_key').value = '';
        document.getElementById('llm_api_key').value = '';
        hydrateForm(data.snapshot);
        toast(`✅ 已保存到 ${data.saved_path}`);
      } catch (e) {
        toast(`❌ ${e.message}`, true);
      } finally {
        btn.disabled = false; btn.textContent = '💾 保存配置';
      }
    }

    function showProbe(elId, ok, msg) {
      const el = document.getElementById(elId);
      el.className = 'probe-msg show ' + (ok ? 'ok' : 'err');
      el.textContent = (ok ? '🟢 ' : '🔴 ') + msg;
    }

    async function testJev() {
      const btn = document.getElementById('btn-test-jev');
      btn.disabled = true; btn.textContent = '⏳ 测试中...';
      try {
        const res = await fetch('/api/test-jev', {
          method: 'POST', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            base_url: document.getElementById('jev_base_url').value.trim(),
            model: document.getElementById('jev_model').value.trim(),
            api_key: document.getElementById('typesafe_api_key').value.trim(),
          }),
        });
        const d = await res.json();
        showProbe('probe-jev', d.ok, d.message);
      } catch (e) {
        showProbe('probe-jev', false, e.message);
      } finally {
        btn.disabled = false; btn.textContent = '⚡ 测试 Jev 连通性';
      }
    }

    async function testLlm() {
      const btn = document.getElementById('btn-test-llm');
      btn.disabled = true; btn.textContent = '⏳ 测试中...';
      try {
        const res = await fetch('/api/test-llm', {
          method: 'POST', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            provider: document.getElementById('llm_provider').value,
            base_url: document.getElementById('llm_base_url').value.trim(),
            model: document.getElementById('llm_model').value.trim(),
            api_key: document.getElementById('llm_api_key').value.trim(),
          }),
        });
        const d = await res.json();
        showProbe('probe-llm', d.ok, d.message);
      } catch (e) {
        showProbe('probe-llm', false, e.message);
      } finally {
        btn.disabled = false; btn.textContent = '🧠 测试 LLM 连通性';
      }
    }

    async function copyCmd() {
      const txt = document.getElementById('sample-cmd').textContent;
      try {
        await navigator.clipboard.writeText(txt);
        toast('📋 已复制到剪贴板');
      } catch {
        toast('请手动选中命令复制', true);
      }
    }

    (async function init() {
      const res = await fetch('/api/state');
      const data = await res.json();
      hydrateForm(data);
      refreshDevices();
    })();
  </script>
</body>
</html>
"""


def _pick_free_port(host: str, preferred_port: int) -> int:
    for port in (preferred_port, *range(preferred_port + 1, preferred_port + 20), 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    return 0


def dispatch_setup_request(
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    *,
    config_path: Path | None = None,
) -> tuple[int, str, bytes]:
    """Transport-agnostic HTTP router for the local setup dashboard (socket-free & testable)."""
    m = method.upper()
    if m == "GET":
        if path in {"/", "/index.html"}:
            return HTTPStatus.OK, "text/html; charset=utf-8", SETUP_DASHBOARD_HTML.encode("utf-8")
        if path == "/api/state":
            data = json.dumps(get_setup_snapshot(config_path), ensure_ascii=False).encode("utf-8")
            return HTTPStatus.OK, "application/json; charset=utf-8", data
        if path == "/api/devices":
            data = json.dumps(list_online_devices(), ensure_ascii=False).encode("utf-8")
            return HTTPStatus.OK, "application/json; charset=utf-8", data
        err = json.dumps({"ok": False, "error": "Not found"}, ensure_ascii=False).encode("utf-8")
        return HTTPStatus.NOT_FOUND, "application/json; charset=utf-8", err

    if m == "POST":
        payload = body or {}
        try:
            if path == "/api/save":
                res = apply_and_save_setup(payload, config_path=config_path)
                return HTTPStatus.OK, "application/json; charset=utf-8", json.dumps(res, ensure_ascii=False).encode("utf-8")
            if path == "/api/test-jev":
                res = probe_jev_connection(
                    base_url=str(payload.get("base_url") or ""),
                    model=str(payload.get("model") or ""),
                    api_key=str(payload.get("api_key") or ""),
                    config_path=config_path,
                )
                return HTTPStatus.OK, "application/json; charset=utf-8", json.dumps(res, ensure_ascii=False).encode("utf-8")
            if path == "/api/test-llm":
                res = probe_llm_connection(
                    provider=str(payload.get("provider") or ""),
                    base_url=str(payload.get("base_url") or ""),
                    model=str(payload.get("model") or ""),
                    api_key=str(payload.get("api_key") or ""),
                    config_path=config_path,
                )
                return HTTPStatus.OK, "application/json; charset=utf-8", json.dumps(res, ensure_ascii=False).encode("utf-8")
            err = json.dumps({"ok": False, "error": "Not found"}, ensure_ascii=False).encode("utf-8")
            return HTTPStatus.NOT_FOUND, "application/json; charset=utf-8", err
        except Exception as exc:
            err = json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False).encode("utf-8")
            return HTTPStatus.BAD_REQUEST, "application/json; charset=utf-8", err

    err = json.dumps({"ok": False, "error": "Method not allowed"}, ensure_ascii=False).encode("utf-8")
    return HTTPStatus.METHOD_NOT_ALLOWED, "application/json; charset=utf-8", err


def create_setup_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    config_path: Path | None = None,
) -> ThreadingHTTPServer:
    """Create a localhost-only HTTP server hosting the visual setup dashboard."""
    chosen_port = _pick_free_port(host, port)

    class SetupRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # keep terminal clean

        def _write_response(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0 or length > 256_000:
                return {}
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            data = json.loads(raw) if raw.strip() else {}
            return data if isinstance(data, dict) else {}

        def do_GET(self) -> None:
            status, ctype, body = dispatch_setup_request("GET", self.path, config_path=config_path)
            self._write_response(status, ctype, body)

        def do_POST(self) -> None:
            try:
                req_body = self._read_json()
            except Exception as exc:
                err = json.dumps({"ok": False, "error": f"Invalid JSON: {exc}"}).encode("utf-8")
                self._write_response(HTTPStatus.BAD_REQUEST, "application/json; charset=utf-8", err)
                return
            status, ctype, body = dispatch_setup_request("POST", self.path, req_body, config_path=config_path)
            self._write_response(status, ctype, body)

    return ThreadingHTTPServer((host, chosen_port), SetupRequestHandler)


def launch_setup_web(
    *,
    port: int = 8765,
    open_browser: bool = True,
    config_path: Path | None = None,
) -> int:
    """Start the local Web setup dashboard and block until Ctrl+C."""
    server = create_setup_server(host="127.0.0.1", port=port, config_path=config_path)
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}"
    print(f"🌐 HarmonyMobileJev 可视化配置中心已启动：{url}")
    print("   仅监听本机 127.0.0.1，配置直接保存至 ~/.hmjev/config.json（按 Ctrl+C 退出）")
    if open_browser:
        threading.Timer(0.35, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n👋 配置中心已关闭。")
    finally:
        server.server_close()
    return 0
