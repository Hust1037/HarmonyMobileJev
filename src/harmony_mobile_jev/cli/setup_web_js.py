"""Client-side JavaScript fragment for the local Web setup dashboard."""

SETUP_PAGE_SCRIPT = r"""  <script>
    let STATE = null;
    let ACTIVE_MODE = 'hybrid';
    let ACTIVE_SCENARIO = 'general';
    let SCENARIO_PROMPTS = {};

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

    function getScenarioMeta(id) {
      const list = (STATE && STATE.presets && STATE.presets.audit_scenarios) || [];
      return list.find(item => item.id === id) || list[0] || null;
    }

    function isScenarioCustomized(id) {
      const meta = getScenarioMeta(id);
      if (!meta) return false;
      const cur = String(SCENARIO_PROMPTS[id] ?? meta.default_prompt ?? '').trim();
      const def = String(meta.default_prompt || '').trim();
      return Boolean(cur) && cur !== def;
    }

    function renderScenarioTabs() {
      const box = document.getElementById('scenario-tabs');
      if (!box) return;
      box.innerHTML = '';
      const list = (STATE && STATE.presets && STATE.presets.audit_scenarios) || [];
      list.forEach(item => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'chip' + (item.id === ACTIVE_SCENARIO ? ' selected' : '');
        b.dataset.scenario = item.id;
        b.textContent = item.label;
        if (isScenarioCustomized(item.id)) {
          const dot = document.createElement('span');
          dot.className = 'badge-dot';
          dot.title = '已自定义提示词';
          b.appendChild(dot);
        }
        b.onclick = () => selectScenario(item.id);
        box.appendChild(b);
      });
    }

    function syncScenarioStatusTag(id) {
      const tag = document.getElementById('scenario-status-tag');
      if (!tag) return;
      const customized = isScenarioCustomized(id);
      tag.textContent = customized ? '已自定义' : '默认模板';
      tag.className = 'tag ' + (customized ? 'required' : 'optional');
    }

    function refreshAuditCmd() {
      const el = document.getElementById('audit-sample-cmd');
      if (!el) return;
      const stepsEl = document.getElementById('max_steps');
      const steps = parseInt((stepsEl && stepsEl.value) || '15', 10);
      const stepsPart = steps !== 15 ? ` --steps ${steps}` : '';
      el.textContent = `hmjev audit <bundle_name> --scenario ${ACTIVE_SCENARIO} --brain ${ACTIVE_MODE}${stepsPart}`;
    }

    function selectScenario(id) {
      const meta = getScenarioMeta(id);
      if (!meta) return;
      ACTIVE_SCENARIO = meta.id;
      const desc = document.getElementById('scenario-desc');
      if (desc) desc.textContent = `${meta.label} (${meta.id}) · ${meta.description}`;
      const ta = document.getElementById('scenario_prompt_input');
      if (ta) {
        const val = SCENARIO_PROMPTS[meta.id];
        ta.value = val !== undefined ? val : (meta.default_prompt || '');
      }
      syncScenarioStatusTag(meta.id);
      renderScenarioTabs();
      refreshAuditCmd();
    }

    function onScenarioPromptInput() {
      const ta = document.getElementById('scenario_prompt_input');
      if (!ta) return;
      SCENARIO_PROMPTS[ACTIVE_SCENARIO] = ta.value;
      syncScenarioStatusTag(ACTIVE_SCENARIO);
      renderScenarioTabs();
    }

    function resetActiveScenarioPrompt() {
      const meta = getScenarioMeta(ACTIVE_SCENARIO);
      if (!meta) return;
      SCENARIO_PROMPTS[meta.id] = meta.default_prompt || '';
      const ta = document.getElementById('scenario_prompt_input');
      if (ta) ta.value = meta.default_prompt || '';
      syncScenarioStatusTag(meta.id);
      renderScenarioTabs();
      toast(`已恢复「${meta.label}」默认提示词（点击保存后生效）`);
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
      refreshAuditCmd();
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

      SCENARIO_PROMPTS = {};
      const scenarios = (snap.presets && snap.presets.audit_scenarios) || [];
      const customMap = s.audit_scenario_prompts || {};
      scenarios.forEach(item => {
        SCENARIO_PROMPTS[item.id] = customMap[item.id] || item.default_prompt || '';
      });
      const focusEl = document.getElementById('audit_focus');
      if (focusEl) focusEl.value = s.audit_focus || '';
      if (!scenarios.some(item => item.id === ACTIVE_SCENARIO) && scenarios.length) {
        ACTIVE_SCENARIO = scenarios[0].id;
      }

      renderPresets();
      selectScenario(ACTIVE_SCENARIO);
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
      const customPrompts = {};
      const scenarios = (STATE && STATE.presets && STATE.presets.audit_scenarios) || [];
      scenarios.forEach(item => {
        const cur = String(SCENARIO_PROMPTS[item.id] ?? '').trim();
        const def = String(item.default_prompt || '').trim();
        if (cur && cur !== def) customPrompts[item.id] = cur;
      });
      const focusEl = document.getElementById('audit_focus');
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
        audit_focus: focusEl ? focusEl.value.trim() : '',
        audit_scenario_prompts: customPrompts,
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
