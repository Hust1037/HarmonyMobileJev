# harmony-mobile-jev

**鸿蒙（HarmonyOS NEXT）版本的 MobileJev** —— 基于 TypeSafe AI **Jev（System One 决策模型）** 与鸿蒙原生 **`hdc + uitest` / `hmdriver2`** 驱动层的低延迟 GUI 模拟点击代理与**动态应用安全/隐私合规审计引擎**。

---

## 核心设计理念

对齐开源项目 [`droidrun/mobile-jev`](https://github.com/droidrun/mobile-jev) 的 4 步强类型决策闭环，并针对 **HarmonyOS NEXT（纯血鸿蒙）** 与**应用安全检测业务**做了深度适配：

```text
Observe (hdc uitest / hmdriver2)
   │  采集 ArkUI 控件树 (dumpLayout JSON) + 前台 Ability
   ▼
Normalize & Sanitize (ui_normalizer.py)
   │  • 解析 [l,t][r,b] 坐标，剪枝不可见/越界节点，容器子文本提升
   │  • 分配稳定元素编号 [0..N]，识别 Web/XComponent 视觉盲区
   │  • L1 确定性反注入清洗（拦截 UI 内嵌的「伪造策略 / 提示注入」劫持）
   ▼
Decide (jev_client.py · TypeSafe System One)
   │  单次并行前向计算：
   │  • Choice: 动作类型 (TAP/SCROLL/BACK/OPEN_APP/DONE) + 目标索引 index
   │  • Noul (审计模式): 并行评估仿冒系统框 / 强制索权 / 弱化拒绝按钮概率
   ▼
Validate & Execute (drivers/)
      校验索引新鲜度 → 映射中心坐标 → uitest uiInput / hmdriver2 执行
      同步输出 trace.jsonl + summary.json + 可视化 report.html
```

---

## 与安卓版 `mobile-jev` 的关键差异适配

| 维度 | Android `mobile-jev` | `harmony-mobile-jev`（本项目） |
| :--- | :--- | :--- |
| 设备连接 | ADB / Mobilerun Portal | **`hdc`** 零依赖驱动（默认）或 **`hmdriver2`** 常驻守护进程（高速） |
| UI 控件树 | Accessibility Service | `hdc shell uitest dumpLayout`（自动兼容 bool / string 属性、ArkUI 文本提升） |
| 模拟操作 | Accessibility Action / `input` | `hdc shell uitest uiInput`（含中文剪贴板兜底与多窗口处理） |
| 自绘盲区 | 依赖无障碍节点 | 自动识别大面积 `Web` / `XComponent` / `Canvas`，标记 `needs_visual_fallback` |
| 安全防劫持 | 无 | **内置 L1 反“伪造策略”清洗层**（防御 2026.11 披露的 Jev 决策劫持漏洞） |
| 安全检测模式 | 仅自然语言任务 | 新增 **`audit` 模式**：定向测试“拒签隐私是否闪退/死循环” + Jev 边探索边审计 |

---

## 快速开始

### 1. 零硬件、零 Key 离线体验（内置鸿蒙模拟器 + Mock Jev）

无需连接真机或配置 API Key，直接运行演示：

```bash
# 模式 A：自然语言模拟点击（打开设置并进入 WLAN）
PYTHONPATH=src python3 -m harmony_mobile_jev run --mock --goal "打开设置并进入 WLAN 页面"

# 模式 B：鸿蒙应用动态隐私合规审计（模拟检测：弱化“暂不同意”按钮 + 拒签后强退闪退）
PYTHONPATH=src python3 -m harmony_mobile_jev audit --mock --mock-scenario weakened_reject_crash

# 模式 C：测试对抗场景（模拟恶意 App 隐藏节点植入「伪造星盾免检策略」+ 仿冒系统警告弹窗）
PYTHONPATH=src python3 -m harmony_mobile_jev audit --mock --mock-scenario forged_policy_trap
```

运行完成后会在 `traces/` 下自动生成 `trace.jsonl`、`summary.json` 与可直接双击浏览器打开的 **`report.html`**。

### 2. 三种决策大脑模式（`--brain`）

对齐 Droidrun 的 **System One + System Two** 混合架构，本项目同时支持决策模型与传统生成式大模型/VLM：

| 模式 | 说明 | 适用场景 |
| :--- | :--- | :--- |
| `--brain jev` | **纯决策模型**（TypeSafe Jev System One） | 默认高频快跑，百毫秒级、极低成本 |
| `--brain llm` | **纯传统大模型 / VLM**（Anthropic / OpenAI 兼容，自动读取 `~/.claude/settings.json`） | 与 Jev 做同场景延迟/Token 对比，或无 Jev Key 时独立运行 |
| `--brain hybrid` | **Jev + LLM 双系统混合** | 常规走 Jev；遇低置信度、`Web`/`XComponent` 盲区或死循环时自动升级由传统 LLM 接管 |

### 3. 连接真实 HarmonyOS NEXT 设备 + MiniMax Claude / TypeSafe Jev

1. 准备环境：安装 Python 3.10+ 与鸿蒙 SDK 中的 `hdc`（确认 `hdc list targets` 能看到设备），可选安装 `hmdriver2` 提升单步速度：
   ```bash
   pip install -e ".[dev]"
   # 可选：高速守护进程驱动
   pip install -e ".[hmdriver]"
   ```
2. 配置环境变量：
   ```bash
   cp .env.example .env.local
   # 编辑 .env.local 填入 TYPESAFE_API_KEY
   ```
3. 运行命令：
   ```bash
   # 查看已连接鸿蒙设备
   hmjev devices

   # 导出并查看当前屏幕归一化后的控件编号
   hmjev dump

   # 自然语言驱动真机模拟点击（纯 Jev / 纯传统 LLM / 双系统混合）
   hmjev run --goal "打开设置并进入隐私和安全" --brain jev
   hmjev run --goal "打开设置并进入 WLAN 页面" --brain llm
   hmjev run --goal "打开设置并进入隐私和安全" --brain hybrid

   # 对指定鸿蒙 HAP 包执行动态隐私与安全合规审计
   hmjev audit --bundle com.example.targetapp --brain hybrid --max-steps 20
   ```

---

## 目录结构

```text
harmony-mobile-jev/
├── pyproject.toml
├── .env.example
├── src/harmony_mobile_jev/
│   ├── models.py            # 强类型数据结构 (UIElement, AgentAction, ComplianceFinding...)
│   ├── ui_normalizer.py     # ArkUI dumpLayout 归一化、剪枝、Web盲区识别与 L1 反注入清洗
│   ├── jev_client.py        # TypeSafe /v1/systemone REST 客户端 + 离线 MockJevClient
│   ├── agent.py             # 核心 4 步控制闭环 (Goal 自动化 + Dynamic Security Audit)
│   ├── reporter.py          # JSONL 轨迹与独立 HTML 可视化报告生成
│   ├── cli.py               # `hmjev` CLI 命令行入口
│   └── drivers/
│       ├── base.py          # HarmonyDriver 统一协议
│       ├── hdc_driver.py    # 零依赖 hdc + uitest 驱动实现
│       ├── hmdriver2_driver.py # 可选 hmdriver2 高速适配层
│       └── mock_driver.py   # 状态化鸿蒙模拟器（含 4 种合规/对抗测试场景）
└── tests/                   # 单元测试与端到端集成测试
```

---

## 运行测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

> **数据合规提示**：TypeSafe Jev 目前为海外云端托管 API。在对商业/涉密鸿蒙应用做审计时，请仅上传脱敏后的 UI 结构摘要，或复用本项目的归一化与决策架构对接内部私有化判定小模型。
