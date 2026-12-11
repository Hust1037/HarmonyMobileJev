# HarmonyMobileJev

**面向鸿蒙（HarmonyOS NEXT）的双系统 GUI 自动化代理与动态安全合规审计引擎** —— 由 **TypeSafe Jev（System One 极速直觉执行器）** 与 **生成式 LLM/VLM（System Two 规划推理层）** 协同驱动，底层支持 **`hmdriver2` 常驻守护进程** 与零依赖 **`hdc + uitest`** 驱动。

---

## 核心特性

- **Plan-and-Execute 双系统协同（默认 `hybrid`）**：
  - **System Two（LLM）规划与认知接管**：首阶段结合真机已安装应用列表自动拆解任务（`LAUNCH / NAVIGATE / INPUT / EXTRACT / LOOP / WRITE`），专责信息提取、多字段表单、内容合成与动态 `replan`。
  - **System One（Jev）高频直行**：负责常规点击、滚动、单框输入与确定性计次循环；通过 `EscalationRouter`、`SystemTwoLease` 租约、`WorkingMemory` 共享记忆与双向故障降级实现稳定衔接。
- **单阶段 Jev 极简剪枝引擎（~6K Tokens 低延迟）**：
  - 消除两阶段分桶的二次串行 HTTP 往返：单次推理内通过 ArkUI 重复文本去重（`compact_pipe_text`）、无用容器标签剥离、`to_jev_state` 精简状态以及**导航同义概念加权 + 列表重复模板折价 + 顶/底栏空间保底**选取最优候选，同时裁剪 `action_criteria` 与冗余历史字段，实测大幅压低 Token 膨胀与单步耗时。
- **守护进程优先驱动（默认 `auto`：`hmdriver2` 优先，自动降级 `hdc`）**：
  - 优先复用 `hmdriver2` 常驻 RPC 守护进程以消除高频拉起 `hdc` 子进程与文件传输开销，并打通 `get_app_info` 与缓存 `bm dump -n` 中文应用名反查及主 Ability 解析；未安装或守护未连接时自动无缝降级至单次合包 `HdcUitestDriver`。
- **鸿蒙原生 UI 感知、导航不变量与 L1 安全防护**：
  - 自动解析 `uitest dumpLayout`（兼容布尔/字符串属性、子文本提升、系统状态栏与实况窗 `metaballNode` 过滤、`TabBar` 展开、`Web / XComponent / Canvas` 视觉盲区检测）。
  - `NavigationGuard` 追踪应用首页指纹与页面深度，防止在目标应用根页面误触 `BACK` 退回无关后台应用。
  - L1 确定性反劫持规则实时扫描可见与隐藏节点中的伪造策略与提示词注入指令。
- **Mobilerun 风格 CLI 与新手配置中心（`hmjev` / `hmrun`）**：
  - 支持流式终端步骤输出、离线 `--mock` 演示、`hmjev ui` 本地可视化浏览器配置面板（严格监听 `127.0.0.1`）、`hmjev setup` 终端向导，以及全量 `trace.jsonl` / `summary.json` / `report.html` 报告产物。
- **动态隐私与安全合规审计（`hmjev audit`）**：
  - 自动检测隐私弹窗“弱化拒绝/缺失拒绝”界面不对称、“拒绝即强退 / 循环弹窗”行为探针，结合 Jev 并行 `Noul` 风险研判与 LLM 深度合规审计。

---

## 仓库目录结构

```text
harmony-mobile-jev/
├── .github/workflows/ci.yml       # Python 3.10–3.13 CI 矩阵（ruff, mypy, 单元测试与集成测试）
├── docs/
│   ├── ARCHITECTURE.md            # 分层架构依赖图、双系统时序图与通用不变量说明
│   └── CONTRIBUTING.md            # 开发环境配置、架构规范与 PR 检查清单
├── src/harmony_mobile_jev/
│   ├── py.typed                   # PEP 561 类型注解包标记
│   ├── core/                      # 核心数据模型、配置优先级加载、双语意图与包名解析
│   ├── perception/                # ArkUI 控件树归一化、L1 防注入、网格叠加与本地 OCR
│   ├── cognition/                 # TypeSafe Jev / LLM 客户端、路由租约记忆、Planner 与剪枝策略
│   ├── execution/                 # ActionExecutor、NavigationGuard 与驱动层（auto/hmdriver2/hdc/mock）
│   ├── runtime/                   # HarmonyMobileJevAgent 门面、goal_runner 与 audit_runner
│   ├── reporting/                 # Mobilerun 风格流式控制台与 JSONL/JSON/HTML 报告生成器
│   └── cli/                       # `hmjev` / `hmrun` 命令行入口、TUI 向导与本地 Web 配置服务
├── tests/
│   ├── unit/                      # 隔离单元测试（归一化、剪枝与驱动、路由、延迟统计、Jev 客户端）
│   ├── integration/               # 端到端代理、Hybrid、OCR 混合、CLI 与配置界面集成测试
│   └── benchmark/                 # 跨应用通用能力原型离线基准测试（5 大核心场景原型）
├── colab/colab_vlm_server.ipynb   # 可选：远程 Colab VLM/Jev 推理服务 Notebook
├── Makefile                       # make test / benchmark / lint / typecheck / check / clean
├── SECURITY.md                    # L1 防劫持安全设计说明与漏洞反馈规范
└── pyproject.toml                 # 打包配置、依赖项、ruff 与 mypy 规则
```

详细分层设计与时序图请参见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

---

## 快速开始

### 1. 安装依赖

```bash
# 基础开发安装（含 pytest / ruff / mypy）
pip install -e ".[dev]"

# 推荐：安装 hmdriver2 启用常驻守护进程极速观察（auto 模式下自动优先使用）
pip install -e ".[hmdriver]"

# 若通过 uv 全局安装 CLI：
uv tool install --force -e . --with hmdriver2
```

### 2. 零真机离线体验（`--mock`）

无需连接鸿蒙手机即可完整体验 CLI 执行流、双系统切换与隐私合规审计：

```bash
# 自然语言模拟执行（实时流式输出）
hmjev run "打开设置并进入 WLAN 页面" --mock

# 开启双系统 Hybrid 调试模式
hmjev run "打开设置并进入 WLAN 页面" --mock --reasoning --steps 10 --debug

# 动态隐私合规审计（弱化拒绝按钮 + 拒签强退场景）
hmjev audit com.demo.harmonyshop --mock --mock-scenario weakened_reject_crash

# 伪造安全策略提示词注入对抗测试
hmjev audit com.demo.harmonyshop --mock --mock-scenario forged_policy_trap
```

### 3. 新手可视化配置界面（推荐首次使用）

配置持久化保存至 `~/.hmjev/config.json`（优先级：`命令行参数 > 环境变量 > .env.local/.env > ~/.hmjev/config.json`）：

```bash
# 方式 A：启动本地浏览器配置中心（仅监听 127.0.0.1）
# 支持可视化选择 Hybrid / 纯 Jev / 纯 LLM 模式、配置 Jev / LLM 接口并一键测试连通性
hmjev ui
# 等效命令：hmjev setup --web

# 方式 B：交互式终端配置向导（TUI）
hmjev setup
```

### 4. 连接鸿蒙 NEXT 真机运行

请先开启手机**开发者模式**与 **USB 调试**，并确保 `hdc` 可识别设备：

```bash
# 1) 查看已连接鸿蒙设备与当前配置状态
hmjev devices
hmjev ping
hmjev status

# 2) 通过参数快速写入默认配置（driver 默认推荐 auto：守护优先，自动回退 hdc）
hmjev configure --brain hybrid --driver auto --steps 15

# 3) 多阶段跨应用自然语言任务实战
hmjev run "打开同花顺，先搜索贵州茅台记录最新股价和涨跌幅，再搜索宁德时代记录最新股价和涨跌幅，最后汇总返回两只股票的行情对比" --steps 20
hmjev run "打开设置，依次查看当前连接的WLAN名称、电池剩余电量和关于本机里的系统版本，然后打开备忘录新建一条笔记并把这三项信息写进去" --steps 20

# 4) 真机应用动态隐私与安全合规审计
hmjev audit com.example.targetapp --reasoning --steps 20
```

---

## 运行模式与驱动选项

### 决策大脑模式（`--brain` / `--reasoning`）

| 模式 / 参数 | 原理说明 | 适用场景 |
| :--- | :--- | :--- |
| `--brain hybrid` / `--reasoning` | **System One (Jev) + System Two (LLM)** 协同：Plan-and-Execute 规划、Jev 单阶段高速直行、低置信/卡死租约接管、按需视觉兜底与双向容灾 | 复杂多阶段、跨应用生产任务（同时配置 Jev 与 LLM 凭据时的默认模式） |
| `--brain jev` / `--no-reasoning` | 纯 TypeSafe Jev 决策 | 低成本、高确定性的轻量 UI 导航任务 |
| `--brain llm`（或 `-p anthropic` / `openai`） | 纯生成式 LLM/VLM（自动发现 `~/.claude/settings.json`） | 无 Jev 接口或强语义推理任务 |
| `--brain grid_vlm` / `ocr_hybrid` | 纯视觉坐标网格 / 本地 OCR + Jev | 自绘 Flutter / XComponent / Canvas 等无障碍树盲区界面 |

### 设备驱动模式（`--driver` / `HARMONY_DRIVER`）

| 驱动参数 | 行为说明 |
| :--- | :--- |
| `--driver auto`（**默认**） | **守护进程优先**：优先连接 `hmdriver2` 常驻 RPC 守护进程；若未安装或守护未连接则自动回退 `HdcUitestDriver` |
| `--driver hmdriver2` | 强制使用 `hmdriver2` 常驻守护进程（未安装时直接报错提示安装） |
| `--driver hdc` | 使用零依赖 `hdc + uitest`（单次 shell 合包获取前台与触发控件树导出） |

---

## 开发与验证

```bash
make test              # 运行全量单测、集成测试与通用性基准测试
make test-unit         # 仅运行单元测试
make test-integration  # 仅运行集成测试
make benchmark         # 运行 5 大通用场景原型基准测试
make lint              # 使用 ruff 检查代码规范
make typecheck         # 使用 mypy 进行静态类型检查
make check             # 一键执行 lint + typecheck + test
```

更多工程规范与安全策略请参考 [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) 与 [SECURITY.md](SECURITY.md)。
