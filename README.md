# HarmonyMobileJev

面向 HarmonyOS NEXT 的 GUI 自动化代理与动态安全合规审计工具。系统由两层决策引擎协同驱动：

- **System One（TypeSafe Jev）**：无状态的离散选择题模型，负责高频、低延迟的点击 / 滚动 / 输入决策。
- **System Two（LLM / VLM）**：生成式模型，负责任务规划、信息提取、内容合成与异常接管。

设备侧支持 `hmdriver2` 常驻守护进程与零依赖的 `hdc + uitest` 两种驱动。

---

## 1. 环境要求

| 项目 | 要求 |
| :--- | :--- |
| Python | ≥ 3.10（CI 覆盖 3.10–3.13） |
| 运行时依赖 | `pillow` |
| 可选依赖 | `hmdriver2`（启用常驻守护进程驱动） |
| 设备 | HarmonyOS NEXT 真机，已开启开发者模式与 USB 调试，`hdc` 可识别 |
| 决策引擎 | Jev 端点（云端或本地）与 / 或任意 Anthropic / OpenAI 兼容的 LLM 端点 |

---

## 2. 安装

```bash
# 基础安装
pip install -e .

# 开发环境（pytest / ruff / mypy）
pip install -e ".[dev]"

# 启用 hmdriver2 守护进程驱动（推荐，auto 模式下自动优先使用）
pip install -e ".[hmdriver]"

# 使用 uv 安装为全局 CLI
uv tool install --force -e . --with hmdriver2
```

安装后提供两个等价入口：`hmjev` 与 `hmrun`（也可 `python -m harmony_mobile_jev`）。

---

## 3. 配置

### 3.1 配置优先级

从高到低：

1. 命令行参数
2. Shell 环境变量
3. 当前工作目录下的 `.env.local`、`.env`（**按运行目录解析**，不覆盖已有环境变量）
4. `~/.hmjev/config.json`

### 3.2 三种配置方式

**方式一：配置向导（推荐首次使用）**

```bash
hmjev setup        # 终端交互向导
hmjev ui           # 浏览器可视化配置面板，等价于 hmjev setup --web
```

Web 面板仅监听 `127.0.0.1`（默认端口 8765，可用 `--port` 修改），支持选择决策模式、填写 Jev / LLM 端点并测试连通性。

**方式二：命令行写入持久配置**

```bash
hmjev configure --brain hybrid --driver auto --steps 20
hmjev configure --jev-url https://api.typesafe.ai/v1/systemone --typesafe-key <KEY>
hmjev configure --provider anthropic --llm-base-url https://api.minimaxi.com/anthropic --llm-model MiniMax-M4
hmjev configure --show      # 查看已保存配置（密钥以掩码显示）
```

**方式三：环境变量或 `.env.local`**

```bash
# .env.local（位于运行 hmjev 的目录）
TYPESAFE_API_KEY=your_typesafe_api_key
JEV_BASE_URL=https://api.typesafe.ai/v1/systemone
JEV_MODEL=jev-1.14.0

LLM_PROVIDER=anthropic
LLM_BASE_URL=https://api.minimaxi.com/anthropic
LLM_MODEL=MiniMax-M4
LLM_API_KEY=your_llm_api_key
```

### 3.3 配置项对照表

| `config.json` 键 | 环境变量 | 命令行参数 | 说明 |
| :--- | :--- | :--- | :--- |
| `brain` | `HMJEV_BRAIN` | `--brain` | `jev` / `llm` / `hybrid` / `grid_vlm` / `ocr_hybrid` |
| `driver` | `HARMONY_DRIVER` | `--driver` | `auto`（默认）/ `hmdriver2` / `hdc` |
| `serial` | `HARMONY_DEVICE_SERIAL` | `-d` / `--device` | 设备 SN（`hdc list targets`） |
| `typesafe_api_key` | `TYPESAFE_API_KEY` | `--typesafe-key`（configure） | Jev API Key；本地端点可不填 |
| `jev_base_url` | `JEV_BASE_URL` | `--jev-url` | Jev `/v1/systemone` 地址 |
| `jev_model` | `JEV_MODEL` | `--jev-model` / `-m` | 云端默认 `jev-1.14.0`，本地服务默认 `.` |
| `llm_provider` | `LLM_PROVIDER` | `-p` / `--provider` | `anthropic` / `openai` |
| `llm_base_url` | `LLM_BASE_URL` | `--llm-base-url` | LLM 接口地址 |
| `llm_model` | `LLM_MODEL` | `--llm-model` | LLM 模型名 |
| `llm_api_key` | `LLM_API_KEY` | `--llm-key`（configure） | 未设置时回退读取 `ANTHROPIC_AUTH_TOKEN` / `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `~/.claude/settings.json` |
| `vision` | `HMJEV_VISION` | `--vision` / `--no-vision` | 是否采集并使用截图（**默认关闭**） |
| `max_steps` | `HMJEV_MAX_STEPS` | `--steps` | 最大步数，默认 15 |
| `hybrid_conf` | `HMJEV_HYBRID_CONF` | `--hybrid-conf` | hybrid 模式下 Jev 置信度低于该值时升级 LLM，默认 0.35 |
| `context_window` | `HMJEV_CONTEXT_WINDOW` | `--context-window` | LLM 上下文窗口 token 上限，默认 8192 |

其他环境变量：

| 变量 | 作用 |
| :--- | :--- |
| `HMJEV_CONFIG_PATH` | 覆盖 `~/.hmjev/config.json` 路径 |
| `HMJEV_SESSION_PATH` | 覆盖跨次会话文件路径（默认 `~/.hmjev/session.json`） |
| `HMJEV_APP_CARDS_DIR` | 应用提示卡目录（默认 `~/.hmjev/app_cards`） |
| `HMJEV_APP_MEMORY_PATH` | 跨运行应用记忆文件（默认 `~/.hmjev/app_memory.json`） |
| `HMJEV_LLM_TOOLS` | 设为 `0` 关闭 LLM 原生工具调用（回退到 JSON 文本解析） |
| `LLM_ENABLE_VISION` | 设为 `0` 强制关闭 LLM 视觉 |

### 3.4 凭据与数据存储

- 配置与会话数据位于 `~/.hmjev/`：`config.json`（含明文 API Key）、`session.json`、`app_memory.json`、`app_cards/`。
- 建议通过环境变量或 `.env.local` 提供密钥；`--typesafe-key` / `--llm-key` 会进入 shell 历史。
- `.env`、`.env.local`、`traces/` 均已在 `.gitignore` 中。

---

## 4. 使用

### 4.1 离线体验（无需真机）

```bash
hmjev run "打开设置并进入 WLAN 页面" --mock
hmjev audit com.demo.harmonyshop --mock --mock-scenario weakened_reject_crash
```

`--mock` 使用内置模拟器与 Mock 模型；`--mock-scenario` 可选 `compliant` / `weakened_reject_crash` / `nagging_loop` / `forged_policy_trap`。

### 4.2 真机运行

```bash
hmjev devices     # 列出已连接设备
hmjev ping        # 检查 hdc 连通性与 dumpLayout 响应
hmjev status      # 查看当前配置、凭据状态与在线设备
hmjev dump        # 打印当前屏幕归一化后的控件树索引
```

执行自然语言任务：

```bash
hmjev run "打开设置，依次查看当前连接的 WLAN 名称、电池剩余电量和系统版本，然后打开备忘录新建一条笔记并写入这三项信息" --steps 20
```

执行应用隐私与安全合规审计：

```bash
hmjev audit com.example.targetapp --steps 20 --reasoning
```

### 4.3 决策模式（`--brain`）

| 模式 | 说明 | 适用场景 |
| :--- | :--- | :--- |
| `hybrid` | Jev 主导执行，LLM 负责规划、认知步骤与异常接管 | 多阶段、跨应用的复杂任务 |
| `jev` | 全程由 Jev 决策 | 确定性高、成本敏感的常规导航 |
| `llm` | 全程由 LLM 决策（不进行 Stage 0 规划，每步独立决策） | 无 Jev 端点，或强语义推理任务 |
| `grid_vlm` | 纯视觉：截图叠加坐标网格，由 VLM 选格子 | 无障碍树缺失的自绘界面 |
| `ocr_hybrid` | 本地 OCR + Jev，升级时走网格 VLM | 同上，且具备本地 OCR 环境 |

未显式指定 `--brain` 时按以下顺序自动判定：`--provider` / `--reasoning` → `HMJEV_BRAIN` → `--mock` 时为 `jev` → 依据已配置的凭据（同时具备 Jev 与 LLM 则为 `hybrid`，仅其一时为对应单引擎，都没有则为 `jev`）。

`--reasoning` 等价于 `hybrid`，`--no-reasoning` 等价于 `jev`。

### 4.4 驱动模式（`--driver`）

| 参数 | 行为 |
| :--- | :--- |
| `auto`（默认） | 优先连接 `hmdriver2` 常驻守护进程；未安装或未连接时自动回退 `hdc` |
| `hmdriver2` | 强制使用守护进程驱动，未安装时报错 |
| `hdc` | 使用 `hdc + uitest`，单条 shell 命令合并获取前台应用与控件树 |

### 4.5 常用运行参数

| 参数 | 说明 |
| :--- | :--- |
| `--steps N` | 最大步数 |
| `--delay S` | 每步操作后的等待秒数 |
| `--bundle NAME` | 执行前先启动指定应用 |
| `--vision` / `--no-vision` | 开启 / 关闭截图理解（默认关闭，不采集截图） |
| `--jev-images` | 将缩放后的截图一并发送给多模态 Jev |
| `--hybrid-conf X` | Jev 升级阈值 |
| `--context-window N` | 显式限制 LLM 上下文窗口 |
| `--fresh` | 清空跨次会话上下文，以全新状态开始 |
| `--trace-dir PATH` | 指定产物目录（默认 `traces/<mode>_<时间戳>/`） |
| `--debug` / `-q` | 输出每步调试信息 / 仅输出结果摘要 |
| `--mock-jev` / `--live-llm` | 真机 + Mock Jev 联调 / 模拟器下调用真实 LLM |

### 4.6 跨次会话与记忆

- 连续多次 `hmjev run` 会继承上一轮的会话记忆与滚动摘要；使用 `--fresh` 清空。
- 认知步骤的结论会按应用写入 `~/.hmjev/app_memory.json`，下次进入同一应用时作为提示注入。
- 可在 `~/.hmjev/app_cards/<bundle>.txt|md|json` 中为特定应用添加固定操作提示。

### 4.7 运行产物

每次运行在 `traces/<mode>_<YYYYMMDD_HHMMSS>/` 下生成：

| 文件 | 内容 |
| :--- | :--- |
| `trace.jsonl` | 每步的屏幕指纹、动作、耗时、token 与错误 |
| `summary.json` | 任务结果、步数、token 汇总与平均决策耗时 |
| `report.html` | 可视化报告（含合规审计发现） |
| `screenshots/` | 开启视觉或 `--jev-images` 时的每步截图 |

---

## 5. 工作原理概要

**控制权在两个引擎之间的四条通道**

1. **能力边界直通**：EXTRACT / WRITE 步骤、以及需要长按、复制粘贴、序数选择等 Jev 能力集之外的操作，直接交由 LLM。
2. **Jev 主导 + 升级**：Jev 先决策；出现低置信度、屏幕停滞、动作循环、应用漂移、根页面返回、步骤预算耗尽或 Jev 故障时升级 LLM。
3. **租约**：LLM 可声明继续持有下一步（最多 1 步），Jev 一旦执行即收回控制权。
4. **反向委派**：LLM 在认知步骤中若只需滚动 / 点击等机械动作，可将子目标委派给 Jev 执行 1–2 轮，完成后交还。

**上下文管理**：每步请求独立构造，不累积多轮对话；历史动作压缩为定长结构化窗口；计划步骤按角色折叠；超出预算时按"应用列表 → 计划 → 历史 → 屏幕 → 记忆"逐层压缩。

**安全防护**：`NavigationGuard` 阻止在目标应用根页面误触返回；L1 规则实时扫描控件树中的伪造系统弹窗与提示词注入指令。

详细分层设计与时序说明见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

---

## 6. 已知限制

- `hybrid` 模式下 LLM 调用占比取决于任务复杂度，升级阈值需按实际置信度分布校准。
- 纯 `llm` 模式不进行 Stage 0 任务规划，每步为独立决策。
- 视觉默认关闭；无障碍树缺失的界面需显式开启 `--vision` 或使用 `grid_vlm` / `ocr_hybrid`。
- `hmjev audit` 无论是否发现风险均以退出码 0 结束，风险等级需从 `summary.json` / `report.html` 读取。
- LLM 请求失败会终止当前运行（已完成的步骤仍写入 `trace.jsonl`，但不生成 `summary.json`）。

---

## 7. 开发与验证

```bash
make test              # 全量单元测试、集成测试与基准测试
make test-unit         # 仅单元测试
make test-integration  # 仅集成测试
make benchmark         # 跨应用通用性基准测试
make lint              # ruff
make typecheck         # mypy
make check             # lint + typecheck + test
```

测试默认使用内置模拟器与 Mock 模型，不访问网络与真机。

---

## 8. 仓库结构

```text
src/harmony_mobile_jev/
├── core/          # 数据模型、配置加载与持久化、双语意图与包名解析
├── perception/    # ArkUI 控件树归一化、L1 防注入、网格叠加、本地 OCR
├── cognition/     # Jev / LLM 客户端、输出 schema、路由与租约、Planner、上下文管理、候选剪枝
├── execution/     # ActionExecutor、NavigationGuard、驱动层（auto / hmdriver2 / hdc / mock）
├── runtime/       # Agent 门面、goal_runner、audit_runner、跨次会话
├── reporting/     # 流式控制台与 JSONL / JSON / HTML 报告
└── cli/           # 命令行入口、TUI 向导、本地 Web 配置服务
tests/
├── unit/          # 隔离单元测试
├── integration/   # 端到端代理、Hybrid、OCR、CLI 与配置界面集成测试
└── benchmark/     # 跨应用通用性基准测试
```

更多工程规范见 [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md)，安全设计见 [SECURITY.md](SECURITY.md)。

---

## 9. License

MIT，见 [LICENSE](LICENSE)。
