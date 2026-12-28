# 企业运营决策平台

面向通用业务决策的 Agent 平台，使用门店补货与上游采购验证领域工具、证据检索、可信执行和安全边界。用户可查询需求、比较方案、查看证据与复核轨迹。Python 3.12、FastAPI、SQLite（默认）/ PostgreSQL（可选）、Aegis 和原生 JavaScript，共用 17 个 READ 工具（通用 3、VN2 6、采购 8）。

[量化结果与实验口径](BENCHMARKS.md) · [V8 逐题数据](evaluation/results/agent-dev-v8.csv) · [历史逐题数据](evaluation/results/agent-dev-v3.csv) · [架构与源码](docs/architecture.md)

当前 V8 对模型请求做有限重试，缺少可靠知识依据时弃答。离线测得五份合成工具结果正文合计减少 28.60%（UTF-8 字节）。V8 真实模型同题复测 193/200（96.5%，合成开发环境），官方模拟器基准 €4,334 精确复现；冻结补货策略未战胜官方基线，历史留出服务约束未通过。见[独立评测报告](docs/experiments/acceptance-20261228/README.md)。

## 本地启动

建议将两个仓库放在同一目录，分别创建独立 Python 3.12 虚拟环境。以下为 Linux/macOS 示例：

~~~bash
git clone https://github.com/juzi23-ju/AegisAgent-Harness.git
git clone https://github.com/juzi23-ju/enterprise-operations-decision-platform.git
cd AegisAgent-Harness
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[api,mcp]"
cd ../enterprise-operations-decision-platform
uv sync --frozen --python 3.12
uv run --frozen python -m operations.maintenance init
uv run --frozen python -m scripts.serve_stack --aegis-root ../AegisAgent-Harness
~~~

Windows PowerShell：使用 py -3.12 -m venv .venv 创建 Harness 环境，并用 .venv/Scripts/python.exe -m pip install -e ".[api,mcp]" 安装。其余 uv 命令相同。可用 --aegis-db 指定独立 SQLite 文件。不传 --aegis-root 时会查找同级 AegisAgent-Harness。

打开 http://127.0.0.1:8017/ ，选择 `data/local/credentials/buyer-A.json`。合成身份凭据有效期 7 天，浏览器会话 8 小时。审批人使用独立浏览器上下文载入 approver-A.json。凭据仅留在本地。

没有外部调度器时，可在初始化后用独立终端显式启动本地测试模式。

~~~powershell
$env:OPS_EXECUTOR = 'local'
.venv/Scripts/python.exe -m uvicorn operations.main:app --host 127.0.0.1 --port 8017
~~~

单 API worker。Compose 的 local-test 仅供测试。模型配置见 [.env.example](.env.example)，密钥只通过进程环境传入。神经检索另需 `uv sync --frozen --group retrieval` 与匹配 [清单](data/manifest) 的本地模型，启动不下载模型。VN2 数据需单独准备，仓库不含原始数据。

## 业务边界

- VN2 支持确定性模拟。模拟执行默认关闭，开启 VN2_EXECUTION_ENABLED 后仍需服务端确认和独立审批。模拟金额使用 Decimal/EUR，不变更库存。
- 采购需求来自 derived:vn2_demand，供应商为 synthetic:procurement_v1。采购域只读，无真实下单。模型没有审批或执行工具。
- [独立验收](docs/independent-acceptance.md) 与开发评测分离。演示、模拟和开发集结果均不代表生产收益。

## 验证

~~~powershell
uv run --frozen pytest checks
uv run --frozen ruff check app operations checks scripts
uv run --frozen ruff format --check app operations checks scripts
node --check operations/static/app.js
node --test tests/ui/platform.test.cjs
~~~

已安装 Playwright 对应浏览器时另运行 `uv run --frozen pytest checks -m e2e`。

## 新增决策工作台与验证

P12–P15：在既有安全边界内增加已完成模拟执行的回执与情景复盘、同授权快照双策略对比、当前身份提案状态概览及风险提示；[联合验收](docs/p15-delivery.md)。本地小模型实验详见[离线研究](experiments/slm/README.md)，候选未晋升、未接入线上，不把开发回归或合成数据成绩作为独立泛化。

## PostgreSQL 可选后端（开发/隔离验证）

默认 SQLite 保持不变。可使用 `uv sync --frozen --group postgres` 安装锁定的 psycopg 驱动，显式设置 `OPS_STORAGE=postgres`、`OPS_POSTGRES_DSN`、`OPS_POSTGRES_MAINTENANCE_DSN`。使用新建独立数据库、低权限应用角色和单独维护角色，连接串仅经进程环境传入。支持只读 SQLite 快照向空 PostgreSQL 目标迁移及校验；不得自动覆盖原数据库。实际平台 RLS、迁移、备份恢复、双进程和双引擎并发证据见 [PostgreSQL 验证报告](docs/experiments/postgres-platform-20261228/README.md)。仍为单 API worker，非生产级部署或正式认证。

### 案例适用性预览（可选）

`POST /api/vn2/case-preview` 根据当前授权提案派生案例范围，规则与案例分开检索；核验版本、时点、已审核证据和撤回状态。仅建议，不自动应用案例。见 [实验报告](docs/experiments/case-gate-20261228/README.md)。


## V32 小模型与案例检索研究（默认关闭）

V6 Qwen3-0.6B/1.7B LoRA 已完成同题 BF16、INT8、NF4 推理比较、隔离协同路由及增强规则净贡献消融。推荐保留 0.6B BF16 为优先离线候选，量化以显存换准确率及延迟，不自动晋升。平台仅新增可选的影子观察：设置 `OPS_V6_SHADOW=Qwen3-0.6B` 需事先准备经摘要核验的本地模型、V6 Adapter 及独立 GPU 环境；缺省关闭，不改变正式模型路由，不执行影子建议。生产工具权限及受信任模拟 API 边界保持不变。详见 [V32 证据与限制](docs/experiments/v32-20261228/README.md)、[双模型量化](docs/experiments/v31-unified-20261228/comparison/README.md)。

## V33 追踪与安全边界

授权运行 API/SSE 提供同一 trace_id（平台 Run ID）及绑定的 Harness Run ID，调度审计及合成审批提案关联可复核。历史只读查询和结构化案例引用格式修复不放宽越权、伪造或撤回校验；[定向回归和实验边界](docs/experiments/v33-final-20261228/README.md)。

## 无模型密钥的验证

运行 uv run --frozen python -m scripts.eval_agent_contract，离线核验 120 条合成任务的工具契约，无需远程模型或数据库。也可用 uv run --frozen python -m scripts.release_smoke --aegis-root ../AegisAgent-Harness 复测实际双进程合成入口。默认神经检索缺少本地模型时安全降级并弃答；安装本地模型后再测试可引用的默认 Rerank。需要真实模型时才显式设置进程环境中的模型配置，参见 .env.example。

## 发布及第三方许可

发布版基于 c19974e 冻结源码，旧提交标识仅用于记录实验出处。内部协作和开发计划保存在独立私有档案；技术报告、合成评测及脱敏验证记录不作为生产结果或独立真实用户盲测。仓库不分发官方 VN2 原始数据、模型权重、Adapter、凭据或业务数据库。

[Apache-2.0](LICENSE) · [第三方数据、模型与版权说明](NOTICE)
