# 企业运营决策平台工程约定

先读 README.md、docs/architecture.md、BENCHMARKS.md。
当前唯一入口 operations.main:app；app/ 只复用纯函数/契约，不挂载旧业务路由。
当前范围：通用平台 + VN2 首个业务域 + 采购决策第二域（只读；供应商侧 synthetic:procurement_v1 明确标注，需求侧 derived:vn2_demand；不继承 VN2 模拟执行、不新增 WRITE/APPLY、不做真实采购）；P1–P6 代码已提交，API/UI 接线与业务效果须分别核验。早期“VN2 延后”设计是历史基线，不再代表已实现能力。独立持出/官方回放只由冻结协议下的独立验收执行，本轮不得打开。不得自动训练、迁移或加载旧 LoRA；交接记载的新候选训练评测不等同晋升或上线授权。
Python 3.12 + uv.lock；测试和 lint 命令见 README。禁止自动下载数据/模型、训练或连接旧 DB。
所有演示 synthetic；通用知识 internal；冻结评测集只在 evaluation/，不得进入 RAG。
tenant/actor 仅读 authenticated_context；客户端不得指定身份；所有持久化查询显式 tenant 与 actor 范围；SQLite 不宣称生产 PostgreSQL RLS。
Agent/Harness 只读，不注册 WRITE/APPLY。通用确认/审批保留 synthetic:no_op；VN2 合成执行范围见下一条显式授权。凭据绑定 tenant/actor/session/turn/action/expiry 一次性消费；申请人不得自审；事务/幂等/审计。
模拟执行边界：开放「模拟执行域 only」——计划提交→确认→独立审批→服务端模拟执行→成本返回；预算/单价均标 synthetic，金额 Decimal/EUR；不涉及真实采购、库存变更或第三方 API。原 READ-only / synthetic:no_op 约束对 Agent 工具仍然有效：工具清单不得注册 WRITE/APPLY，apply/模拟执行不暴露为模型工具，只能经受信任业务 API（/api/vn2/proposals*）调用；写入口由 VN2_EXECUTION_ENABLED 开关门控，默认关闭；此为显式边界更新，不得改名绕过。
模型 Key 只从进程环境读取，不写 .env、不打印、不落 input/result；provider 配置缺失或失败 fail-closed，不静默回退。
检索先授权，再排名；读取与后续模型上下文需重新核验引用；本地模型按 manifest 校验。P5A/P5B 已实现神经加载/推理失败显式降级 lexical，必须 degraded+强制 abstain，hits 不得冒充可引用依据；文档完整性等前置失败仍 fail-closed。
保留独立 Python/.venv；不复用旧 .env、会话、模型参数、DB 端口/卷。新 Compose 项目 enterprise-operations-platform，API 8017。
当前只支持单 API worker。取消协作式，重启中断不重放。
默认 OPS_EXECUTOR=aegis，使用 scripts.serve_stack 原生双进程启动；Aegis 统一调度/取消/状态/SSE，平台 Runtime workers=0。local 仅显式测试。Compose local-test profile 不代表容器 Aegis 主路径已接通。原 Harness 源码及 .venv 只读复用；服务凭据仅环境，不进入命令行/文件/日志。
后续业务金额用 Decimal/NUMERIC，明确币种与时间；不补零、不作因果归因、真实降本或全局最优声明。
任何部署、发布或删除操作应由维护者确认。
