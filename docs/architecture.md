# 运行路径与模块职责

~~~mermaid
flowchart LR
  U[Browser / API client] --> A[Authentication and tenant scope]
  A --> P[Operations API]
  P --> H[Aegis sidecar: queue, run, SSE]
  H --> R[Platform runtime / model]
  R --> T[Authorised READ tool router]
  T --> K[Evidence retrieval / applicability gate]
  T --> D[Deterministic replenishment / procurement]
  K --> V[Citation validation / abstention]
  D --> V
  V --> H
  H --> U
  P --> C[Confirmed proposal and independent approval]
  C --> G[State version and CAS / simulated execution]
  K --> S[(SQLite or PostgreSQL RLS)]
  D --> S
  G --> S
~~~


| 路径 | 入口与职责 | 验证边界 |
|---|---|---|
| 登录与请求 | [main](../operations/main.py) → [请求限制](../operations/request_limits.py) → [身份](../operations/security.py) | 仅服务端上下文决定租户和操作者 |
| 任务 | [双进程启动](../scripts/serve_stack.py) → [调度](../operations/dispatch.py) → [执行](../operations/runtime.py) | Aegis 负责状态、取消与 SSE，平台不另起执行线程。取消为协作式，重启不重放 |
| 工具 | [工具注册](../operations/tools.py) → VN2 / 采购 | 权限、作用域和参数由服务端校验。模拟执行单独走受信 API |
| 检索 | [知识库](../operations/knowledge.py) → [排序](../app/knowledge/ranking.py) 或 [离线推理](../operations/neural.py) | 先鉴权再排序，引用前复核。神经推理失败时词法结果标记降级并强制弃答 |
| 诊断 | [探针](../scripts/probe_aegis.py) → [HarnessBridge](../operations/harness.py) | 保留独立连通性检查。探针通过不能证明主调度链路健康 |
| 持久化 | [SQLite](../operations/storage.py) | 显式限定租户和身份；默认 SQLite，PostgreSQL 可选 FORCE RLS，仍为单 API worker |

唯一 ASGI 入口为 `operations.main:app`。[app](../app) 仅保留工具契约、脱敏与泄漏检查、排序函数。[脚本](../scripts) 包含维护、离线测量和诊断入口，部分只在显式运行时生效。[开发评测](../evaluation) 与在线知识库隔离。

[API 与策略测试](../checks) 及 [前端测试](../tests/ui) 验证行为契约。浏览器测试使用合成环境，外部模型质量与调度吞吐另见[实验记录](../BENCHMARKS.md)。
