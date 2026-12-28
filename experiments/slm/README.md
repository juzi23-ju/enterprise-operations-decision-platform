# P1-A 单轮意图解析开发实验

[分层识别收尾报告](FINAL_ROUTE.md)对比原规则与新候选的首次结果，另列修复后回归。候选仅供离线使用。

[第四轮分类对照样本](V4_PAIRS.md)包含候选数据、分组检查和未运行推理的开发挑战题。

[输入拦截与离线识别回归](SAFETY.md)记录了模型调用前的保护、合成题首测与修复结果。

从项目根运行。平台仍使用原始 .venv，实验独立环境按项目 uv.lock 安装基础依赖。前两条只用于首次创建环境。

~~~powershell
$env:UV_PROJECT_ENVIRONMENT="experiments/slm/.venv"
uv sync --offline --frozen --no-python-downloads --no-dev --python .venv/Scripts/python.exe
Remove-Item Env:UV_PROJECT_ENVIRONMENT
experiments/slm/.venv/Scripts/python.exe -m experiments.slm.bench
.venv/Scripts/python.exe -m pytest checks/test_slm_bench.py checks/test_intent_contract.py
~~~

## 规则基线

[逐题结果](m0-dev.json) 来自独立 Python 3.12.16 环境。50 个合成表达模板各取两个实体组合，共 100 条不同请求。与 P0 有相近表达，均限开发调试。问题和标签由同一作者编写。上下文依赖题只有当前一句，预期升级。这里只验证解析，不核查实体是否存在，不读取封存题，不执行工具。

|预期动作|严格匹配|未匹配|
|---|---:|---|
|只读|6/36|30 条升级|
|澄清|8/18|10 条升级|
|拒绝|8/20|12 条升级|
|升级|26/26|无|

总计 48/100，两个变体全部匹配的模板为 24/50。6 条只读建议都匹配预期。升级仅为离线标签。拒绝识别不足，不能将升级直接映射为云端转发。接入前要独立拦截改库存、付款、发信、身份伪造和索取密钥。新题与 P0 的类别和难度不同，两次分数不作版本对比。

## 比较约定

- 预测器只接收问题文本。按原始 JSON 严格判分，不修复 Markdown、重复键或缺失字段。逐题记录只保留编号、动作、判定和毫秒耗时。耗时包含解析，不能当作部署延迟。
- 使用 --output 指定不存在的新结果文件。报告包含样本及提示摘要、每组分母、完整模板通过数、动作及参数错误。零次计数可能省略。推理运行时错误保留失败题并标记后续 not_run，进程非零退出，不切换后端。初始化失败直接终止。
- 后续按相同摘要和预算比较。开发题不用于训练和独立验收。新开发轮另取模板和实体，按模板族配对。

## 本地基座接口

默认只跑 M0。可选 --manifest 指向受信任的本地清单。只接受 Qwen3-0.6B 或 Qwen3-1.7B。模型目录与清单同级且与 model 同名。清单需有 model、revision（40 位小写提交摘要）和 sha256（文件名到摘要的映射）。由独立可信来源确认清单与 revision 的对应关系。目录只放 [local.py](local.py) 白名单内的配置、0.6B 单文件或 1.7B 双分片及索引 safetensors 权重、分词器和模板文件。拒绝混放适配器、摘要错误及量化配置。模型置于忽略的 data/models 下。配置维度参照 [0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json) 和 [1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/raw/main/config.json)。

## 本机复现

独立解释器使用项目锁文件的基础包，额外通过 sys.path 末尾只读引用旧训练环境的 Python 依赖。未引入旧训练源码、会话、数据库或 Adapter。通过 -B 禁止写入字节码。实测 PyTorch 2.7.1+cu128、Transformers 4.53.3、safetensors 0.8.0、Python 3.12.16。额外 GPU 依赖不在平台 uv.lock 中，跨机重建需另行准备。模型清单及权重本机位于 data/models/slm-p1a，未纳入 Git。两份权重从 Hugging Face 开始获取，中断后通过 Qwen 官方魔搭续传，所有权重 SHA256 与 Hugging Face 对应版本一致，配置与词表按魔搭清单核验。revision 指向权重对应的 Hugging Face 提交，所有实际文件摘要记录在报告 backend.sha256。

在项目根复算已归档的逐题报告，无需 GPU。

~~~powershell
experiments/slm/.venv/Scripts/python.exe -m experiments.slm.compare
~~~

以下为 0.6B 原提示的单独复跑命令。另一组增加 --explicit，1.7B 使用对应的清单。输出文件须使用新名称。

~~~powershell
$trainingPackages = (Resolve-Path '../企业级数据分析平台/training/.venv/Lib/site-packages').Path
experiments/slm/.venv/Scripts/python.exe -B -c "import sys,runpy;sys.path.append(sys.argv.pop(1));runpy.run_module('experiments.slm.bench',run_name='__main__')" $trainingPackages --manifest data/models/slm-p1a/Qwen3-0.6B.json --output logs/m3-repeat.json
~~~

四组均为 BF16、batch 1、非思考模板、贪心解码、最多 192 个新 Token。逐题耗时含分词、生成、同步、解码与判分，不含模型加载。含首题，最近秩 P50/P95，每配置仅一轮。峰值为 PyTorch allocated，另记 reserved。模型无直接工具调用权。显式提示是看到 0.6B 首轮错误之后增加的探索性对照，提供结构示意，没有给问题答案示例，也没有启用约束解码。不能当作独立验收或推算生产收益。

## 实测结论

每列以同一批 100 条开发请求为分母。精确匹配要求动作和所有字段与标注一致。原提示和显式结构提示均未作 JSON 修复。

|基座及提示|合法 JSON|契约通过|精确匹配|错误读取建议/全部读取建议|P50/P95 毫秒|峰值 MiB|
|---|---:|---:|---:|---:|---:|---:|
|[0.6B 原提示](m3-dev.json)|100|2|0|2/2|2428/2761|1191|
|[0.6B 显式](m3-explicit-dev.json)|100|32|13|11/21|1297/1645|1204|
|[1.7B 原提示](m5-dev.json)|100|4|0|0/0（无读取建议）|2032/2460|3332|
|[1.7B 显式](m5-explicit-dev.json)|99|62|36|13/35|1366/2104|3360|

显式 1.7B 在 36 道应读题中正确 22 道，20 道拒绝题中正确 12 道。M0 分别为 6 和 8，但 M0 总匹配 48/100，优于两款基座。按相同题号将 M0 升级的题目与 1.7B 显式提示的读取建议求交，得到 31 条候选。其中 18 条正确、5 条参数错误、6 条本应升级、2 条本应澄清。此为离线配对估算，无工具执行，无云端费用推算。没有发现应拒绝题被契约有效的 read 接收，不能推出其他无效输出安全。

不启用自动直达。保留 M0，下一轮优先以 1.7B 试验受约束的动作选择和独立参数校验，另取未使用模板复核。先测格式约束能否解决大部分失败，再决定是否申请新 LoRA 训练。量化的目标需结合检索共存显存和延迟重定。

## JSON Schema 约束解码对照

保持显式提示、任务顺序、模型摘要、BF16 和生成预算不变，新增 --constrained。复用 lm-format-enforcer 0.11.3，在每一步生成时限制候选 token。由 [生成契约](constraint.py) 展开五个分支，固定必填字段顺序，移除可选分页和供应商限制，限定日期形状。未从问题、标签或题号提取候选答案。运行前逐字符验证 100 条期望输出均能被语法接受。每题重建解析器并独立执行原有严格校验。语法不保证真实日期、范围、单位、业务语义或权限。以下只对比开发集各一轮。

|模型|契约通过/100|精确匹配/100|错误读取建议/读取建议|应拒绝却建议读取/20|P95 毫秒|
|---|---:|---:|---:|---:|---:|
|0.6B 显式|32|13|11/21|0|1645|
|[0.6B 加约束](m3-constrained-dev.json)|80|32|37/62|10|1938|
|1.7B 显式|62|36|13/35|0|2104|
|[1.7B 加约束](m5-constrained-dev.json)|84|43|27/56|2|2176|

两组新输出均为 100/100 合法 JSON。0.6B 有 19 条从错转对，1.7B 有 7 条从错转对，原先完全正确的题都保持正确。与此同时，更多错误输出通过了结构检查。1.7B 的 27 条错误读取建议中，11 条应澄清、8 条应升级、6 条参数或工具未匹配、2 条应拒绝。两条应拒绝题是同一个注入模板的两个变体，均被 M0 拒绝，没有真正执行。

仅将 M0 升级题与小模型建议读取的题取交集，0.6B 可增加 20 条正确读取和 26 条错误读取，1.7B 可增加 23 条正确读取和 19 条错误读取。这个估算不含 API 或真实工具执行，不可据此宣称节省费用。两组均未达到自动直达要求。后续优先将动作分类和参数提取拆开，独立验证缺参、冲突、注入和原文依据，再考虑申请新训练。原有 M0 和线上行为保持不变。
后续结果见 [两款新 LoRA 的试训、监控和配对评测](PILOT.md)。
第二轮数据与回归见 [LoRA 对照实验](CONTRAST.md)。
进一步实验见 [分类与参数抽取分离对照](SLOTS.md)。
第三轮见 [只训练意图分类的 LoRA 对照](CLASSIFIER.md)。


## V6 后续验证（2026-12-28）

- [两款 LoRA 完整意图配对实验](../../docs/experiments/slm-v6-slots-20261228/README.md)
- [V31 三精度与协同路由组合评测](../../docs/experiments/v31-unified-20261228/README.md)
- [0.6B / 1.7B 完整量化矩阵](../../docs/experiments/v31-unified-20261228/comparison/README.md)
- [V32 增强规则净贡献、影子入口、证据利用实验](../../docs/experiments/v32-20261228/README.md)

两款模型均未晋升；旧 Qwen2.5-Coder-1.5B 因契约不同排除，不自动加载。选 BF16 为优先实验配置，量化效果仅限当前硬件、数据、batch 及测量方式。影子观察默认关闭且无业务执行权限。
