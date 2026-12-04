# API 记忆 Demo

工作区：direct180 `/home/zat/mem_workspace`。Actor 决定行动，Memory 小模型写 H/G，判断模型（Jev/Clef）判断压缩时机及可选的 G 诊断，WorkBench 执行工具并评分。本项目只做推理框架，不包含 SFT/RL。

## 代码布局

以代码的归属划分目录，不按某一次实验复制一套完整项目：

| 路径 | 放什么 | 不放什么 |
| --- | --- | --- |
| `src/mem_demo/` | 数据集无关的运行时、记忆逻辑、CLI、provider 客户端与共享协议 | benchmark 的特定任务或官方评分实现 |
| `src/mem_demo/benchmarks/<name>/` | 某个 benchmark 的 adapter、任务映射及安全检查 | 官方源码的副本、一次性运行结果 |
| `scripts/<name>/` | 某个 benchmark 的选题、运行、只读报告入口；历史复现脚本可在明确标记的 `legacy_*/` 下保留 | 原始运行数据和密钥 |
| `tests/<name>/` | 该 benchmark 的契约和集成测试；共享测试辅助仍放 `tests/helpers.py` | 依赖私有 run 才能运行的默认测试 |
| `upstream/<project>/` | 每个上游项目一个固定版本的独立 checkout，记录 commit 和来源 | 我们自己的适配器或对上游的就地改动 |
| `configs/` | 可提交的无密钥示例与默认配置；本地密钥配置按忽略规则保存 | 真实凭据与运行日志 |
| `runs/<run-id>/` | 一次运行的选题清单、日志、trace、API 记录、私有评分和报告，默认不提交 | 正常维护的源码和公共入口脚本 |

新增 benchmark 时，先固定上游版本与许可证，再按需新增 `benchmarks/<name>/`、`scripts/<name>/`、`tests/<name>/`；只把可跨数据集复用的接口放进核心。用临时小样本验证 adapter 和官方 scorer，明确哪些运行需要额外确认（API 成本、Docker 资源或副作用），再保存独立 `runs/<run-id>/`。不要把官方适配器/评分代码直接放在核心包根目录，也不要把不同 benchmark 的评分文件混用。

现有 `upstream/WorkBench/` 是唯一固定版 WorkBench checkout，供运行时、测试及后续离线官方评分共用；旧重算报告仍保留当时独立 scorer checkout 的历史来源，不得回写。具体扩展规则见 [开发约定](docs/development.md)；服务器本地运行索引见 `runs/README.md`（该文件被 Git 忽略，可能不存在于新 clone）。

## 安装与检查

使用已建立的 `.venv-workbench`（Python 3.12.13）；依赖固定在 requirements-workbench.lock。上游 WorkBench 固定版本与来源见 [docs/provenance.md](docs/provenance.md)。

```sh
cd /home/zat/mem_workspace
.venv-workbench/bin/python -m pytest -q tests
.venv-workbench/bin/python -m mem_demo.cli list-tasks --config configs/workbench-api.example.json
.venv-workbench/bin/python -m mem_demo.cli check-config --config configs/workbench-api.example.json
```

check-config 不发 API 请求、不创建运行产物。framework_ready 检查框架，run_ready 另外要求明确任务、模型和凭据；两者均不证明真实服务已经可用。

## 接入真实 API

复制示例为 Git 忽略的 `configs/local.json`，填写 Actor/Memory 根 URL 和固定模型名，选择少量 task_ids。base_url 不附末尾 /v1。凭据写在同目录、Git 忽略的 `configs/credentials.local.json`，名称与各角色的 api_key_env 一致；也兼容环境变量，非空环境变量优先。不要把密钥值写进会复制到运行记录的模型配置。

```sh
.venv-workbench/bin/python -m mem_demo.cli run --config configs/local.json
```

当前服务组合见 [docs/api-setup.md](docs/api-setup.md)：Actor/Memory 使用 Bob API 的 `deepseek-v4.1-flash`，接口为 Chat Completions；判断模型仍为 Cloudflare Clef。角色格式由 `api_format` 和 `api_path` 显式选择，缺配置会报错。

当前 `configs/local.json` 已配置该端点。直接在 Git 忽略的 `configs/credentials.local.json` 中填写 `BOB_API_KEY` 和 `CLOUDFLARE_API_TOKEN`；CLI 自动读取，无需 export/source。空模板见 [configs/credentials.example.json](configs/credentials.example.json)。`configs/workbench-clef.example.json` 保留为旧 Responses + Clef 回归夹具，其中 `AINET_API_KEY` 和明文 HTTP 设置不用于当前部署。

示例选择 `compression_policy=jev`：每次工具执行后，在达到最小累积步数和检查间隔时让 Jev 判断；概率达到阈值才调用小模型。判断失败或拒绝时保留全部近期历史；任务结束后不再压缩。原固定间隔策略 `interval` 保留，旧配置默认采用它。G 的压缩后诊断由 jev_g_score_enabled 独立控制。

G teacher 当前使用 ledger-v2：`WRITE_G.value` 是 canonical predicate ledger，runtime 确定性渲染 Actor 可见的 UNRESOLVED/DONE；未完成的 UNRESOLVED 永不截断，超总预算时先去掉 DONE evidence、仍超出才折叠为计数摘要。历史 G replay 需要时先从 `configs/g-ledger-replay-v2.example.json` 复制一个 Git 忽略的 `*.local.json`，再传给 `scripts/replay_g_prompt.py`；replay 只用于迁移验证，不是正式在线 SFT 样本。配置文件取舍见 [configs/README.md](configs/README.md)。split_hg 的 Actor 与 Jev gate 使用 `split_recent_cap=12` 的尾部窗口；模型输入层还会做 L0 无损投影（Actor 去重 before、gate 去重 observation/result、教师 pending 改 events 指针），gate 另有字符 cap、请求体硬护栏和连续错误强制 flush。H/G 教师与 score-G 复用 `max_request_body_chars` 护栏：超限时只在模型输入副本中截断长消息并收窄事件窗口，canonical trace 不变。投影、降级与 fallback 均写入调用记录/attempt trace，详见 [docs/split-hg-design.md](docs/split-hg-design.md) 和 [docs/parameters.md](docs/parameters.md)。

split_hg 的 KEEP 是三值审计语义：`keep_valid` 表示非空 store 已覆盖 pending 并推进 cursor；`keep_after_invalid` 是无损保留的失败审计；`keep_on_empty_store` 表示教师返回了合法 KEEP，但生产侧不允许空 store 断言已覆盖原文，因此保留 pending 和 Actor recent。后者进入 `audit_only`，不是协议失败，也不混入主 SFT 集。

提示词参考、实际判定标准和失败行为见 [docs/jev-compression.md](docs/jev-compression.md)，全部参数见 [docs/parameters.md](docs/parameters.md)。

## 测试与运行记录

`tests/test_provider_config.py` 还覆盖 Responses + Cloudflare Clef 的完整 CLI/WorkBench 接线、等待后触发压缩及运行产物。这里的模型响应来自本地模拟服务，不能作为真实模型效果。

独立 smoke 入口已合并到自动测试。`tests/workbench/test_offline_cli.py` 使用本地 HTTP 假服务，在官方 WorkBench 合成数据上检查 full/window/hg 及 Jev 触发分支，覆盖 CLI 输出和官方评分。结果用于验证接线，不代表模型能力；模拟服务位于 tests/helpers.py，不随应用源码安装。fake 小环境仍用于快速检查通用循环和错误分支。

```sh
.venv-workbench/bin/python -m pytest -q tests/test_compression.py tests/workbench/test_offline_cli.py
```

真实运行写入 `runs/<run_id>/`：config、metadata、summary，以及每例的 events.jsonl、private-result.json。官方参考答案和评分不进入任何模型请求。记录可能含业务内容；只对已知凭据字面值脱敏，不自动匿名化所有数据。旧运行证据保留，新的集成测试产物由 pytest 放进临时目录。

想看每次 API 真实返回时，在运行配置顶层设置 `"record_api_calls": true`（默认 false）。每题会多出 `api-calls/000001-actor.json` 等文件，按三路实际 HTTP 尝试顺序编号，保存请求、脱敏原始 HTTP 正文、便于展开的响应 JSON、提取/过滤文本和解析结果；失败与重试也记录。字段说明、隐私边界见 [docs/response-diagnostics.md](docs/response-diagnostics.md)。该开关只增加记录，不启用 thinking 过滤或改变解析协议。

Actor 采用逐轮单动作提示词，设计、版本与实测限制见 [docs/actor-protocol.md](docs/actor-protocol.md)。 当前服务接口的故障定位和复现证据见 [docs/provider-diagnosis.md](docs/provider-diagnosis.md)。

Actor/Memory 响应失败会在每题 trace 中记录阶段、错误码、响应完成/截断状态，以及经过脱敏和长度限制的最终文本；说明与排除字段见 [docs/response-diagnostics.md](docs/response-diagnostics.md)。

模块关系和统一接口见 [docs/interface-design.md](docs/interface-design.md)，扩展约定见 [docs/development.md](docs/development.md)，验证命令与限制见 [docs/status.md](docs/status.md)，当前范围见 [GOAL.md](GOAL.md)。适配器只支持顺序运行。

生产式 split-H/G 批量采集使用 `python -m mem_demo.production`。选题支持 `batch4` 与全量 690 的 `full`，新批次可用 isolated 三目录布局；每题 120 次 API 预算跨 attempts 累计。命令、目录契约、效果/leaderboard 报表定义见 [docs/memory-production.md](docs/memory-production.md)。
