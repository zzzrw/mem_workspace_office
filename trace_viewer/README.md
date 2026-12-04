# Mem Trace Viewer

服务器端、只读的轨迹查看器。代码、页面和测试全部位于本目录，不修改 `src/mem_demo`、现有 CLI 或运行产物。

## 启动

在 direct180：

```bash
cd /home/zat/mem_workspace
.venv-workbench/bin/python -m trace_viewer --run runs/<run-id> --port 8767
```

在本机建立 SSH 转发：

```bash
ssh -L 8767:127.0.0.1:8767 direct180
```

浏览器打开 <http://127.0.0.1:8767>。服务默认只监听 `127.0.0.1`，不对外网开放。`8765` 和 `8766` 可能已有其他进程占用；当前默认使用 `8767`，冲突时改用 `--port`。

## 页面阅读顺序

1. **总任务**：instruction、task_id、领域、场景、操作、状态和步数。
2. **初始数据状态**：公开上下文、初始 observation、动作空间，以及按任务领域筛选的 WorkBench 初始 CSV 快照。
3. **每个 step**：
   - Actor 收到的 observation、memory、recent、action_space；
   - split_hg 的 recent 覆盖审计：实际保留条数、H/G 各自 cursor、min cursor，以及 recent 跟随的是哪一侧；
   - Actor 返回的 action 或协议错误；
   - Environment 返回的 STEP_RESULT；
   - H gate → `COMPRESS_H` → G gate → `COMPRESS_G` 按真实执行顺序分开展示；
   - 每个 gate 显示自己的 role、pending 步数/字符数、covered event id、概率、threshold 和决定；
   - 每次教师调用显示该角色的旧/新 H/G、公开 events、独立 pending、diagnostics，以及 `actions`、evidence_ids、confidence、write/KEEP/invalid；空 store KEEP 明确显示 `keep_on_empty_store`、原文保留和 cursor 未推进；
   - `memory_boundary` 分开显示 H/G trigger、outcome、pending 与 coverage cursor；某侧未调用显示 `not_called`，不显示成 KEEP；
   - 下一步的 `memory_consumption`：各角色提交是否真的进入后续 Actor 输入；
   - Jev `score_goal` 是 Memory 后的独立 G 诊断，与两个 gate 分开显示。
4. **结局**：finish 或 runtime_error；私有评测单独标记，不混入公开轨迹。

初始 CSV 是固定快照。中间数据库状态不是逐步重放出来的，必须结合该步的 `ACTION` 与 `STEP_RESULT` 阅读。

新版 split-H/G 的主链应能读成：

```text
Actor(t) input with committed H/G and raw transitions after min(H/G coverage)
  -> ACTION -> STEP_RESULT
  -> H gate -> COMPRESS_H -> commit/KEEP/invalid/not_called
  -> G gate -> COMPRESS_G -> commit/KEEP/invalid/not_called
  -> memory_boundary with independent H/G coverage cursors
  -> Actor(t+1) input with recent_coverage + memory_consumption
```

终止边界不走 Jev gate，只对仍有 pending 的角色调用教师；某侧可能 `not_called`。terminal 的 `feedback_consumed=false`，不能和在线已消费样本混为一谈。

## 证据边界

- **Public**：公开事件与公开上下文。
- **Input**：Actor/Memory/Jev 的实际输入。
- **Raw HTTP**：归档的原始请求与响应，属于私有调试材料。
- **Parsed**：提取文本、JSON/DSML 解析与最终校验结果。
- **Reasoning / Private evaluation**：默认折叠，不属于公开证据，也不能自动作为 Memory `evidence_ids`。
- 当前批次若没有 Memory 或 Jev 事件，页面会明确显示“未产生相应活动”，不会补造空调用。

## 数据格式

viewer 同时识别两种只读布局。

统一布局（当前生产格式）：

```text
<run>/
  config.json
  tasks.json
  logs/{driver.log,progress.jsonl}
  tasks/task-NNN/task.json
  tasks/task-NNN/attempt-N/step-NN/<seq>-<role>.json
  evaluation/task-NNN.json
  reports/{index.md,usage.json,summary.md}
```

每个调用文件保存实际 `request`、`response.raw`、`tokens`、`parsed` 与 `commit`。`*.repair-N.json` 明确标为离线修复，不进入在线消费链。残留 `state="sent"` 会显示为中断证据。

旧批次布局继续只读兼容：

```text
<run>/
  manifest.json
  public/task-NNN/{task.json,events.jsonl,nodes.json,provenance.json}
  restricted/task-NNN/{trace.jsonl,attempt.json,api/*.json}
  private-evaluation/task-NNN/result.json
```

旧 `case-*/events.jsonl` 布局不在支持范围。

## API

```text
GET /api/run
GET /api/task/<task_key>
GET /api/task/<task_key>/data/<table_key>?offset=0&limit=50&q=...
GET /api/task/<task_key>/api/<call_key>
GET /
GET /app.js
GET /style.css
```

统一布局的 `call_key` 由 attempt、step 和文件名组成，因此不同 attempt 中重复的 `00001-actor.json` 不会冲突。服务端只返回索引中白名单化的任务、表、API 文件；不接受任意路径。所有响应为 `no-store`，缺少凭据和绝对服务器路径。

## 测试

```bash
.venv-workbench/bin/python -m unittest discover -s trace_viewer/tests -v
```

测试覆盖旧批次发现、统一布局 attempts/repairs/`sent`、完整请求响应与 token/commit 读取、H/G 独立 gate、真实页面顺序、HTTP 路由、路径穿越拒绝、只读限制和静态资源。
