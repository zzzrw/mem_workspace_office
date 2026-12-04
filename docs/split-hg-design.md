# 在线步间 Memory 教师：split-H/G 数据生产设计

日期：2026-11-20。本文记录已经确认的实现决策；只采集教师数据，不训练，不接在线 verifier/REPAIR。

## 1. 目标与数据单元

目标是采集“在线步间 Memory 管理器”的 SFT 教师数据：Actor 执行一步并收到环境结果后，Jev 判断是否触发 Memory 更新；触发时教师读取截至该边界的公开历史，分别管理 H 与 G；提交后的记忆实际进入下一次 Actor 调用。

关键因果链：

```text
Actor(t) input: H(t-1), G(t-1), capped tail of transitions after min(H/G coverage)
-> Action(t)
-> Environment STEP_RESULT
-> H gate
-> COMPRESS_H input/output/commit or not_called
-> G gate (sees current valid H)
-> COMPRESS_G input/output/commit or not_called
-> independent H/G coverage cursors
-> Actor(t+1) input: committed H/G, capped tail of transitions after min(H/G coverage)
```

样本单元是一次教师调用，而不是整个 episode 或事后挑选的边界：

```text
sample_id = (task_id, step, role)
role in {compress_h, compress_g}
```

每条样本保存输入快照、角色自己的 trigger、raw 输出、解析/校验结果、提交结果、consumed、repaired 和 keep_kind。报表按 case/step 聚合展示，但 H/G 的 gate 时点、pending 和 outcome 可以不同；某侧未调用记为 `not_called`，不是 KEEP，也不是 invalid。同一步的 H/G 样本在审核包中共享前缀，但不按两个独立任务计数。

## 2. 为什么 split-H/G

后续 RL 将为 H 管理和 G 管理提供不同 reward：H 使用程序化一致性检查和只变 H 的分支对照；G 使用 `jev.score_goal` 和 criteria 覆盖。SFT 冷启动策略必须与后续 RL 的决策结构一致，否则需要重采。

这是对上游 LDSMC “一次调用可同时 WRITE_H/WRITE_G”的有意偏离，不是实现漂移。配置保留：

```json
{"memory_call_mode": "joint" | "split_hg"}
```

`joint` 只用于上游对照和消融；batch1 存档以及任何与上游比较均视为 `joint`。本批在线采集固定 `split_hg`。

## 3. 调用顺序与输入

固定执行顺序为：

```text
H gate -> COMPRESS_H -> G gate -> COMPRESS_G -> G score
```

两个 gate 分别读取各自 store 的 pending。G gate 在 H teacher 之后执行，因此看到 H teacher 本次已提交的最新生效 H；若 H 未调用或校验失败，则看到旧 H。G 的执行顺序不表示它的压缩时机依附于 H：G gate 仍可使用自己的最小 pending 步数、检查间隔和 Jev 判断结果。

### 3.1 COMPRESS_H

输入：

- 公开任务；
- 旧 H；
- 旧 G；
- 边界前完整公开事件 E；
- H 自己从 `h_covered_seq` 之后开始的 pending；
- diagnostics（触发原因、step、pending 统计、covered event id）。

输出只允许 `WRITE_H` 或 `{"actions":[]}`。H-call 读取旧 G，但不得复述 G。

### 3.2 COMPRESS_G

输入：

- 公开任务；
- 旧 G；
- 新 H（若 H-call 校验并提交成功，否则使用旧 H）；
- G 自己从 `g_covered_seq` 之后开始的 pending；
- G gate/diagnostics。

输出只允许 `WRITE_G` 或 `{"actions":[]}`。

G-call 可以把本次新 H 作为输入文本阅读，但其 `evidence_ids` 仍只能引用 E 中的公开事件：`INITIAL_OBSERVATION`、`ACTION`、`STEP_RESULT`。不得引用 `MEMORY_UPDATE`、旧记忆或另一次调用输出。

## 4. 输出协议与校验

schema_version=2，native actions：

```json
{
  "actions": [
    {
      "op": "WRITE_H",
      "value": "...",
      "evidence_ids": ["evt_..."],
      "confidence": 0.8
    }
  ]
}
```

`{"actions":[]}` 是合法的 KEEP 输出。每次调用最多一个动作，角色只允许自己的 op：H-call 只允许 `WRITE_H`，G-call 只允许 `WRITE_G`。

逐调用独立校验：

- op 属于本角色允许集；
- value 非空字符串；
- H 预算 1200 Unicode 字符，G 预算 900 Unicode 字符；
- evidence_ids 非空、去重、全部存在且属于当前公开 E；
- 禁止引用 `MEMORY_UPDATE`；
- confidence 为有限数值且位于 `[0, 1]`。

confidence 是生产侧附加检查：上游 prompt 要求输出但上游 `core.py`/`trace.py` 不校验；本项目只做范围校验，不设阈值拒收。`config.json.prompt_versions` 与生产侧校验配置记录该附加检查。

H/G 预算保持字符单位。约 3.3 chars/token 的实测换算只用于论文报告，不改变运行时预算。

## 5. 提交语义与 KEEP 三值

每个调用独立提交：

- H-call 有效：更新 H store，写一条 `MEMORY_UPDATE(op=WRITE_H, call="h")`；
- G-call 有效：更新 G store，写一条 `MEMORY_UPDATE(op=WRITE_G, call="g")`；
- 一侧无效只影响该侧 store；另一侧有效结果照常提交。

H 与 G 不共享 pending 或清空条件。每个角色维护独立的 `covered_seq` / `covered_event_id`：

- H 的有效 WRITE 或非空 store 上的有效 KEEP 只推进 H cursor；
- G 的有效 WRITE 或非空 store 上的有效 KEEP 只推进 G cursor；
- store 为空时，空 actions 仍是合法 KEEP，但不推进该侧 cursor，原始 pending 保留；
- H invalid/未调用不推进 H，但 G 仍可按自己的 gate 和校验结果提交并推进；
- G invalid/未调用也不会回滚 H 的有效提交。

两条 pending 事件流可以重叠，但因为覆盖点可能不同而长度不同。只有某角色自己的 WRITE，或非空 store 上的 KEEP，才把该角色的 pending 视为已覆盖；invalid 和无推进的 guarded KEEP 都无损保留该角色 pending。

KEEP 采用“每次调用一条带 call 标记的 MEMORY_UPDATE”：

- store 非空、有效空 actions：`keep_kind="keep_valid"`，推进该角色 cursor；
- store 为空、有效空 actions：`keep_kind="keep_on_empty_store"`；仍 `valid=true`、`outcome="keep"`，事件照常写出，但 `coverage_advanced=false`，pending 与 Actor 可见原文保留；
- 当前调用校验失败：记录审计事件 `keep_kind="keep_after_invalid"`，但不把无效输出伪装成有效 KEEP，不修改对应 store，不清 pending；
- 双 keep：两个角色各按自己的 store 状态记录 `keep_valid` 或 `keep_on_empty_store`，分别 `call="h"` 和 `call="g"`；
- H 有效而 G 未调用或无效：H 可提交并推进 H cursor；G 记录自己的 gate 状态，若调用失败则 `keep_after_invalid` 且 G pending 保留；
- 某侧未调用：该侧没有 MEMORY_UPDATE，也没有 KEEP；审计中记为 `not_called`；
- 不允许用一条无 call/keep_kind 的笼统 KEEP 合并不同结局。

空 store 守卫的理由是：KEEP 的语义是“当前 store 已覆盖其 cursor 之后的所有公开事件”，空 store 无法作出这一覆盖断言。此时让 KEEP 推进 cursor 会把原文撤出 Actor 视野，却没有对应记忆承接。守卫只影响 cursor；教师输出、valid 与 KEEP 审计事件均完整保留，样本自动进入 `audit_only`，不是协议失败。

三者分工固定：

- **gate wait**：由 Jev 判断现在是否值得压缩，不推进 cursor；
- **KEEP**：教师声明当前 store 已覆盖 pending，非空 store 上可推进 cursor；
- **empty-store guard**：生产侧拒绝不可信的覆盖断言，记录 KEEP 但不撤原文。

代价是空 store 且持续 KEEP 时，该角色 pending 与 Actor recent 会随步数线性增长；当前上限由 `max_steps=20` 约束，本阶段接受该成本，不增加 `actor_recent_cap`，也不为 G 播种 reset 文本。

## 6. Prompt 固定与角色契约

上游 `ldsmc/prompt.py` 的 `SYSTEM` 正文逐字复制进仓库：

- 源文件 SHA256：`95d37ad96040587aa44967ca899329d7822891369ecfe999d29fbe38dd4b498e`
- SYSTEM 正文 SHA256：`839b57d7f317e1bbe08d149c73e207b8689b70bc9b83294b8a1b7cee30804cee`
- 字符数：4510

保留搜索完备性、substitution、non-restatement、evidence-backed gaps 等全部 LDSMC 语义规则。只在正文之后追加角色契约段，形成 `COMPRESS_H` 与 `COMPRESS_G`：

- 本调用只管理 H 或 G；
- 另一 store 由独立调用管理；
- 不得复述另一 store；
- 只输出本角色 op 或空 actions；
- G 输入中的 H 是本边界刚更新的版本。

### 6.1 G canonical predicate ledger（ledger-v2）

`WRITE_H.value` 仍是字符串；`WRITE_G.value` 是完整 predicate ledger 对象，而不是 Actor 可直接阅读的 Markdown：

```json
{"predicates": [
  {"id": "due_date", "statement": "task due date equals next Friday",
   "status": "unverified", "detail": "2023-12-01 and 2023-12-08 are plausible",
   "evidence_ids": ["evt_00010"]}
]}
```

`predicates` 是完整 snapshot，不是 patch。`id` 必须短小、稳定且在本 ledger 内唯一；`status` 只允许 `unverified / verified / failed / blocked / unverified-substitution / not_applicable`。`not_applicable` 同样需要公开 evidence。predicate 级 evidence 与 action 级 `evidence_ids` 必须严格相等，且只能引用 `INITIAL_OBSERVATION`、`ACTION` 或 `STEP_RESULT`，不能引用 `MEMORY_UPDATE`。

ledger-v2 移除了 `predicate.display`。理由是 `statement` 已经是 Actor 可读事实，旧 `display` 与它高度重复，而 `_render_done` 本来也只是使用 `display or statement`；保留该字段会增加教师输出量和思考量，却没有增加信息。旧 batch 中的 `display` 仍由 trace viewer 只读展示为 legacy 字段，不迁移、不改写。

教师只维护 canonical ledger，不决定 Actor 看到的完成摘要。runtime 的 `render_g(ledger)` 按 status 确定分区：`unverified / failed / blocked / unverified-substitution` 进入 `UNRESOLVED`，`verified / not_applicable` 进入 `DONE`。没有未完成项时固定渲染 `UNRESOLVED\n- None.`；每个 bullet 的 evidence 只在末尾出现一次。实际注入 Actor 的 `memory.g` 始终是 render 后的文本，`memory_sources.g_ledger` 保留 canonical ledger。

900 字符预算按 render 后的 G 计算，同时记录 ledger 原文字符数。若仅 `UNRESOLVED` 已超过预算，提交以 `g_unresolved_over_budget` 拒绝，旧 ledger 与全部 pending 无损保留；不截断 obligation，也不自动切换分页协议。只有 `DONE` 导致超预算时使用两级降级：先去掉 DONE 项的 evidence 后缀但保留 statement（`done_compaction=drop_evidence`），仍超预算才改成数量摘要（`done_compaction=count`）。UNRESOLVED 始终完整保留。教师 prompt 不要求估算 rendered 字符数；它只需要就地约束 statement/detail 长度，并知道 runtime 会完整保留 UNRESOLVED、优先降级 DONE。

ledger-v2 同时加入机械规范化层，固定顺序如下：

1. 顶层除 `actions` 外的 key 丢弃，逐项记录 `drop_<key>`；例如 provider 回显的 `type=json_object` 记为 `drop_type`；
2. `value` 是可解析为对象的 JSON 字符串时解开一层，记录 `value_string_to_object`；
3. `value` 顶层多出的 `evidence_ids` / `confidence` 在 action 缺失时提升到 action，记录 `lift_*_from_value`；其他多余 key 丢弃，记录 `drop_<key>`；
4. action 缺 evidence 且 predicate evidence 并集非空时，机械填入并记录 `derive_evidence_union_from_predicates`；
5. confidence 缺失不猜测，只记录 `confidence_missing`，随后仍按 schema 拒绝。

该层只搬运字段、去嵌套、丢弃顶层与 value 内多余 key；不修改 predicate 的 id/statement/status/detail/evidence，不新增或删除 predicate，不推断语义。规范化之后仍完整执行 shape、公开 evidence、union 一致性和 renderer budget 校验。每条调用记录 `normalized` 与 `normalization_notes`；高触发率表示 prompt 仍需收紧，不能视为常态。

全称量词审核是离线规则，不是在线拒收：`statement` 含 `all / every / each / 全体 / 每个` 等词，而证据文本没有体现枚举时，检查结果加入 `review_flag=universal_quantifier_unenumerated`，进入 `reports/review-flags.json` 人工审核包，不改变 `machine_eligible`。机器检查通过只保证结构、公开 evidence 边界与预算，不证明 verified 内容正确；ledger 结构可以防止 DONE prose 吞掉未完成项，但不能自行证明“发给 every attendee”确实覆盖了全部对象。

previous-G ledger 审计同样只在报表阶段运行。对每个带 `previous_g_ledger` 的在线 G 调用，按 predicate id 比较旧未解决项与新 snapshot：旧 id 消失记 `unresolved_id_dropped`；新状态变为 `verified / not_applicable` 且新 evidence 是旧 evidence 子集时记 `status_upgraded_without_evidence`；statement 经 NFKC、大小写、空白和尾部标点归一化后变化时记 `unresolved_statement_rewritten`。批次同时统计旧未解决 id 在新 ledger 中的保留率。所有标记进入 `reports/review-flags.json`，逐调用明细与批次统计进入 `reports/g-ledger-audit.json`，不改变在线提交、`consumed` 或 `machine_eligible`。这些规则只能提示结构风险，不能证明新 ledger 的解释语义正确。

该格式/G 协议版本为 `ldsmc-system@839b57d7+split-hg-ledger-v2`；H system prompt 内容和 SHA256 均不变。H/G gate prompt 分别为 `jev-refresh-h-v1` / `jev-refresh-g-v1`。`config.json.prompt_versions` 在 H/G 两个教师条目下分别记录当前版本与完整 system SHA256：

- `COMPRESS_H_SYSTEM`：`013e197bd69589d9a4d36664b377f2641a01c25439973ecbfbac493b49d1de9f`
- `COMPRESS_G_SYSTEM`：`ab307e7fc01ce4e40543f9dfb2cc7c9088354ed457b55714a921c73d050e7f7a`

Memory 生成输出额度在 `configs/local.json` 从 4096 提高到 12288，作为 ledger 思考量的安全网；Actor 输出上限不变。replay 工具使用独立的 `--config`，需要复现时从 `configs/g-ledger-replay-v2.example.json` 创建私有本地副本，不再从 batch3 的 run config 继承模型或输出预算。

`LDSMC_SYSTEM` 正文与 SHA256 均不变。生产代码不得依赖本机 Notebook 路径。

batch1/batch3 的旧 G prose、v5 replay 和 ledger replay 是不同协议产物：前两者只读兼容或作对照，不迁移、不覆盖、不混入正式主数据集。ledger replay 使用历史旧 run 的公开前缀，但旧 G 文本只是 `bootstrap_from_text=true` 的迁移上下文，不是 evidence，也不构成正式在线 SFT 样本。

## 7. Runner 与日志

Runner 的 Memory 分支按 H gate -> H teacher -> G gate -> G teacher -> G score 执行。日志可以复用 `memory_input` / `memory_candidate` / `memory_error` 事件名，但必须带：

```json
{"role": "compress_h" | "compress_g"}
```

这一选择统一用于 trace、viewer 和报表，不使用 `_h`/`_g` 文件后缀作为第二套约定。

每次调用至少记录：

- `compression_check_input` / `compression_decision`: 分别带 `role`、`store`、该角色 pending 统计与 covered event id；
- `memory_input`: 实际模型输入、旧/新 H/G 视图、公开 E、该角色 pending、diagnostics；
- `memory_candidate`: parsed actions、raw text、validation、commit、keep_kind；G call 另记录 `previous_g_ledger`、`teacher_g_ledger_raw`、`g_ledger`、`rendered_g`、`unresolved_count`、`done_count`、`rendered_chars`、`unresolved_chars`、`ledger_chars` 与 `done_compaction`；
- `memory_error`: provider/parse/validation 诊断；
- `MEMORY_UPDATE`: 已提交 store 变化或 KEEP 审计；
- `memory_boundary`: `h_trigger/g_trigger`、`h_outcome/g_outcome`、各自 pending 步数与 coverage cursor；
- 下一条 `actor_input.memory`: 验证各角色提交是否被后续 Actor 实际消费；
- 每条 `actor_input.recent_coverage`: 记录 `length`、`uncovered_length`、`cap`、`truncated`、`h_covered_seq`、`g_covered_seq`、`min_covered_seq`，核对 Actor 实际原始历史窗口与未覆盖总量。

`consumed` 的判定是下一条 `actor_input.memory` 是否包含本次提交结果；仅当后续 Actor 实际读取时为 true。

### 7.1 Actor recent 与 gate 的有界窗口

split_hg 下 Actor 的原始历史视图为：

```text
uncovered = transitions[min(h_covered_seq, g_covered_seq):]
recent = uncovered[-split_recent_cap:]
```

Actor 每步可见的输入因此是“H/G 记忆 + 尚未被两侧共同覆盖的原始 transition 尾部”。`split_recent_cap=12` 是不改 cursor 的条数护栏：当 H 或 G 长期 gate wait 时，Actor 只读取尾部 12 条，两侧 Jev gate 也只读取各自 pending 的尾部 12 条，教师仍读取完整 pending 与公开事件前缀。`recent_transitions` 只用于 window 模式，在 split_hg 下不生效。

这里先取 min 而不是 `h_covered_seq`。H 与 G 是不同侧面的有损摘要：H 管执行事实，G 管目标结构与未完成项。min 让原始窗口的起点由两侧共同覆盖点决定；随后只保留未覆盖集合尾部，避免慢侧 cursor 让 transition 条数线性增长。截断是显式审计事件，不是静默删除：`recent_coverage.uncovered_length`、`cap`、`truncated` 与 `compression_decision.pending_truncated` 共同说明该步为何看不到更早原文。

这个 cap 限制条数，不限制单条 transition 中 `before/result` 消息本身的字符数或 token 数，因此不等价于请求大小硬上限。batch3 离线重算中 Actor recent 与 gate pending 的最大条数都是 8，`cap=12` 的截断步数为 0；task-022 的 gate-G 仍然依次达到 1009、16040、30769 tokens，随后 HTTP 400。该事故的单条 observation/result 体积放大问题在本轮没有闭环，dry-run 必须把 `gate_pending_chars` 和真实输入 token 作为独立验收项。

对 batch2 的 30 个 case、99 个 `actor_input` 做离线重算（零 API）：

| 指标 | min cursor | 旧固定窗口 |
| --- | --- | --- |
| 平均长度 | 0.46 | 0.61 |
| 中位数 | 0 | 0 |
| 最大长度 | 3 | 3 |
| p90 | 2 | 2 |

其中 `min > 固定窗口` 和窗口超过 `recent_transitions=5` 的步数均为 0；确定性丢失和不可验证丢失均为 0。batch2 使用 schema v2 共享 pending，`h_covered_seq == g_covered_seq`，所以 min 在这批历史数据上退化为同一个 cursor。以上数字只能说明该改动没有在旧数据上增加上下文，不能代表 v3 两侧独立 gate 分叉后的真实窗口分布；必须在 dry-run 中继续记录并核对。

### 7.2 L0：canonical 无损，模型输入投影去重

落盘的 transition、events 与 `{action, before, result}` 仍保持完整，viewer 仍可还原原始轨迹；只有构造模型请求时才调用共享的 `src/mem_demo/input_projection.py`。这一层有三个消费者：

- Actor：`i>0` 的重复 `before` 在投影中省略，首条 `before` 保留；正文仍可从 events 的 `INITIAL_OBSERVATION` / `STEP_RESULT` 还原。
- gate：除相同 `before` 去重外，当前 `observation` 与 pending 末条 `result` 相同时只保留一份；再按 `gate_message_char_cap` 截断单条消息并记录截断数。
- teacher：pending 改为保留 `action`、`error`、`event_ids` 与 `content_ref="events"` 的指针；完整公开 events 始终同时传入。只有显式测试参数 `keep_last_full` 才会保留末尾若干条完整正文。

投影不改变 prompt 正文，也不改变 H/G 预算、evidence 校验或提交事务。每次真实调用记录 `projection` 与 `body_chars_before/after`；attempt 下的紧凑 `trace.jsonl` 另外保存 gate 决策、边界、消费、错误等不依赖 HTTP 调用的审计事件，便于解释“没有发生调用”的 fallback。

### 7.3 L1：gate 与教师请求体护栏

gate 只需要概率，不需要逐字复述长消息。`gate_message_char_cap=1000` 是单条消息内容的尾部截断上限；超限会累计 `truncated_messages` 与 `truncated_chars`。请求体构造完成后再检查 `max_request_body_chars=100000`：先按确定性顺序将 gate message cap 减半，仍超限才清空 `keep_last_full`，每次降级写入 `degradation_notes`。Actor 正文不加 cap，只共享 L0 去重收益。

H/G 教师和 score-G 复用同一个 `max_request_body_chars=100000` 护栏，但降级只作用于模型输入副本。常规情况下教师读取完整公开 events；请求超限时先把 events 内每条长消息确定性截断（初始 8,000 字符，仍超限则反复减半），记录 `truncated_messages`、`truncated_chars` 与 `degradation_notes`。仍超限时只保留该边界 pending 指针引用的 event IDs、events 首两条和末两条窗口，记录 `selected_event_count` 与 `dropped_event_count`。若最低降级仍超限，不发出超限请求：H/G 教师记录 `TeacherBodyGuardExceeded`，score-G 记录 `ScoreGoalBodyGuardExceeded`。canonical events 与 transition 不受影响。教师投影不会修改 SYSTEM prompt、H≤1200/G≤900 字符预算、evidence 校验或提交事务。

历史故障中观察到同一类 TypeSafe 请求在 92,059 字符成功、134,815 字符返回 400；128 KiB 只是推断边界，不是 provider 合同，因此硬护栏使用 100,000 字符作为保守运行参数。全量离线重放报告见 `runs/precollection-audit-l0-l2-20261121/`，零 API 调用。

### 7.4 L2：gate 错误的吸收态与强制 flush

旧逻辑把 gate 异常映射为 `jev_error` 并保留全部 pending；pending 越大越容易失败，随后继续增长，形成吸收态，只有终止边界才能 flush。现在按 H/G 分别维护连续错误序列：同一角色连续 `gate_error_force_flush=2` 次失败后，该边界确定性设置 `compress=true`、`reason="gate_fallback_forced"`、`fallback_reason="gate_error_streak"`，并把最近错误类型写入 `forced_after_errors`。教师读取完整（去重后）pending，cursor 只在正常教师提交后推进；fallback 不写 KEEP、不伪造概率。请求体硬护栏无法容纳时同理设置 `fallback_reason="request_body_guard"`。另一侧角色完全独立。

全量 batch3 离线重放结果（只读，不重跑任务）：

| 消费者 | 原请求体 max / p90 | 投影后 max / p90 |
| --- | --- | --- |
| gate | 138,476 / 13,425 | 10,306 / 6,006 |
| teacher | 258,147 / 21,208 | 95,898 / 15,853 |
| Actor | 201,236 / 49,170 | 143,244 / 43,695 |

262 次 gate 投影后均未超过 100,000 字符。task-022 的 gate-G 投影序列为 `2904, 5057, 6454, 7799, 8312, 9095, 9573, 10306`；原事故中固定 recent cap 的 12 条上限并不会触发，因为根因是单条 observation/result 体积，而不是 transition 条数。gate cap 敏感性重放显示，完全放开 cap 时投影后 max/p90=`72,299 / 9,205`，cap=1000 时 max/p90=`10,306 / 6,006`；两种设置都低于 100k，cap 是额外保险。Actor 仍因静态 `observation.action_space`（约 28,634 字符，约占 batch3 Actor input tokens 的 80.6%）保持较高成本；本轮明确不改 action-space 渲染，以保持批次可比性。

## 8. 三类样本

- `online_consumed`：在线提交成功，下一步 Actor 实际读取，进入在线 Memory Manager SFT 主集。
- `online_keep`：该角色有效 KEEP、store 非空并推进自己的 coverage cursor，后续 Actor 实际读取更新后的 H/G 状态；进入 SFT，学习何时不写。
- guarded KEEP：`keep_kind="keep_on_empty_store"`，`feedback_consumed=false`，落 `audit_only`；保留原始记录和输出，不混入主 SFT 集。
- `repaired` / `terminal`：`feedback_consumed=false`，只进入审计与辅助数据，不混入 online_consumed 主集。

repaired 和 terminal 样本可以保留用于格式、KEEP 和边界分析，但不得声称其输出实际帮助了后续 Actor。

## 9. 终止边界与 Jev

终止边界跳过 H/G 的 Jev gate：`episode_ended` 在 gate 分支前短路。只对仍有 pending 的角色调用教师；因此可能是 H/G 两次、单侧一次或零次调用，样本归 terminal 类。

`jev_g_score_enabled=true` 时，G 写成功后仍会调用独立的 `jev.score_goal`。这与 gate 的 `judge_compression` 是两种请求：前者诊断候选 G，后者决定何时压缩。terminal 的两次教师调用不进入 online_consumed，但其 G-score 记录仍进入审计。

固定 interval 策略在 terminal 强制 flush；本批使用 `compression_policy="jev"`，非终止边界必须走 Jev gate。

## 10. 修复

`annotate.py` 只修复单次失败调用，不重做整个边界：

- 修复输入必须是该次调用当时记录的输入；
- H-call 修复使用 H-call 原始输入；
- G-call 修复使用包含当时有效新 H（或旧 H fallback）的原始 G-call 输入；
- 每个失败调用最多再生成 3 次；
- 首个通过机器检查的输出作为 repaired 样本；
- 被采用的 repair 文件标 `repaired=true`、`training_class="audit_only"`，原失败调用同时标记为 audit-only；
- 复用已有 repair 时校验其实际 request 与原失败调用完全一致；不一致的输出不采用；
- 仍失败则保留原始记录与失败的 repair 文件；
- 修复没有全批配额，独立于在线采集预算。

## 11. 预算与重试

每个 attempt 独立持有三路共享的 `CallBudget(120)`，每次 HTTP 前消费；不存在批次配额。结构最坏为前 19 步每步 6 次、末步不超过 4 次，总计不超过 118。

`max_retries=0`。budget_exceeded、中断和单题系统性失败各消耗一个 attempt；每题最多 3 个 attempt，满额后写 `failed / attempts_exhausted` 并继续下一题。认证/余额/throttle、连续 3 次传输或 5xx、评测器异常、泄漏检查失败会停批报告。

## 12. 存储

新运行统一使用 `StorageLayout`：

```text
runs/<run-id>/
├── config.json
├── tasks.json
├── logs/{driver.log,progress.jsonl}
├── tasks/task-NNN/task.json
├── tasks/task-NNN/attempt-N/step-NN/<seq>-<purpose>.json
├── tasks/task-NNN/attempt-N/trace.jsonl
├── evaluation/task-NNN.json
└── reports/{index.md,usage.json,summary.md}
```

每个 HTTP 尝试是一个 JSON 文件，保存实际请求、原始响应、tokens、parsed 与 commit，并在实际发生投影时保存 `projection`、`body_chars_before/after`；gate 决策还会写回该次调用。attempt 级 `trace.jsonl` 只保存不依赖 HTTP 成功的紧凑审计事件（decision、boundary、consumption、error），用于解释强制 flush 和无调用分支，不复制完整模型输入。`repair-N` 文件放在原调用旁，明确标记为离线修复。不生成 manifest、哈希/来源证明、manifest 校验、candidates、review、边界矩阵或 usage 代理文件。

## 13. 断点续跑

启动时只扫盘恢复：evaluation 存在即跳过；未结算任务从现有最大 attempt 的下一个编号开始，从 step 0 完整重跑。旧 attempt 永不覆盖。任意调用残留 `state="sent"` 即判定该 attempt 中断；`done` repair 直接复用，`sent` repair 不重发并进入下一编号或下一 attempt。

## 14. 报表与 viewer

报表只有：

- `reports/index.md`：每题 attempt、最终状态、failure_class、最终 attempt 的角色序列与调用/token/latency；
- `reports/usage.json`：按角色和按题聚合 calls/tokens/latency，包含历史 attempt 与修复调用；
- `reports/summary.md`：完成/失败、attempts、空 store KEEP、recent coverage、调用与 token 总量、全称量词与 previous-G ledger 审核统计。
- `reports/review-flags.json`：全称量词与 previous-G ledger 的逐项离线审核标记。
- `reports/g-ledger-audit.json`：逐次 G 更新的旧未解决 id、保留率与三类 review flag 明细。

viewer 同时支持旧 batch 布局和统一布局。统一布局读取每个 step 的调用 JSON 与 attempt `trace.jsonl`，按 attempt 展示 Actor、环境反馈、H/G gate、Memory 提交、coverage boundary 与 G-score；投影参数、body 前后字符数、gate 降级 notes、`gate_fallback_forced`、`fallback_reason` 与 `forced_after_errors` 均可见。repair 与 online 调用分开展示。

## 15. 验收

代码和测试完成后先做小规模真实 dry-run，必须能读出：

```text
H gate -> COMPRESS_H input/output -> G gate -> COMPRESS_G input/output
-> independent coverage cursors -> next actor_input.memory -> consumption behavior
```

核对每题调用数、空 store KEEP、recent coverage、attempt 目录与报告重建。验收后连续完成 30 题；不启动 SFT/RL，不自动扩量。
