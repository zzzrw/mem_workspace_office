# CoMem 在 WorkBuddy Office 上的可训练性与压缩策略可行性研究计划（v6·精简分阶段执行版）

> 文档用途：用于分阶段执行与 Codex 独立审核验收的工程与实验计划（在 v5 基础上收束为 **P0-Lite 先跑通 Stage 0 → 依据实测数据补齐 P0-Full 并推进 Stage 1–4**）。  
> 核心目标：以 `Qwen3.5-4B` 为基座模型，通过小规模、低成本、可复现的受控实验，验证 **CoMem-style（同步，独立冻结 Actor + 外部压缩器）能否经由 Office 域训练与可复现的请求契约，学出稳定、正常终止、无输出截断且得分保真、上下文有效压缩的策略**；若通过客观验收且确认 SFT 相对零样本带来正向收益，再决定是否扩展训练规模并纳入论文主实验表。  
> 报告口径：本仓库 `SessionMemoryMiddleware.process()` 在请求路径同步调用 `observe()`，所有延迟指标均严格标注为 **`CoMem-style (synchronous)`**，不与原论文异步流水线延迟混报。

---

## 1. 背景与研究问题

### 1.1 历史故障证据（仅作问题诊断，不替代同批配对基线）
- `runs/workbuddy-office-comem-smoke-B3-pp10-20261205-010506`（官方 `CoMem-GRPO-GLM-Qwen3-4B`）：
  - `contract-extract-L3-014` 与 `stock-fund-return-compare-L3-010` 在第 60 次 Actor 调用仍发出工具调用，属于**触及轮次上限未正常终止**（旧逻辑仍标 `passed=true`）；
  - `fund-product-table-normalize-L3-017` 在第 50/54/58 步连续 3 次在 `incremental_summary` 中逐行照抄 Excel 元组触发 `finish_reason=length`（8,192 tokens），CoMem 累计耗时 641.5s，总耗时 933.5s 触发 900s 超时且无分。
- 历史 `workbuddy-office-comem-repetition-two-Mzdm22iE`（基金题 `0.9076`）与 `workbuddy-office-comem-task-state-four-smoke-C9wB3Ldi`（基金题 `0.9211`）均为 **`covered_turns=0`（摘要全被拒收、仍承担摘要耗时）的 CoMem 运行**，其短步数收尾提示高频有损压缩是引发核查空转的关键诱因。

### 1.2 核心研究问题（RQ）
1. **RQ1（换基座与协议包的整体净效果）**：在共同可执行基线协议下，从官方 `CoMem-Qwen3-4B` 切换到裸 `Qwen3.5-4B`（关闭压缩器 thinking），以及在裸 `Qwen3.5-4B` 上整体启用 Office 协议包（`cap=6000 + covered_steps=1 + office-task-state-v2 + max_tokens=2048 + 选定 K`），分别带来多少净变化？
   - *归因边界声明*：跨代比较仅回答**换 checkpoint 的净效果**；`G2 -> G3` 评估**协议包的整体净效果**（不声称拆分协议包内单开关的独立贡献；如需拆分 SWE-bench 过拟合则可选补跑同代裸 `Qwen3-4B-Instruct` 组 `G1b`）。
2. **RQ2（Office 域离线动作一致性 SFT 相对零样本的净增益）**：在冻结同一协议前提下，仅切换 LoRA 权重（`G3` vs `G4`），Office 域离线动作一致性 SFT 能否带来明确正向收益？
3. **RQ3（客观 Go / No-Go 决策）**：在未参与 Stage 0 选型的独立闭环验收集 `val-closed-loop` 上，`G4` 能否同时通过**系统可用硬门槛（层 A）**与 **SFT 正向增益门槛（层 B）**？

---

## 2. 数据五分隔离与防泄露契约（事前冻结）

数据集：`upstream/workbuddy-bench/datasets/wb-bench-office-v1.0/tasks`（共 50 题：`data-file-ops` 24、`doc-ops` 17、`automation-workdir` 9）。

### 2.1 五分互斥清单（合计 50 题，零重叠，事前冻结）

1. **`dev-regression`（4 题，永久移出独立测试口径）**：
   - `analyst-forecast-extract-L3-018`、`contract-extract-L3-014`、`stock-fund-return-compare-L3-010`、`fund-product-table-normalize-L3-017`
   - 用途：已见开发回归集，专用于 Stage 0 离线回放、`K` 选型与 Stage 3.5 / Stage 4 故障回归。
2. **`train-feasibility`（10 题，试采与训练主池）**：
   - `data-file-ops` (4)：`crypto-backtest-chain-L4-002`、`subscription-credit-reconcile-L4-024`、`trade-pnl-positions-L4-007`、`channel-period-compare-L4-017`
   - `doc-ops` (4)：`news-event-multifile-extract-L4-013`、`inspection-notice-provenance-L4-032`、`board-material-update-timeline-excel`、`effective-sop-reconstruction-L5-034`
   - `automation-workdir` (2)：`calendar-dida-sync-state`、`daily-creation-checkpoint-recovery`
3. **`train-reserve`（4 题，事前冻结替补/小扩池）**：
   - `rank-ic-topn-L4-001`、`safety-inspection-extract-L4-019`、`html-report-quadrant-ppt`、`invoice-email-archive-manifest`
   - 用途：仅当 `train-feasibility` 个别题未达准入或训练样本低于下限时按顺序启用；绝不事后从 `test-sealed` 挑题。
4. **`val-closed-loop`（4 题，独立闭环验收集——专供 Stage 4 决策）**：
   - `portfolio-valuation-limits-L4-009`（`data-file-ops`, medium）
   - `warranty-recovery-allocation-L5-033`（`data-file-ops`, medium）
   - `handbook-notice-insert-L3L4-030`（`doc-ops`, medium）
   - `delivery-package-readonly-diff`（`automation-workdir`, hard）
5. **`test-sealed`（其余 28 题，永久封存）**：
   - 本可行性阶段**绝不进入任务执行、采样、回放、训练或结果查看**（上游受信任 Harbor runner 对 50 题完整清单的运行时校验除外，该过程仅由受信任评测入口执行，不向模型、教师或训练脚本暴露任何封存题内容）。

### 2.2 全阶段访问矩阵与防泄露工程落地（上线前验收项）

| 阶段 | 允许执行的任务集合 | 进程可读产物目录 | 禁止项 |
| --- | --- | --- | --- |
| Stage 0 | `dev-regression` (4) | Stage 0 自身目录与历史回放前缀 | 禁止执行/读取 `train-*`、`val-closed-loop`、`test-sealed` |
| Stage 1–3（训练） | `train-feasibility` (10) + 按序启用的 `train-reserve` (4) + 外部白名单 | 仅限本阶段产出的 `golden_trajectories/` 与外部白名单目录 | 严禁读取 `dev-regression`、`val-closed-loop`、`test-sealed`；严禁访问 `tests/` 与 gold |
| Stage 3.5（冻结后独立回归） | `dev-regression` (4)（由独立评测入口执行，训练进程已退出） | 仅限合并冻结后的 checkpoint 与 Stage 3.5 目录 | 仅输出二元 `PASS/FAIL` 决定是否放行 Stage 4，不回流训练进程 |
| Stage 4（闭环验收） | `val-closed-loop` (4) 主判定 + `dev-regression` (4) 附报回归 | 仅限 Stage 4 自身运行目录 | 禁止读取或执行 `test-sealed` |
| 全部阶段 | — | — | `tests/`、gold、fixtures、rubric 仅由 Harbor verifier 阶段独占 |

- **冻结清单与来源族记录**：前置交付 `configs/comem_office_split_v1.json`，记录数据集归档 SHA-256、全部 50 题 split 归属、任务工作区（不含 `tests/`）内容哈希、`source_case` 及来源族（结合工作区文件指纹与元数据人工核验改版关系）。
- **轨迹本体 SHA-256 绑定（防替换轨迹文件）**：受信任采集端在每条轨迹写入完成后，立即生成 `provenance.json`，将 **`trial-trajectory.jsonl` 的 SHA-256 哈希**与 `(run_id, attempt_id, task_id, config_hash, task_dir_hash)` 强绑定；下游切分、教师与 SFT 入口强制校验 `task_id` 属于白名单并重算核对 `trial-trajectory.jsonl` 的 SHA-256。
- **外部数据独立白名单**：后续若启用外部数据集（OfficeBench / AppWorld），走独立的 `external_train_allowlist.json` 与来源校验接口。
- **容器权限上线验收**：启动 Stage 1 前实测验证 CBC 任务容器内工作区无法读取 `tests/` 与 gold 文件，并记录验收日志。

---

## 3. P0 前置工程交付件（分阶段落地：P0-Lite 先撑起 Stage 0，P0-Full 进 Stage 1 前补齐）

### 3.1 P0-Lite（Stage 0 必须前置，4 个核心文件 + 单测 + Codex 审查通过）

1. **`comem_core.py` 新协议与严格拒收**：
   - 在 `OpenAICompatibleSummarizer.summarize()` 中支持 `WB_OFFICE_COMEM_DISABLE_THINKING=1`（显式透传 `chat_template_kwargs: {"enable_thinking": false}`）。
   - 新增版本化 5 节 prompt `office-task-state-v2`（`Progress / Artifacts / Verified checks / Open discrepancies / Active constraints`），保留原 4 节 `office-task-state` 不覆盖。
   - 在 `project_request()` 中新增可开关步数头 `WB_OFFICE_COMEM_INCLUDE_COVERED_STEPS=1`（渲染 `<summary covered_steps="1..{covered_turns}">\n{summary}\n</summary>`，默认关闭）。
   - **收紧摘要接收逻辑（修复 `comem_core.py:448`）**：将 `finish_reason is None` 或任何非 `"stop"` 的未知结束原因一律拒收，在 `metrics()` 中补充分项计数 `rejection_counts`（覆盖 `length`、`repetition`、`abort`、`missing_finish_reason`、`unknown_finish_reason`、`unchanged_summary`），明确“零输出截断”仅约束输出 `finish_reason == "length"`，`input_truncation_count` 单独报告。
2. **`strict_proxy.py` 开关透传与回放基础落盘**：
   - 透传 `WB_OFFICE_COMEM_DISABLE_THINKING` 与 `WB_OFFICE_COMEM_INCLUDE_COVERED_STEPS` 给 CoMem 实例。
   - 每 trial 首次请求落盘 `tools-schema.json`；每条 `actor_step` 补记 `finish_reason`（供正常终止判定与后续 Stage 2 离线回放）。
3. **`run_single_strict.py` 600s Harbor Agent 超时与 `normal_termination`**：
   - 支持 `--agent-timeout-sec`（默认 `600`），在生成的 Harbor 配置（`generated/office-single.yaml`）中显式写入 `agents[0].override_timeout_sec` 并断言生效。
   - 在 `report.json` 中写入 `normal_termination` 判定（最后一次有效 Actor 回复 `finish_reason == "stop"` 且无未决 `tool_calls`、未触及 `max_turns` 且未超时），同步记录 `actor_finish_reason`、`actor_calls` 与 `has_pending_tool_calls`。
4. **`run_comem_smoke.py` 汇总修复与配对运行支持**：
   - 修复 `_extract_task_summary()` 字段提取 Bug（正确读取 `scores[0].reward`、`strict_audit.all_strict`、`docker.cleanup_passed`、`normal_termination`、`rejection_counts`、`actor_usage`）。
   - 支持 `--baseline full` 同脚本跑配对 `G0`，并支持透传 `--per-result-char-cap`、`--disable-thinking`、`--include-covered-steps`、`--agent-timeout-sec`、`--vllm-start-script`。
   - 补齐 `test_comem_core.py`、`test_strict_proxy.py` 及 runner 单元测试，并经 Codex 独立代码审查通过后启动 Stage 0。

### 3.2 P0-Full（Stage 0 确认方向后、进入 Stage 1–2 前补齐）

1. **按服务 Tokenizer 精确 Token 预算确定性退化链**：按当前组实际服务的模型 tokenizer、chat template 与上下文上限（并落盘 `tokenizer_sha256`、vLLM 镜像 digest 与模型修订版）校验 `prompt_tokens + max_output_tokens <= model_max_context`，超限时按 `incremental_summary -> 0.65x 收缩 -> input_budget_exceeded 拒收` 退化。
2. **逻辑请求 ID、尝试级账本与双源 CBC 终止**：在 `strict_proxy.py` 中增加 `logical_request_id` 与底层 HTTP 尝试级 usage 记录；`normal_termination` 补充接入 CBC `result` 事件（`cbc_is_error == False` 且 `cbc_subtype == "success"`）。
3. **冻结拆分清单、离线回放与自动 Gate 判定器**：交付 `configs/comem_office_split_v1.json`、`scripts/workbuddy_office/evaluate_comem_gate.py` 与参数化离线回放脚本。
4. **长跑工程加固**：容器所有权持久化、父进程信号组收尾、逐尝试预扣预算账本、Stage 2 候选级续跑键及 `/data3/zrw/comem_office_sft/` SHA-256 同步归档脚本。

---

## 4. 分阶段实验设计

所有组固定：同一冻结 Actor（DeepSeek strict）、同一 CBC 镜像、同一确定性评分口径（遵循 `wb-bench-office-v1.0.yaml:13` 默认关闭 `llm_judge`，统一采用确定性分 `scores[0].reward`；若显式启用 judge 须全局固定配置并单列出表，缺审判 `INVALID_RUN` 不混用回退分）、`WB_OFFICE_ACTOR_FINISH_GUIDANCE=0`、固定解码参数（`T=0.7, top_p=0.8, top_k=20, pp=1.0`）、`concurrency=2`、`agents[0].override_timeout_sec=600`。

### 4.1 对照矩阵

| 组别 | 压缩器模型 | 完整协议配置 | 归因作用 |
| --- | --- | --- | --- |
| `G0` | 无（Full Context） | 无压缩 | 同批配对上界 |
| `G1` | `CoMem-official (Qwen3-4B)` | 共同基线协议：`K=4, cap=32000, max_tokens=8192, office-task-state, covered_steps=0` | 旧权重基线（可选补 `G1b: 裸 Qwen3-4B`） |
| `G2` | `Qwen3.5-4B`（裸，thinking=off） | **与 `G1` 完全相同的共同基线协议** | 隔离“换 checkpoint（Qwen3.5-4B）”净效果 |
| `G3` | `Qwen3.5-4B`（裸，thinking=off） | 冻结新协议包（Stage 0 选定 `K` 与 `cap`（初测 `12000`，视截断诊断可选对比 `6000/16000`）, `covered_steps=1`, `office-task-state-v2`, `max_tokens=2048`） | 隔离“Office 协议包”整体净效果；SFT 零样本对照 |
| `G4` | `Qwen3.5-4B-CoMem (LoRA SFT)` | **与 `G3` 字节级完全一致**，仅切换 LoRA 权重 | **纯隔离 SFT 权重净收益** |
| `G5`（P2 可选） | 规则式状态摘要（无 LLM） | 同 `G3` 触发点与步数头 | 固定前缀盲评与格式收益拆分 |

### 4.2 Stage 0：协议选型与零训练摸底（仅 `dev-regression` 4 题）
1. **先取得同批有效 `G0`**：在 `dev-regression` 4 题上先跑 `G0`（4/4 均须 `normal_termination=true` 且有有效分数，否则先排障重跑）。
2. **离线回放**：在历史失败前缀 + `B3-pp10` 基金题第 50/54/58 步前缀上对比 `G1 / G2 / G3`。
3. **线上 4 题全跑选 `K`（唯一确定性筛选与排序）**：在 `dev-regression` 4 题上用 `G3` 扫描 `K ∈ {4, 6, 8}`（基础设施故障单题最多重跑 1 次；若重跑耗尽仍缺测，该 `K` 标为 `STAGE0_INVALID_RUN`，须先排障补齐 4 题有效运行再排序，禁止带缺测参与比较）：
   - **硬过滤（先淘汰）**：若某 `K` 在 4 题中真实覆盖（`covered_turns > 0`）的题数 **`< 2`**，或存在任意有效运行缺分（`reward is None`），直接淘汰；若全部 `K` 被淘汰，输出 **`STAGE0_NO_VALID_K`** 并中止进入 Stage 1。
   - **冻结 `c(K)` 比较题集**：对每个存活 `K`，用同批 `G0` 轨迹重放 `observe()` 得到 `dev_must_compress_ids(K)`，并取所有存活 `K` 的公共交集 `S_common = ⋂ dev_must_compress_ids(K)` 作为 `c(K)` 的统一比较题集。
   - **确定性逐级过滤（唯一胜出者）**：在存活候选中按以下 4 步依次缩窄集合：
     1. 取达标题数（`normal_termination=true` 且输出 `length` 截断为 0 的题数）最大的子集；
     2. 令剩余候选中最小配对平均掉分为 `d_min = min(mean(reward_G0 - reward_G3))`，仅保留满足 `d(K) - d_min <= 0.005` 的子集；
     3. 若 `S_common` 非空，令剩余候选中在 `S_common` 上的最小平均逻辑调用数为 `c_min`，仅保留满足 `c(K) - c_min <= 2.0` 的子集（若 `S_common` 为空，跳过本步）；
     4. 在最终剩余候选中取**最小 `K`**。
4. 在同一 `dev-regression` 4 题上补齐 `G1 / G2` 配对数据，随后**冻结协议，Stage 1–4 不再改动**。

### 4.3 Stage 1：10 题试采池 Full Context 黄金轨迹采集
1. 先对 `train-feasibility` 10 题**各采 1 条 Full Context**，逐题登记 `reward`、`normal_termination`、验证形态及冻结 `K` 下真实 `observe()` 触发的独立压缩边界数。
2. **事前登记的准入与低分例外规则**：
   - 须满足 `normal_termination=true`、`strict_audit.all_strict=true`、`docker.cleanup_passed=true` 且冻结 `K` 下触发 `>= 1` 次真实压缩边界；
   - 默认得分门槛 `reward >= 0.80`；**唯一事前登记的低分例外**：`crypto-backtest-chain-L4-002`（历史 FC=0.7549）准入门槛设为 `reward >= 0.70` 且须正常终止；
   - 其余 9 题首轮若低于 `0.80`，固定复采 `1` 次；仍不达标则按序启用 `train-reserve`（4 题）替补。
3. **可执行训练下限（单边界最多入选 1 条候选，杜绝重复计数）**：
   - 经整题留出 `sft-val`（2 题）、去重与 Stage 2 过滤后：**`sft-train` 至少保留 `>= 60` 个独立过筛边界（每独立边界最多入选 1 条最优候选），覆盖 `>= 6` 道训练题与全部 3 个类别，单题占比 `<= 25%`，且通过 `post_compression_stop_check` 的独立收尾边界 `>= 10` 个**。
   - 若 10 题 × 1 条未达下限，先对达标多边界题补第 2 条不同采样轨迹；仍不足则按序启用 `train-reserve` 或外部白名单数据。

### 4.4 Stage 2：确定性滚动样本物化 + 离线一致性过滤
1. **触发枚举与确定性滚动状态机**（确保同一黄金轨迹产出唯一确定性数据集）：
   - 沿黄金轨迹按时间顺序驱动真实 `OfficeCoMemCore.observe()` 枚举触发请求 `seq`；
   - **唯一前序摘要来源**：滚动状态 `prev_summary` 与 `covered_turns` 一律由**该边界最终选中的教师过筛摘要**推进；
   - **单请求跨多边界与最终可见摘要规则（对齐 `comem_core.py:447`）**：按 `comem_core.py:407` 顺序对每个边界依次执行教师生成与硬规则初筛并尝试提交；在该请求结束时，以**最终提交并实际注入 Actor 投影的摘要及其所属边界**为准（包括“前一边界接受、后一边界因硬筛/拒收失败，最终可见为前一边界摘要”的情形）——若该请求产生了新的已接收摘要，则对该最终可见摘要及其所属边界执行冻结 Actor 过滤，通过才纳入 SFT 集；若该请求未产生任何新的已接收摘要，则本请求不产生 SFT 样本；
   - **多候选过筛唯一选择规则**：若 `n=3` 候选中多份过筛，按字典序选唯一胜出者：① 通过 `post_compression_stop_check` 者优先（若适用）；② 本地 tokenizer 输出 token 数更短者优先；③ `candidate_idx` 更小者优先；
   - **无候选过筛时的状态**：不更新 `prev_summary` 与 `covered_turns`（与线上拒收保留上一份已接收摘要及后续原文完全一致），该边界不入 SFT 集但记入落选统计；
   - 所有学生输入 `X_t` 均由线上同一 `_serialize_conversation()` + fallback 逻辑渲染；额外模拟的 fallback 样本单标 `simulated_fallback=true` 并单列统计。
2. **教师生成与硬规则初筛（长度上限先诊断后冻结）**：按 `office-task-state-v2` 生成 `n=3` 候选，硬筛 `finish_reason=="stop"`、无逐行表格/元组 dump、无未来建议、5 节完整；默认长度门槛 `<= 1,500 tokens`（先统计 10 道 L4/L5 题上通过 Actor 一致性校验的样本长度分布，若大量必要状态落在 `1,500..2,048 tokens`，事前记录诊断并放宽至 `<= 2,048` / 线上 `max_tokens=3072` 后再冻结训练）。
3. **冻结 Actor 离线回放过滤（严格复用完整 strict 请求）**：
   - 使用落盘 `tools-schema.json`、完整请求参数与 `reasoning_content` 回传重建请求，执行三项规则：
     1. **触发点动作一致性（主过滤）**：比较 `a_hat(seq)` 与 `a_ref(seq)` 的工具集合（含并行调用）、目标文件路径、命令意图类别与关键参数；
     2. **摘要态收尾延续检验（`post_compression_stop_check`，硬条件）**：对所有具备资格的边界（即 `Y` 注入后至轨迹真实收尾请求 `t_end` 区间内不再触发新压缩，或按线上规则顺序重放中间压缩后到达 `t_end`，且 `t_end` 已有完成产物与核验依据、`a_ref(t_end).finish_reason=="stop"`），要求 `a_hat(t_end)` 同样输出 `stop`（硬过滤）；单列报告有资格的独立边界数与通过数；
     3. **真正的空摘要 Tail-Sufficient 对照（不走 `project_request` 原文保留分支）**：固定同一 `covered_turns`、`static_prefix` 与 `tail`，**实际移除 `0..covered_turns-1` 全部被覆盖轮次**，仅插入空正文占位 `<summary covered_steps="1..N">\n\n</summary>`，并断言被覆盖轮次的 `tool_call_id` 全部不可见；若该空正文对照仍产出与 `a_ref` 一致动作，标为 `tail_sufficient=true`，**在 `sft-train` 中降采样封顶为 `<= 20%`**。
4. 输出 `dataset_qc.json`（含按题/轨迹/边界的通过率、有资格与通过的独立收尾边界数、`tail_sufficient` 占比、监督 token 数与长度分布）。

### 4.5 Stage 3 & Stage 3.5：LoRA SFT 训练与冻结后独立回归
- **Stage 3（纯训练，不碰 `dev-regression`）**：
  - 按整题及来源族留出 2 题作 `sft-val`，其余作 `sft-train`；
  - 锁定 `configs/comem_sft_v1.json`（框架版本、seed、命中 LoRA 层 `q/k/v/o/gate/up/down_proj`、`r=16, alpha=32`、有效 batch、梯度累积、cosine lr、checkpoint 选择规则）；
  - 训练前执行：① Token 级 loss mask 断言（仅对摘要正文及 EOS 算 loss，输入全 `-100`）；② 最长序列单卡 A100-40GB 10-step 试跑测峰值显存、主机内存与耗时后再估算总时长；
  - 合并 LoRA 权重存 `/data4/zrw/comem_office_sft/qwen35-4b-merged-v1/` 并做 vLLM vs HF 小样本一致性校验，训练进程退出。
- **Stage 3.5（Checkpoint 冻结后独立回归）**：由独立评测入口在 `dev-regression` 上跑 1 轮短闭环，按客观二元条件判定放行：`PASS` 需同时满足 4/4 `normal_termination=true`、0 次输出 `length` 截断、0 次 `memory_failure`、且 4 题确定性平均分 `mean(reward_G0_dev - reward_G4_dev) <= 0.05`（用确定性得分防止严重事实失真或提前终止）。仅向调度层返回 `PASS/FAIL`，不回流训练进程；若 `FAIL`，**禁止进入 Stage 4（不触碰 `val-closed-loop`）**，记录诊断日志后返回 Stage 2/3 排查或直接中止该 SFT 路线。

### 4.6 Stage 4：独立闭环验收（`val-closed-loop` 4 题）与判定状态机

在未参与 Stage 0 选型的 **`val-closed-loop`（4 题）** 上同批配对运行 `G0 / G1 / G3 / G4`（首轮 `run_1` 支持有限的扩训可行性决策；同时在 `dev-regression` 上附报回归对比，以同批 `G0` 定标）。

#### 1. 基线有效性、必压集合与故障状态机
- **`G0` 有效前提**：`G0` 在 4 题上必须全部满足双源 `normal_termination=true` 且有有效 `reward`（基础设施或异常失败单题最多重跑 1 次，仍失败判 **`INVALID_RUN`**，不冻结必压集合）。
- **必压集合预注册**：用 `run_1` 的 `G0` 真实请求轨迹重放 `OfficeCoMemCore.observe()`，在查看 `G4` 前冻结 `must_compress_ids` 写入 `gate_manifest.json`；合格题数必须 **`>= 2` 题**，否则判 **`INVALID_EVAL_SET`**。
- **基础设施故障**：Docker/网络 5xx/本地 vLLM 崩溃/缺失 usage 或评分器异常崩溃 → 记 `INVALID_RUN`，单题最多重跑 1 次；重跑耗尽仍基础设施失败 → 整批判 **`INVALID_RUN`**。`G1` 失败单列对照异常，不阻塞 `G0/G3/G4` 判定。

#### 2. 折算成本公式（冻结权重、尝试级只计一次与适用范围）
- 直接从底层 HTTP 尝试级事件（含成功与产生用量的失败尝试）各累加一次，不与逻辑层重复计费；`G0` 无压缩器请求，`mem_prompt_tokens` / `mem_completion_tokens` 记**结构性 `0`**（不视为缺失）：
  `cost_units = 0.1 * actor_cache_hit_tokens + 1.0 * actor_cache_miss_tokens + 4.0 * actor_completion_tokens + 0.1 * mem_prompt_tokens + 0.4 * mem_completion_tokens`
- **Usage 完整性校验优先级**：`G0`、`G4` 任意必压题缺失任一 usage 字段直接判 `INVALID_RUN`；`G3` 仅在进入分支 B2 时执行同等 usage 完整性校验，若 `G3` 因**策略失败**（输出 `length` 截断、撞 `max_turns` 或 agent 超时，且无 Docker/网络 5xx/vLLM 崩溃等基础设施故障）伴随不完整 usage 或缺分，**优先归类为 `G3` 策略失败进入分支 B1**，不触发 `INVALID_RUN`。

#### 3. 临界复核与聚合规则（无歧义）
- 若 `run_1` 中层 A/层 B 任一连续型指标落入阈值 `±5%` 相对临界带（平均掉分 `[0.019, 0.021]`、单题最大掉分 `[0.0475, 0.0525]`、平均调用 `[28.5, 31.5]`、单题调用 `[33.25, 36.75]`、摘要延迟占比 `[0.2375, 0.2625]`、prompt 降幅 `[14.25%, 15.75%]`、总耗时比 `[1.1875, 1.3125]`、总成本比 `[1.0925, 1.2075]`），则对**全部 4 题的 `G0 / G3 / G4` 配对追加 1 轮（`run_2`，累计共 2 轮，不再追加第 3 轮）**。
- `must_compress_ids` **严格沿用 `run_1` 冻结名单**；聚合规则：二元稳定性指标以及**每道必压题的真实触发硬条件（每轮均须 `compression_count >= 1` 且 `covered_turns > 0`，禁止按 2 轮均值稀释 `0 / 2`）**均要求 **2 轮逐轮 100% 通过**；所有连续型指标先对每题取 2 轮算术均值，再带入层 A/层 B 公式做最终判定。

#### 4. 两层硬性二元判定

**层 A：系统可用硬门槛（仅检验 `G4` 相对同批 `G0`，全部满足才通过层 A）**
1. **稳定性与逐轮真实触发**：`G4` 4/4 在每一轮均满足双源 `normal_termination=true`、`agent_wall_time_ms <= 600_000`、`strict_audit.all_strict=true`、`docker.cleanup_passed=true`；细粒度异常计数 `length`/`repetition`/`abort`/`missing_finish_reason`/`unknown_finish_reason`/`unchanged_summary`/`input_budget_exceeded`/`memory_failure` 全为 `0`；且全部 `must_compress_ids` 在**每一轮**均满足 `compression_count >= 1` 且 `covered_turns > 0`。
2. **破除循环**：在 `must_compress_ids` 上，`mean(logical_actor_calls_G4) <= 30`，单题 `<= 35` 且 `<= 1.5 * logical_actor_calls_G0`。
3. **配对得分保真（三档口径，避免小样本误杀）**：`G4` 4/4 无缺分；
   - **自动达标**：`mean(reward_G0 - reward_G4) <= 0.02` 且单题最大降幅 `<= 0.05`；
   - **人工复核带（`CONDITIONAL_REVIEW`）**：其余稳定性与真压缩硬门槛全过，但 `0.02 < mean(reward_G0 - reward_G4) <= 0.05`（或单题降幅在 `(0.05, 0.08]`），输出完整 Pareto 表（得分差、token 降幅、逻辑调用数、耗时与成本）交人工决策是否扩训/上 GRPO；
   - **硬不达标（`NO-GO`）**：`mean(reward_G0 - reward_G4) > 0.05` 或单题降幅 `> 0.08`。
4. **开销可控与真实上下文压缩**：在 `must_compress_ids` 上：① 汇总 `sum(all_memory_request_latency_ms) / sum(agent_wall_time_ms) <= 0.25` 且单题 `<= 0.30`；② Actor 累计 prompt token 相对 `G0` 汇总下降 **`>= 15%`**；③ `sum(agent_wall_time_ms_G4) <= 1.25 * sum(agent_wall_time_ms_G0)` 且 `sum(cost_units_G4) <= 1.15 * sum(cost_units_G0)`。

**层 B：SFT 训练净增益门槛（仅在层 A 通过后执行，对比 `G4` 与同协议 `G3`）**
- **分支 B1（`G3` 存在策略性未达标）**：若有效运行的 `G3` 在**任意一轮的任意题**发生策略性未正常终止、输出 `length` 截断或策略性缺分（非基础设施故障），而 `G4` 已在全部轮次通过层 A → **直接满足层 B 收益，判 `GO`**（免除 `G3` 缺失题的得分差比较）。
- **分支 B2（`G3` 4/4 均有有效分数且正常终止）**：要求 `mean(reward_G3 - reward_G4) <= 0.01`，且至少满足：① `must_compress_ids` 平均 `logical_actor_calls` 下降 `>= 15%`；或 ② 4 题平均得分提升 `>= 0.02`。

**最终状态转移**：
- **层 A 自动达标 + 层 B 通过 → `GO`**：进入 Stage 5（商定扩训 / CoMem-GRPO，最终在 `test-sealed` 28 题出论文主表）。
- **层 A 稳定/真压缩全过但得分落入复核带 → `CONDITIONAL_REVIEW`**：汇总 `G0/G3/G4` 的完整 Pareto 表（得分差、token 降幅、调用数、延迟、成本）与逐题失败诊断，交由人工决定是直接扩训/转 GRPO 还是止损。
- **层 A 自动达标 + 层 B 不通过**：
  - 若 `G3` 自身也通过全部层 A → **`NO_SFT_GAIN_G3_USABLE`**（裸 `Qwen3.5-4B` + 新协议包已达可用门槛，无需继续扩训 SFT）；
  - 若 `G3` 未通过层 A（例如 `G3` 超过步数或成本门槛，但正常终止且有分，而 `G4` 改善幅度未达 15% 阈值）→ **`NO_SFT_GAIN_BELOW_THRESHOLD`**（SFT 收益不足，不直接扩训）。
- **层 A 稳定性/真压缩失败或掉分超底线 → `NO-GO`**：形成可复现阴性结论，停止在 CoMem 摘要范式继续投入，转向 `ACON distilled` 或 `AdaCoM-adapted`。

### 4.7 执行结果（2026-12-06）

- **Stage 3.5 通过。** 当前 LoRA 版使用来自 6 道题的 47 条训练样本，另留 4 条验证样本。开发集四题均正常收尾，零输出截断，零记忆故障。四题平均分从 `G0` 的 0.94145 升至 `G4` 的 0.96593。两题实际发生压缩，其中合同抽取保住满分，Actor 调用从 14 次增至 60 次。 [训练配置](../runs/stage3-sft-qwen35-v1/sft_config.json) · [Stage 3.5 判定](../runs/stage35-dev-regression-20261206-003947/gate_result.json)
- **Stage 4 判定 `NO-GO`。** 四组均完成了四道新题的评测。在查看 `G4` 结果前冻结了两道必压题 `portfolio-valuation-limits-L4-009` 和 `delivery-package-readonly-diff`。`G4` 四题均正常结束，两道必压题均实际压缩。两道必压题合计的 Actor 输入 token 下降 4.4%，低于 15% 门槛。做题总耗时增加 65.0%，折算成本增加 43.6%，均超出上限。估值题得分下降 0.0924，超过 0.08 的单题底线。层 A 失败，层 B 未进入正式判定。 [必压题名单](../runs/comem-followup-20261206-cVNe2E/stage4/gate_manifest.json) · [Stage 4 判定及逐题数据](../runs/comem-followup-20261206-cVNe2E/stage4/stage4_result.json)
- **研究决策。** 当前版本暂缓扩大 SFT 规模和正式 GRPO 扩训。结论适用于本轮冻结的权重、摘要协议和验收集。交付包题有节省调用的信号，估值题在 `G3` 未触发压缩的运行中也出现掉分。决定是否扩大训练前，先用人工核对的交接摘要检查做题模型能否在任务完成时及时交付、确有遗漏时继续补做。 [专家整题与收尾提示的结果](experiment-handoff.md#收尾问题对照)

### 4.8 GRPO 小规模诊断与第 1 阶段前置验证（2026-12-06）

从 G4 出发，使用原训练池内三道题的 11 个边界完成单卡 GRPO，组大小为 4。权重冻结后复用四道 `val-closed-loop` 题，对 G4 和 G4+GRPO 做一轮配对。四题均出分，交付包题的 Actor 调用从 60 次降至 18 次并正常收尾。固定前缀复测未观察到动作一致性稳定提升。这轮结果用于评估训练链路和定位任务差异，Stage 4 的正式判定仍为 `NO-GO`，封存集继续按既定访问规则管理。 [训练与奖励结果](experiment-handoff.md#grpo-小规模验证) · [四题配对](../runs/office-grpo-validation-20261206-YIEsUn/closed-loop-result.json)

随后三项扩训前前置验证已全部完成：
1. **人工核对摘要收尾对照**：清理虚假 `Open discrepancies` 将 `stock_finished` 收尾由 0/2 恢复至 2/3，但 `contract_finished` 上完整历史与人工摘要在 `temp=0` 下仍均继续查（Actor 原文对摘要结论表达不信任），说明单靠训练摘要器无法根除 Actor 侧过度复查。
2. **奖励器修复与 `temp=0` 复测**：修复引号/相对路径别名、`cd /workspace` 虚高保底分、错误产物高分、有向拷贝反转与大小写正则误判，真实回复正负分离度提升 58%；`temp=0` 仅将二元漂移从 2/11 压到 1/11，仍有 9/11 动作细节波动。
3. **`G=4` vs `G=8` vs `G=16` 同源采样（176 份生成 / 162 份有效评分）**：`G=4 → G=16` 使适配分零方差率由 14.30% 降至 0.00%、收尾边界 `seq32` 出现有效 `stop` 概率由 45.75% 升至 100.00%；但同时暴露当前 `G4` 在 5/11 个边界上 `G=16` 二元命中仍为 0（`crypto-backtest` 全部 0/64），且长边界 `seq38::cov30` 在 1,536 token 下截断率达 62.5%。

**第 2 阶段路线决策**：不直接以 `G4` 扩大 GRPO 规模，先构建**精修版同源 SFT v2**（仅用冻结 Actor 达标轨迹、开启 Actor 探针与收尾检验、控制长边界摘要长度防截断、补足更多收尾与多类别边界），再升级 GRPO 入口支持 `G=8/16` 与 2 卡 rollout/训练分离并做多轮闭环复现；`test-sealed` 继续封存。 [详细数据与对照](experiment-handoff.md#组大小与官方配置)

---

## 5. 资源与长跑工程约定

- **存储分工**：代码与计划在 `/home/zrw/mem_workspace_office`；单题运行产物先落 `runs/`，经 SHA-256 校验后归档数据集至 `/data3/zrw/comem_office_sft/`；训练权重存 `/data4/zrw/comem_office_sft/`。
- **资源巡检**：每次启动 vLLM 或训练前执行 `nvidia-smi`、`free -h`、`ps -u zrw`；异常中断后仅清理己方拥有的进程、容器与 Compose 项目。
- **可选诊断（P2）**：在固定离线前缀上对 `G3 / G4 / G5(规则式状态摘要)` 做候选摘要盲评，辅助拆分格式收益与 SFT 收益。
