# 统一环境接口与实现边界

日期：2026-11-15。按用户批准方向实施；协议以 src/mem_demo/protocol.py 为准。未适配基准只是扩展需求，不是支持声明。

## 1. PPT 给出的适配范围

依据用户提供的 `LDSMC_10-28_v2.pptx` 第 7/8 页（页内编号 10/11）：

| 类别 | PPT 候选 | 对接口的要求 |
| --- | --- | --- |
| 具身操作 | ALFWorld、ScienceWorld | 文本观测、命令动作；合法命令列表可选，不能强制所有环境提供 |
| 长程规划与交互 | MemoryArena、LOCA-Bench | 明确任务/episode、状态变化、停止条件；具体重置与反馈能力待各自审计 |
| 网页操作 | WebShop、WebArena | 动作可能是搜索、点击或带参数操作；页面文本/资源可见性与工具 schema 动态更新 |
| 办公任务 | AppWorld、OfficeBench | 结构化工具或代码动作、有状态业务对象、任务终态及副作用评价 |
| 记忆综合基准 | EvoMemBench、MemoryAgentBench | 可能是历史输入和最终回答而非交互环境；不能强称已支持，应另建 replay/QA 适配器 |

PPT 没有列出 WorkBench；它是用户本轮明确指定的首个测试环境。上述表只提炼接口需求，不表示已经逐个审计其实现，也不证明每个实例都是长程任务。

## 2. 方案比较与选择建议

1. **只统一 reset/step 的字符串接口**：改动少，但会把工具参数/返回结果塞入字符串，继续依赖 ALFWorld 假设，不推荐。
2. **薄协议 + 各环境 adapter（推荐）**：复用 LDSMC 核心；统一任务、观测、动作、执行结果、评分，保持环境原有语义。
3. **另建通用 agent/插件平台**：首版成本和范围太大，不做。

这里只实现 WorkBench + 最小测试用模拟环境。ALFWorld 保留迁移说明，当前不安装其数据/依赖。AppWorld 的代码执行、多模态页面、记忆 QA 等不因共用协议就被宣布已适配。

## 3. 五个核心数据结构

### TaskSpec（仅公开任务信息）

`benchmark_id / benchmark_version / task_id / instruction / public_context`。

- `task_id` 在固定数据版本内稳定，不能只靠易变的行号。WorkBench 记录来源文件、行号与任务文本哈希作为可复核标识。
- `public_context` 包括基准规定的时间、用户约束等。不是任意上游 `info` 的透传容器。
- 不包含参考动作、目标数据库或隐藏评分条件；文件路径/版本信息进入运行元数据，不自动进入提示词。

### ObservationFrame（当前可见反馈）

`messages / action_space / attachments / command_options / command_description`。

- `messages` 保存有类型的文本/工具结果与调用关联 ID；旧事件另存 E。
- `action_space` 是工具 schema 列表；文本命令通过可选 command_options/command_description 描述，不强制提供合法动作全集。
- `attachments` 预留 MIME、资源引用等描述；首版不读取图片或宣称具有多模态能力。

### Action（显式类型）

三种互斥动作：`command(text)`、`tool_call(name, arguments, call_id)`、`finish(answer)`。

- 统一循环不猜字符串是不是函数调用，不执行模型提供的 Python，不使用 eval/exec。
- 工具必须来自当前允许的注册表，参数先验证再调用；每个 actor 决策最多执行一个工具。若 API 返回多工具调用，按明确的拒绝/重试协议处理，不静默丢弃其余调用。
- 当前不用 provider 原生 tool_calls，而在 JSON action 中直接传原始工具名，无需别名映射；原生多工具响应直接拒绝。
- `finish` 只表示 Actor 请求停止，不等于任务成功；成功由私有 evaluator 决定。

### StepResult（公开执行反馈）

`observation / terminated / truncated / stop_reason`。

- 返回下一份 ObservationFrame，包括动作执行错误。`terminated` 是环境结束，`truncated` 是步数/预算等外部限制。
- 执行错误进入公开事件，未知工具绝不替换成任意可写工具继续执行。
- 不返回隐藏正确性、参考答案、oracle 状态或任意评分 `info` 给 Actor/Memory/Jev。

### Evaluation（私有结果）

`success / metrics / evaluator_version / error`。

- 通用字段 `success`；WorkBench 扩展 `official_correct` 和 `official_harmful_side_effect`，保留官方名称与定义。
- 只写私有评测产物，不反向拼入当前或下一个 episode 的模型上下文。
- Jev 可判断压缩时机，也可诊断 G；两者都不替代官方任务正确性。

## 4. 适配器生命周期

`list_tasks -> reset(task_id, seed) -> step(Action)* -> evaluate -> close`。

reset 返回公开 TaskSpec + 初始 ObservationFrame，finish 由 step 处理。每任务/方法独立实例与 ToolState，没有独立 worker。工具执行用进程内锁、临时工作目录和线程局部状态切换；仅承诺顺序运行，不能与外部同时使用上游全局状态的代码混跑。

协议支持 command/tools 形状与 attachments 元数据；未实现 capability 协商、快照或多模态执行。QA/replay 另行设计；seed 不保证 API 生成确定性。

## 5. 全 API 主循环与记忆复用

1. adapter reset，创建 E、空 H/G 和近期上下文。
2. Actor API 读取公开任务、当前观测、动作说明，以及 full/window/hg 模式规定的上下文；生成 Action。
3. adapter 验证并执行；追加 ACTION/STEP_RESULT，初始为 INITIAL_OBSERVATION；错误记录在 STEP_RESULT，保留可追溯 ID。
4. hg 按 compression_policy 分角色选时机：interval 达到固定间隔，或 jev 在公开工具反馈后判断是否刷新 H/G。split_hg 的 gate 只读取对应 pending 尾部最多 `split_recent_cap` 条，并通过共享投影省略重复正文和施加 gate 字符护栏；选中后 Memory API 用边界前公开 E、pending 指针（正文由 E 提供）和旧 H/G 生成该角色候选。教师请求体超过 `max_request_body_chars` 时，先在模型输入副本中截断长消息，再收窄为 pending 引用事件加首末窗口；不读取 future/evaluator，canonical E 不变。
5. 沿用 LDSMC 的预算、引用存在性和逐角色事务。格式/引用检查不等于语义真值。失败保留旧 H/G 和该角色完整 pending。
6. Jev 分项评价候选 G，单独记录诊断；超时不伪造高分，不默默变成新的记忆过滤算法。默认不阻断格式合法的提交，其状态与提交状态分别记录。
7. 停止后，私有侧调用官方 evaluator。运行完整度、任务成功、Jev 分数分开报告。

本轮旧 verifier 的修复/全历史接管默认不接入；不能暗中通过完整历史补救后把成功归给纯 H/G。将来启用须增加显式方法配置和成本统计。

## 6. WorkBench 的具体映射

固定上游 commit：`49c7dfd00c03d384ec59ea57374f50b766aa5613`，仓库 `olly-styles/WorkBench`。

README 沿用“26 tools”的介绍，但固定版 `toolkits.py` 的静态注册表实际为 27 项（14 项带副作用工具 + 13 项其他工具）；适配器以版本化实际注册表为准，不硬编码 26。已读取 email/calendar 两个指定 CSV 的表头：`task/outcome/base_template/chosen_template/domains`，只有 task 和按配置使用的 domains 可进入公开任务侧；outcome 与模板生成字段不透传。

| 上游代码/数据 | adapter 的连接方式 |
| --- | --- |
| `data/processed/tasks_and_outcomes/*.csv` | `task` 进入公开 TaskSpec；`domains` 仅用于声明的工具选择策略；参考 outcome 私有保存 |
| `src/tools/tool.py:Tool` | 复用名称、description、args_schema；转成通用 ToolSpec，再由 Actor 客户端转 wire format |
| `src/tools/toolkits.py:all_tools` | 注册/允许列表；all 与 domains 作为显式实验配置 |
| `src/tools/state.py:ToolState/reset_state` | reset 构造独立状态副本；顺序 worker 内执行工具 |
| `src/evals/inference.py` | 保留基准固定时钟和公开约束，不换成机器当天日期；不用其独立 agent loop 与主循环并跑 |
| `src/evals/evaluation.py:is_correct/has_side_effects` | 原样复用官方评分，记录 v2 ground-truth 版本；不能按另一套字符串匹配替代 |

官方 evaluator 会重置并重放工具状态，因此必须在独立评价 worker 中运行，或在 episode 已结束且不再使用状态时运行。不得在活跃 episode 中做评分再继续行动。

官方有害副作用指标不是“任何写操作”：当前实现将错误结果中的业务状态变动记为副作用，并排除单纯创建图表。保留其定义，不自行把指标解释成完整安全审计。

首版工具执行走 Tool 注册表，不复用任意字符串执行方式。为官方 evaluator 导出其接受的调用记录时，字符串转义、参数类型和顺序均须测试。Actor 的真实执行调用与 evaluator 回放结果需要一致性检查。

WorkBench adapter 必须用官方 `convert_intermediate_step_to_function_call` 生成回放动作，不能用 Python `repr` 拼字符串；后者使用单引号，会绕过官方的图表截止日等价归一化。运行结束时 runner 还必须把非空运行错误传给 evaluator：`official_correct = state_correct and not error`，而 `official_harmful_side_effect` 仍基于 `state_correct` 计算，以匹配官方 `compute_metrics`。只有状态前缀正确但协议未完成的任务，不得计入 official correct。

## 7. 实际目录与改造边界

- `src/mem_demo/ldsmc_core.py`、`memory.py`、`trace.py`：原记忆数据结构、H/G 整批保存检查、执行日志。
- `src/mem_demo/protocol.py`、`environments/`：统一任务/观察/行动格式和测试用小模拟环境。
- `src/mem_demo/benchmarks/workbench/`：WorkBench adapter、公开任务选择与官方指标报表衔接；不复制上游 scorer。
- `src/mem_demo/clients.py`：调用 Actor/Memory/Jev API 的代码。
- `src/mem_demo/runner.py`：数据集无关调度，不导入 WorkBench/ALFWorld。
- `configs/`：非密钥配置；模型与任务清单外置，不散落硬编码。
- `tests/`：协议、无泄漏、记忆事务与共享测试服务；`tests/workbench/` 保存 WorkBench 专属集成测试。
- `scripts/workbench/`：WorkBench 三臂实验、独立离线重算及假数据验证入口。
- `upstream/WorkBench/`：唯一固定版官方参考，运行时、测试和后续离线评分共用，不混入主仓库提交。离线评分核验固定 commit、记录源码与 ground-truth hash，并禁用网络；新评分不再声称与采集代码使用独立 checkout。旧报告保留其生成时的独立 checkout 元数据，不回写历史。
- `.venv-workbench/`：Python 3.12 的 WorkBench、测试和当前 trace viewer 运行时；`.venv/` 是 Python 3.14 的旧环境，仍被 batch1/batch2 trace viewer 使用，不能在未停服务核验前按“旧 venv”删除。
- `runs/<run_id>/`：脱敏配置、事件、调用统计、私有评测和汇总；默认 Git 忽略。
- `runs/README.md`：服务器本地运行目录索引，记录权威批次、历史证据、已被 Git 跟踪的旧文件及清理边界；它本身被 Git 忽略。

## 8. 验证顺序

先验证接口与最小假环境，再验证 H/G 失败无损和三路假 API，最后连接真实 WorkBench 小任务及实际 API。

必须覆盖：重置隔离、finish 不代表成功、私有标签不出现在任何模型请求、多工具响应不静默漏执行、工具名称映射无碰撞、参数错误不写状态、Jev 失败单独计数、超限停止和原子提交失败保留上下文。

只有真实 API 与 WorkBench 执行证据齐全后，才声明 demo 端到端通过；脚本动作测试或 mock API 不能替代该结论。

Jev 触发逻辑、参考提示词与 interval 对照边界见 [jev-compression.md](jev-compression.md)。
