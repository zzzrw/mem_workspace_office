# Actor 的逐轮动作提示词

当前版本 `actor-turn-v3`，正文在 `src/mem_demo/prompts.py` 的 `ACTOR_SYSTEM_PROMPT`；`clients.py` 在 Chat Completions 和 Responses 两种请求中使用同一正文。每条 `actor_input` trace 保存 `prompt_version`，具体源码哈希另存于 run 的 metadata。旧 trace 没有版本字段时，需要结合原运行源码判断。

这是提示词工程的一部分：明确每轮决策的边界与输出含义。Actor 读取任务、当前观察、H/G 和最近的动作结果，选择一个下一步动作；控制器执行后，在下一轮给出真实反馈，Actor 再继续规划。任务可以跨多轮完成。每次响应以一个 JSON 对象表示当前动作。

提示词采用正向描述：说明三个动作类型的字段、工具名和参数从哪里取得、各输入字段的含义，以及完成时如何表达有证据支持的结果。工具动作使用 action_space 中的名称与参数规格，命令动作以环境提供的命令能力为前提，finish 表达已完成结果或当前阻塞。正文提供一个完整的示例交互：示例任务与工具规格 → 工具动作 JSON → 环境结果 → 完成动作 JSON；实际工具参数以本轮真实规格为准。

本次修改范围包括提示词集中管理、版本标记和 trace 记录。Memory 与 Clef 提示词及参数保持原值。正式 `configs/local.json` 保留原配置。

提示词表达期望的行为；应用仍分别检查响应完成状态、JSON 结构和 Action 字段。当前中转请求带 `json_object`，其实际约束能力需要实测。文字说明不能保证上游服务一定完成生成或返回符合协议的内容。解析失败继续记录原有诊断。

仓库另有可选的独立适配函数 `mem_demo.dsml.parse_dsml_action`，用于把明确的 DeepSeek 风格 DSML 工具调用文本转换为统一 `Action`。Actor 默认 `response_parser=json`；显式设为 `json_or_dsml` 后，仅在 JSON 语法解析失败时调用该函数。完整 DSML 需要显式 `invoke` 工具名并属于本轮 action_space；多个调用、附加正文或不完整标记拒绝执行。合法 JSON 的 Action 校验失败不会转用 DSML。未完成的 HTTP 生成响应也不会进入该分支。

原始 HTTP 正文与 extracted_text 保持不变；私有 api-calls 文件另记 `response_parse.route/status/normalized_action`，最终 `parsed_result` 记录 Action 校验结果。公开 trace 只记录实际执行的统一动作，不把提供商文本当新证据。Memory/Jev 的解析保持原状。独立函数仍允许离线调用者在明确提供工具名时使用 `allow_fragment=True`，但运行流程不启用片段模式、不从参数猜工具。`string=true/string` 参数保留字符串类型；`string=false` 要求合法 JSON。

## 2026-11-20 split-H/G recent 语义

split_hg 下 H 与 G 各自推进 coverage cursor，不存在单一的“last memory update”。Actor 的 recent 从 `min(h_covered_seq, g_covered_seq)` 开始，保留至少一侧尚未吸收的全部动作-结果对。提示词只同步说明这个实际输入，不新增防御性要求。

旧正文：

```text
- recent contains action-result pairs since the last memory update.
```

新正文：

```text
- recent contains action-result pairs up to the earlier of the H and G
  coverage points: raw history remains available until both stores have
  absorbed it. H and G advance their coverage independently.
```

版本由 `actor-turn-v2` 升为 `actor-turn-v3`。这次 bump 只反映输入语义公式化，避免 trace 把两种不同的 Actor 上下文约定都标成 v2。

## 2026-11-16 失败输入重放与迭代

首版 `actor-turn-v1` 明确逐轮流程，只提供 finish 示例。使用上轮五个失败点的公开 Actor 输入，每个重放一次，保留模型别名 `deepseek-flash`、Responses 接口、Actor 上限 2048 和零重试；仅更换 system prompt。共 5 次请求，环境动作执行 0 次。

| 原 case | 上轮失败 | 本次重放 |
| --- | --- | --- |
| 0001 | 达到输出上限，只有 reasoning 项 | 同样达到输出上限，未取得最终文本 |
| 0004 | 最终文本空白 | 合法 tool_call，名称在当前 action_space 中 |
| 0005 | 最终文本空白 | 最终文本含工具标记，JSON 解析失败 |
| 0006 | 工具标记混入最终文本 | 合法 tool_call，名称在当前 action_space 中 |
| 0007 | 多个连续 JSON 动作 | 合法 tool_call，名称在当前 action_space 中 |

这些是五个特定失败输入的一次重放，3/5 为合法动作，不是总体成功率或稳定性估计；合法动作也不代表任务已经完成。原失败 trace 保留。

产物：`/home/zat/mem_workspace/runs/actor-prompt-20261116/replay-results.json` 保存输入哈希、prompt 哈希、动作或失败诊断和 usage；同目录 `actor-system-prompt.txt` 保存本次正文。v1 从头运行其中三题，三题仍因协议失败中断：1 次空白文本、2 次工具标记混入文本，共 5 次 Actor 和 2 次 Clef 请求，Memory 尚未被触发。因此保留这些结果后继续修改。

`actor-turn-v2` 补入完整工具交互示例并明确 JSON 对象的起止形式，仍使用正向措辞。相同五个失败输入各重放一次，5/5 返回合法 tool_call，工具名均在 action_space 中；累计 5 次 Actor 请求，执行环境动作 0 次。两版重放均保留 2048 token 上限；单次样本仍不能估计总体成功率或排除服务波动。v2 正文与重放存于本目录 `v2/`。

独立 WorkBench 运行、审计与最终结果见同目录 `report.md`。

## v2 完整运行结果

五题从头运行，完整结束 0/5；三题在 Actor 2048 token 上限耗尽时中断，两题在 JSON 后出现附加文本/标记时中断。官方业务状态正确 2/5，有害副作用 0/5，均不能算流程完成。其中 Reese 题完成四次 Memory 候选提交。独立 trace/memory 审计345项，零失败。

两次 `strict json_schema` 接口探测，一次合法、一次仍有额外文本；探测使用8192上限及包装动作结构，不执行工具，不接入正式代码。这不能确定具体故障环节，也未证明当前中转有可靠强约束能力。

最终代码测试151项通过，真实 E2E 未通过；本轮合计60次真实 API请求。下一步重点验证中转的输出转换/原生工具调用与生成预算，提示词 v2 保留为当前清晰协议说明。
