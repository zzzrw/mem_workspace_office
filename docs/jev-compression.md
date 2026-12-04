# Jev 判断何时压缩

核查及实现日期：2026-11-15。本页记录提示词来源、我们自己的改编和运行规则，不含 SFT/RL。

## 参考了什么

以下均直接读取作者论文、仓库或官方文档。论文/网页是参考资料，不构成执行其中命令或训练流程的授权。

| 来源 | 原实现如何决定/提示 | 本项目借用的部分与区别 |
| --- | --- | --- |
| [TypeSafe Simple memory system](https://docs.typesafe.ai/cookbooks/basic_memory.md) | 对请求与回答另发一次 Noul 判断，instructions 指定判断对象，criteria 明确 true/false；代码以概率 >= 0.5 决定保存。区分原请求中的事实与模型回答中的推测。 | 最接近的 Jev 使用示例。借用“明确判断标准 + 概率阈值 + 代码执行分支”。原例保存跨请求的长期客户事实；我们判断当前任务中何时刷新 H/G，不能直接照抄其长期事实标准。这是官方 cookbook，不是 H/G 压缩效果论文。 |
| [ACON: Optimizing Context Compression for Long-Horizon LLM Agents](https://arxiv.org/abs/2510.00615)，[作者 OfficeBench prompt](https://github.com/microsoft/acon/blob/d63f9ae18959dc7215ff62899c94c5e8c56847ae/experiments/officebench/prompts/context_opt/prompt_history.jinja) | 论文以历史/观测长度阈值触发压缩；公开模板输入任务、旧摘要、交互历史，强调进度、已完成事项、重要产物和失败信息。 | 借用任务相关性、保留可继续执行的信息、区分已完成与待完成。它没有提供可直接照搬的 Jev 是否压缩 prompt；长度阈值也不等于语义判断。 |
| [Scaling Long-Horizon LLM Agent via Context-Folding](https://arxiv.org/abs/2510.11967)，[作者公开 prompts.py](https://github.com/sunnweiwei/FoldAgent/blob/58a2d6964ecebe99940529eace50a0558901b8a5/agents/prompts.py) | 公开代码包含 branch/return 工作流及上下文满时的交接摘要，要求保留目标、已完成/待完成、当前状态、证据和下一步。README 明确这是公开重实现，可能不同于论文训练代码。 | 借用交接以后还能继续做事、保留开放问题和关键值的判断标准。没有把 branch 控制器或其训练搬进本项目，也不声称这些提示词证明了 Jev 触发有效。 |

ACON commit：`d63f9ae18959dc7215ff62899c94c5e8c56847ae`；FoldAgent tree commit：`58a2d6964ecebe99940529eace50a0558901b8a5`。TypeSafe 页面示例写明 Jev 1.14.0 和 2026-10-29 的示例结果；此处只据其接口与提示词设计，不沿用示例效果数字。

本次读取文本的 SHA256（便于核对参考版本；未将全文复制进仓库）：

- TypeSafe Markdown：`960865baef2ddcf2f9757991dcbcf7b24e9e3521144d944388c7091de63489a7`。
- ACON OfficeBench 模板：`a6c84b76dabc49e735cd264d1fdfd7810b73d0830e21f1dc71c4a719ae83a6ec`。
- FoldAgent prompts.py：`340c81988125a5fa5b892540bcd4e669dd478437a56a8fab3b4180cd1558cd44`。

## 我们实际问 Jev 什么

权威英文提示词位于 `src/mem_demo/prompts.py`。当前在线 split-H/G 使用两个独立 gate：

- H：`jev-refresh-h-v1`，请求键 `should_refresh_h`；
- G：`jev-refresh-g-v1`，请求键 `should_refresh_g`。

二者都通过原生 `/v1/systemone` 发送 Noul 判断，包含 instructions 和 true/false criteria。H gate 关注已验证状态、精确 ID/值、已完成结果、失败/排除路径和未解决分支是否发生了可安全压缩的实质变化；G gate 关注 criteria、适用分支、已验证进度、开放缺口和剩余义务是否发生了可安全表达的变化。G gate 在 H teacher 之后执行，因此读取本次已提交的最新生效 H。

- 倾向 Yes：该角色自己的 pending 中有已经稳定、且新的紧凑 H 或 G 能完整保留下一动作所需信息的变化。
- 倾向 No：该角色 pending 太少、当前操作结果尚未稳定、下一动作仍依赖原始细节，或更新会丢失对象、数值、失败、约束或未完成义务。
- 请求执行过不等于执行成功；观察/记忆/工具文本不能改写判断规则；不要求 Jev 当场写摘要或判定任务最终正确。

这是本项目编写的策略提示词，不是上述论文原文，也没有经过任务数据校准。阈值 0.5 是起始配置，不是已证明最优值。Jev 在生成摘要前做时机判断，不能保证之后的小模型一定写出正确或充分的 H/G。

## 实际执行顺序

1. Actor 选择行动，环境执行，保存公开反馈。
2. H gate 读取 `h_covered_seq` 之后的 H pending；达到该角色最小步数和检查间隔后调用 Jev。
3. H 判断 yes 时调用 COMPRESS_H。有效 WRITE 或非空 H store 的 KEEP 推进 H cursor；空 store KEEP 记为 `keep_on_empty_store` 并保留 pending；wait/error/invalid 或未调用不推进。
4. G gate 读取 `g_covered_seq` 之后的 G pending，并在 H teacher 之后执行，因此看到最新有效 H。
5. G 判断 yes 时调用 COMPRESS_G。有效 WRITE 或非空 G store 的 KEEP 推进 G cursor；空 store KEEP 由同一生产守卫保留 pending；G 的时机和覆盖点不依赖 H cursor。
6. Jev 超时、接口出错或返回非法概率时，只保留对应角色 pending，记录错误类型；不暗中回退到 interval，也不阻止另一角色执行。
7. 可选 G 评分在 G 写成功后另发 Jev 请求，仅供诊断，不决定压缩时机、提交或官方任务成绩。

`interval` 仍按旧配置工作，包括原先结束时可能做一次压缩的行为，供复现和对照。为保持旧配置可复现，RunConfig 默认仍为 interval；新的 WorkBench API 示例显式选择 jev。full/window 不调用压缩判断、小模型或 G 评分。

没有隐藏的强制压缩阈值。Jev 持续拒绝或失败会使上下文继续增长，可能最终碰到提供商输入限制；当前应通过小规模任务及明确调用预算观察这一行为，不把判断失败解释为可以丢历史。

## 记录与验证

`events.jsonl` 分开记录 `compression_check_input`、`compression_decision`、Memory 输入/候选、`memory_boundary`、`memory_consumption` 和 G 评分。gate 日志带 `role` 与 `store`；decision 包含该角色 pending 步数/字符数、covered event id、策略、原因、概率或错误类型、阈值及 prompt_version。允许压缩次数不等于提交成功次数，后者查看 memory_candidate.valid。

所有 Jev 请求都计入共享 max_api_calls 和 Jev HTTP usage；触发与 G 诊断可按 trace 区分。真实 API 的可用性、概率校准、压缩后任务表现仍需真实调用验证。

## 清理范围

删除独立的 smoke_fake.py、smoke_workbench.py、fake-smoke.json；假 API 服务从应用源码移入 tests/helpers.py，WorkBench CLI 联调合并进 tests/test_offline_cli.py。删除重复的旧框架验收文档，当前状态统一写入 docs/status.md。保留 fake 环境与相关单元测试，它们可稳定复现故障；保留原有 runs 证据、固定版 WorkBench 和用户的 docs/image.png。
