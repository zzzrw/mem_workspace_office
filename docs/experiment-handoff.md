# Office baseline 交接

更新于 2026-12-04。当前目标是跑 WorkBuddy Office v1.0 的 50 道官方题，拿到 baseline 的最终得分和实际上下文用量，再判断是否微调。A/B/C [配置](../configs/experiments/archive/abc/)和[历史交接](archive/2026-12-02-ablation-handoff.md)已归档。

本轮评测已暂停，50 题未启动。已完成的复测保留在 `runs/`，本轮创建的评测容器和 CoMem 服务已清理。

## 摘要复测

最新复测使用 `comem-qwen3-4b`、`office-task-state`、K=4、摘要上限 8,192 token、Actor 轮次上限 60，以及每题 600 秒的控制器上限。单张 A100 同时运行两道官方任务，vLLM 采样峰值为两条摘要请求同时执行。Actor 收尾提示未开启。[执行参数、评分和清理记录](../runs/workbuddy-office-comem-repetition-two-Mzdm22iE/summary.json)

| 任务 | 得分 | 单题耗时 | 摘要验收 |
| --- | ---: | ---: | --- |
| 股票与基金收益对比 | 0.9928 | 3 分 49 秒 | 8,192 token 时触顶一次，16 token 时因重复终止一次 |
| 基金产品归一 | 0.9076 | 2 分 42 秒 | 2,933 token 时因重复终止一次 |

三次异常摘要均被拒收，覆盖位置一直为 0，两题用完整原文完成。重复检测的提前终止和原文回退在真题上均已验证。两题得分无法用于判断被拒收摘要的质量。[股票收益报告](../runs/workbuddy-office-comem-repetition-two-Mzdm22iE/workbuddy-office-strict-single-gpu5-stock-fund-return-compare-L3-010/report.json) · [基金归一报告](../runs/workbuddy-office-comem-repetition-two-Mzdm22iE/workbuddy-office-strict-single-gpu5-fund-product-table-normalize-L3-017/report.json)

- **同一前缀开关对照**。打开重复检测后，股票收益的历史请求从 8,192 token 触顶变为 1,373 token 时因重复终止。基金归一的历史请求仍然触顶。该次回放保留了结束原因和用量，生成正文未保存，具体触顶原因待查。[前缀回放](../runs/workbuddy-office-comem-repetition-two-Mzdm22iE/summary.json)
- **提示词证据**。三个 Office 任务的六个历史前缀上，任务状态版与 v5 的累计输出分别为 5,078 和 24,643 token，减少 79.4%，触顶次数由 1 次降到 0 次。真实任务仍出现复读和截断，实跑中的稳定性改善尚未验证。股票收益题的 v5 同任务运行接收了 12/13 份摘要，新版加重复检测的复测接收了 0/2 份，两次运行的 Actor 轨迹不同。这些结果不足以把差异单独归因于提示词或模型能力。[离线重放](../runs/comem-office-prompt-transfer/assessment.json) · [股票收益 v5 报告](../runs/workbuddy-office-comem-four-smoke-5csh9aNq/workbuddy-office-strict-single-gpu5-stock-fund-return-compare-L3-010/report.json)
- **双卡四路**。v5 组有三题出分，基金归一到 15 分钟时中止。采样观察到一条摘要请求从等待进入执行。任务状态版的后续四路组观察到四条摘要请求同时执行，按要求停止时已有分析师预测提取和基金归一两题出分，其余两题保留了中止轨迹。[v5 四路指标](../runs/workbuddy-office-comem-four-smoke-5csh9aNq/vllm-metrics.jsonl) · [任务状态四路指标](../runs/workbuddy-office-comem-task-state-four-smoke-C9wB3Ldi/vllm-metrics.jsonl) · [任务状态四路停跑记录](../runs/workbuddy-office-comem-task-state-four-smoke-C9wB3Ldi/summary.json)

## 可复用的环境与结果

- 环境、模型下载、CoMem 初始接入和早期 smoke 由 agy 完成。来源会话 ID 为 `1f5d58ac-1c65-4ae1-aec0-efed013484f1`，已通过 agy CLI 取回交接并和本机文件核对。Python、模型路径、服务启停和运行命令统一见[运行手册](../scripts/workbuddy_office/README.md)。
- **agy 单题 smoke**：原本地 CoMem 跑通分析师预测提取，得分 **0.9367（281/300）**，strict 审计与 Docker 清理均通过。该结果来自早期投影实现。[报告](../runs/workbuddy-office-strict-single-ab9a41971ac286e8/report.json)
- **早期回测对照**。同一回测题 full context 得分 **0.7549（1,361/1,803）**。早期 CoMem 的 **0.7751** 涉及旧摘要被重复提交并删掉历史，仅用于故障分析。后来 8,192 重跑时拒收了三次长度截断，主动停在第 37 次 Actor 调用，未评分。停跑时一次 `abort` 被误提交，该情形已纳入当前拒收逻辑。[Full context](../runs/workbuddy-office-strict-single-25799626680a4583/report.json) · [早期 CoMem](../runs/workbuddy-office-strict-single-81edebd7047a4db3/report.json) · [停跑报告](../runs/workbuddy-office-strict-single-64c947a4ffa8ad90/report.json)

## 当前实现

- CoMem 默认使用 v5、K=4、摘要上限 8,192 token。任务状态提示词和 vLLM 重复检测可分别开启。摘要以 `length`、`repetition`、`abort` 等异常原因结束时会被拒收，Actor 继续使用上一份有效摘要和之后的原文。还没有有效摘要时提供完整原文。轨迹记录提示词版本、拒收原因、实际覆盖位置和模型用量。[开关和运行方式](../scripts/workbuddy_office/README.md#单题-baseline)
- Actor 收尾提示可单独开启，连续三次相同调用得到相同结果时发出一次提醒。有本地测试覆盖，尚未在真题中验证效果。它处理的是工具复核阶段的停滞，摘要解码复读由独立的检测开关处理。[Actor 收尾提示](../scripts/workbuddy_office/README.md#单题-baseline)

## 50 题开始前

- 明确要跑的 baseline 及其配置，锁定 Actor、CoMem 模型、提示词、摘要预算和轮次上限。论文的异步流程和 2,048 token 预算与当前同步 Office 配置存在差异。
- 稳定产出可用摘要的方案待定。做提示词对照时可以固定失败前缀和解码设置，记录摘要能否正常结束、是否保留实际工具证据，以及 Actor 输入最终是否缩短。
- 单题入口可跑 full context 和 CoMem。现有 Office 顺序队列只传任务 ID，可跑默认 full context；CoMem 的 50 题选题、断点和汇总仍待接入。先从少量正式配置的题验证评分与清理，再发起整批。
- 跨机器同步前确认权威仓库。每批记录有效参数、源码标识、数据集校验值、各题得分和失败原因，长日志留在对应运行目录。如果用这 50 题来改提示词或做微调，另留独立任务用于最终评测。
