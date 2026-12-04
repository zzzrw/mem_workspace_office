# Office baseline 交接

更新于 2026-12-04。当前目标是跑 WorkBuddy Office v1.0 的 50 道官方题，拿到 baseline 的最终得分和实际上下文用量，再判断是否微调。A/B/C [配置](../configs/experiments/archive/abc/)和[历史交接](archive/2026-12-02-ablation-handoff.md)已归档。

## 可复用的环境与结果

- 环境、模型下载、CoMem 初始接入和早期 smoke 由 agy 完成。来源会话 ID 为 `1f5d58ac-1c65-4ae1-aec0-efed013484f1`，已通过 agy CLI 取回交接并和本机文件核对。Python、模型路径、服务启停和运行命令统一见[运行手册](../scripts/workbuddy_office/README.md)。
- **agy 单题 smoke**：原本地 CoMem 跑通分析师预测提取，得分 **0.9367（281/300）**，strict 审计与 Docker 清理均通过。该结果来自早期投影实现。[报告](../runs/workbuddy-office-strict-single-ab9a41971ac286e8/report.json)
- **Codex 核对与对照**：同一回测题 full context 得分 **0.7549（1,361/1,803）**。早期 CoMem 的 **0.7751** 涉及旧摘要被重复提交并删掉历史，仅用于故障分析。后来 8,192 重跑时拒收了三次长度截断，主动停在第 37 次 Actor 调用，未评分。停跑时一次 `abort` 被误提交。[Full context](../runs/workbuddy-office-strict-single-25799626680a4583/report.json) · [早期 CoMem](../runs/workbuddy-office-strict-single-81edebd7047a4db3/report.json) · [停跑报告](../runs/workbuddy-office-strict-single-64c947a4ffa8ad90/report.json)
- **提示词候选**：三个额外 Office 任务的六个历史前缀上，「任务状态交接」版累计少生成 **79.4%** token，核心任务状态仍可辨认。证据仅来自重放，尚未测端到端得分。正式候选仍需固定提示词和预算。[重放统计](../runs/comem-office-prompt-transfer/assessment.json)

## 50 题开始前

- 明确要跑的 baseline 及其配置，锁定 Actor、CoMem 模型、提示词、摘要预算和轮次上限。代码目前默认 v5 / 8,192。论文口径 2,048 和 Office 提示词对照均未定为这轮正式设置。
- 补齐 CoMem 摘要提交校验。当前只拒 `length` 和一字未变的摘要，仍会接收 `abort`。同时记录原文回退和 Actor 实际输入量，便于与 full context 比较。
- 单题入口可跑 full context 和 CoMem。现有 Office 顺序队列只传任务 ID，可跑默认 full context；CoMem 的 50 题选题、断点和汇总仍待接入。先从少量正式配置的题验证评分与清理，再发起整批。
- 本副本没有可用的 Git 工作树元数据。跨机器同步前确认权威仓库。每批记录有效参数、源码标识、数据集校验值、各题得分和失败原因，长日志留在对应运行目录。如果用这 50 题来改提示词或做微调，另留独立任务用于最终评测。
