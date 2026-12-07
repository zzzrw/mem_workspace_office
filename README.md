# WorkBuddy Office baseline 评测

当前工作区用于评估 WorkBuddy Office 上的上下文压缩。初版 Stage 4 验收判定 `NO-GO`。基于精修 SFT v2 的四卡 Plan B GRPO 已完成训练、通过四题开发集验收，并完成两轮配对闭环。配对均分小幅增加，Actor 输入 token 增加 24.6%，交付包题在 GRPO 组的一次试验达到 60 次调用上限。 [当前交接](docs/experiment-handoff.md#plan-b-四卡-grpo) · [Plan B 运行手册](scripts/workbuddy_office/README.md#sft-v2-plan-b)

- [当前交接](docs/experiment-handoff.md)记录已验证结果、待解决事项和下一步。
- [Train-free baselines 交接](docs/trainfree-baselines-handoff.md)与[冻结配置 v1](configs/trainfree_baselines_office_v1.json)记录 `obs_masking`、`acon`、`acm` 的接入、`dev-regression` 配对调参及复现命令。
- [CoMem 分阶段实验计划](docs/comem-office-feasibility-plan.md)记录任务划分、验收规则和执行判定。
- [Office 运行手册](scripts/workbuddy_office/README.md)记录环境检查、模型服务、单题评测和 GRPO 短训。
- [上游来源和许可证](docs/provenance.md)记录依赖和数据集来源。
- [A/B/C 历史交接](docs/archive/2026-12-02-ablation-handoff.md)及[归档配置](configs/experiments/archive/abc/)供复现旧实验。旧工作区说明见[原 README](docs/archive/workbench-workspace-readme.md)。

代码在 `src/mem_demo/`，评测入口在 `scripts/workbuddy_office/`，每次运行的有效参数、日志和结果保存在 `runs/<run-id>/`。同一工作区的会话从当前交接页继续。跨机器交接时同步代码、文档、配置和小型结果包，原始轨迹用运行 ID 定位。凭据仅保存在本机忽略文件中。
