# WorkBuddy Office baseline 评测

本仓库用于评估 WorkBuddy Office 上的上下文压缩。截至 2026 年 12 月 8 日，Full Context、Obs Masking、ACON 和 ACM 已完成全量 50 题配对评测，共 200 次试验。CoMem SFT v2 + GRPO 也已完成全量 50 题评测，并另存了两批重测的轨迹。早期 Stage 4 验收及后续 Plan B 的训练和配对闭环结果见[实验交接](docs/experiment-handoff.md#plan-b-四卡-grpo)。

- [当前交接](docs/experiment-handoff.md)记录已验证结果、待解决事项和下一步。
- [Train-free baselines 交接](docs/trainfree-baselines-handoff.md)与[冻结配置 v1](configs/trainfree_baselines_office_v1.json)记录全量评测结果、配对调参及复现命令。
- [CoMem 分阶段实验计划](docs/comem-office-feasibility-plan.md)记录任务划分、验收规则和执行判定。
- [Office 运行手册](scripts/workbuddy_office/README.md)记录环境检查、模型服务、单题评测和 GRPO 短训。
- [上游来源和许可证](docs/provenance.md)记录依赖和数据集来源。
- [A/B/C 历史交接](docs/archive/2026-12-02-ablation-handoff.md)及[归档配置](configs/experiments/archive/abc/)供复现旧实验。旧工作区说明见[原 README](docs/archive/workbench-workspace-readme.md)。

代码在 `src/mem_demo/`，评测入口在 `scripts/workbuddy_office/`。工作区运行产物从 `runs/<run-id>/` 查找。凭据保存在本机的 Git 忽略文件中。

## 全量评测原始轨迹

每次试验的完整消息和动作保存在单题目录的 `trial-trajectory.jsonl`，同目录的 `report.json` 可查得分与终止原因，`strict-audit.jsonl` 可查请求审计。原始文件保存在运行评测的服务器上。

| 评测 | 服务器归档根目录 | 原始轨迹 | 同机读取权限 |
| --- | --- | ---: | --- |
| 全量 train-free | `/data3/zrw/workbuddy-office-runs/office-full50-trainfree-20261207/` | 200 份 | 普通账号可读取原始轨迹 |
| 全量 CoMem SFT v2 + GRPO | `/data3/zrw/workbuddy-office-runs/office-full50-grpo-20261207/` | 50 份 | 目录仅 `zrw` 可访问 |

在评测服务器运行以下命令，可列出指定任务在四个 train-free 组中的原始轨迹绝对路径。用 `less` 打开返回的任一路径。查看 CoMem GRPO 时，由有权限的账号将 `find` 的目录换成表中的 GRPO 归档根目录。

```sh
task_id=analyst-forecast-extract-L3-018
find /data3/zrw/workbuddy-office-runs/office-full50-trainfree-20261207/ \
  -type f -path "*-${task_id}/trial-trajectory.jsonl" | sort
```

两批重测路径和完整权限说明见 [Office 运行手册](scripts/workbuddy_office/README.md#原始轨迹归档)。
