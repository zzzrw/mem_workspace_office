# Office baseline 交接

更新于 2026-12-06。初版 **Stage 4 判定 `NO-GO`**。基于 SFT v2 的 Plan B 四卡 GRPO 已完成 10 步，开发集 Stage 3.5 通过。随后的两轮配对闭环中，均分小幅增加，Actor 调用与输入 token 增加，交付包题有一次达到调用上限。训练与评测容器已退出，所用 GPU 已释放。 [实验计划与判定规则](comem-office-feasibility-plan.md) · [Plan B 结果](#plan-b-四卡-grpo)

## 最新结果

- **训练与开发集。** `Qwen3.5-4B` LoRA SFT 使用 47 条训练样本，来自 6 道题，另有 4 条验证样本。训练跑了 3 轮，第 2 轮验证 loss 最低。实际数据构建关闭了 Actor 探针过滤。Stage 3.5 四题均正常结束，零输出截断，零记忆故障。仅两题实际压缩。股基收益对比的调用数由 17 降至 14，合同抽取由 14 增至 60。 [数据 QC](../runs/stage2-sft-dataset-v1/dataset_qc.json) · [训练摘要](../runs/stage3-sft-qwen35-v1/train_summary.json) · [开发集结果](../runs/stage35-dev-regression-20261206-003947/gate_result.json)
- **独立验收。** `G0`（不压缩）、`G1`（旧官方版）、`G3`（未训练版）、`G4`（SFT 版）各跑四题。正式验收沿用冻结的 Actor 设置。四组各获得四个确定性得分，`G1` 的估值题超时，其余三组四题均正常结束。正式新题采用同批对照。开发集证据来自前一批 Stage 3.5 和下节单独记录的两题诊断。 [Stage 4 判定及逐题数据](../runs/comem-followup-20261206-cVNe2E/stage4/stage4_result.json)

| Stage 4 必压题 | 得分 G0 / G3 / G4 | Actor 调用 G0 / G3 / G4 | 实际压缩次数 G3 / G4 |
| --- | --- | --- | --- |
| 资产估值限额 | 0.9076 / 0.8227 / 0.8152 | 16 / 13 / 19 | 0 / 1 |
| 交付包差异核对 | 0.9398 / 0.9398 / 0.9337 | 20 / 20 / 15 | 1 / 1 |

两道必压题由 `G0` 轨迹提前确定。`G4` 在这两题的累计输入 token 比 `G0` 少 4.4%，做题总耗时增加 65.0%，折算成本增加 43.6%。估值题掉分 0.0924，超过 0.08 的单题底线。四题均分 `G0` 为 0.90833，`G3` 为 0.87243，`G4` 为 0.87770。层 A 未通过，层 B 保留为未判定。 [必压题名单](../runs/comem-followup-20261206-cVNe2E/stage4/gate_manifest.json) · [验收结果](../runs/comem-followup-20261206-cVNe2E/stage4/stage4_result.json)

## GRPO 小规模验证

**训练链路已验证。** 从 `G4` 的 Qwen3.5-4B SFT 权重出发，用单张 A100 40GB 在三道训练题的 11 个压缩边界上跑一轮 LoRA GRPO。每个边界生成 4 份候选摘要，共 44 份，43 份进入冻结 Actor 评分，1 份因生成截断被拒收。11 步更新后有 256 个 LoRA 张量发生变化，峰值保留显存约 37.0 GiB，训练耗时约 32 分钟。128 项测试通过。 [训练参数与指标](../runs/office-grpo-validation-20261206-YIEsUn/training/metrics.json) · [测试日志](../runs/office-grpo-validation-20261206-YIEsUn/pytest.log)

**奖励适配以发布的官方评分器为基础。** 评分时把 Office Bash 的 `command` 映射到 `cmd`，忽略 Bash 的描述字段，并处理正常收尾与批量工具调用。同一批 Actor 回复上，适配分和原始官方分各有 9/11 组出现组内分差，二元匹配有 6/11 组。适配后正确收尾得 10 分，继续调用工具得 0 分。初版适配中错误相似文件名仍可能得分更高（例如错误路径得 8.16、加引号正确路径得 7.00、反转拷贝得 10.00），且完整历史重复回放 11 个边界中有 10 个适配分变化。 [适配实现](../scripts/workbuddy_office/comem_office_action.py) · [初版奖励对照](../runs/office-grpo-validation-20261206-YIEsUn/reward-controls.json) · [初版回放汇总](../runs/office-grpo-validation-20261206-YIEsUn/reward-validation-result.json)

**奖励器修复与 `temp=0` 回放复测（2026-12-06）。** 已修复 [comem_office_action.py](../scripts/workbuddy_office/comem_office_action.py) 的四类误判：① 用 `shlex` 与 `posixpath.normpath` 统一引号/相对路径别名；② 剥离共同前缀 `cd <dir>`（消除原 `_cmd_sim` 因共享 `cd /workspace` 给无关命令打 ~8.2 保底分的问题），并对错误目标文件/产物名强惩罚；③ 为 `cp`/`mv`/`ln`/`rsync` 与重定向区分源/目标方向；④ `Grep`/`Glob` 仅在双方均设 `-i=True` 时忽略正则大小写。21 项动作奖励单测全部通过。并在 [comem_grpo_reward.py](../scripts/workbuddy_office/comem_grpo_reward.py) 新增可选 `actor_temperature` 参数，对 11 个训练边界做 `temperature=0` × 2 轮完整历史回放（22 次）。 [修复前后敏感对照](../runs/office-reward-controls-20261206/sensitivity-comparison.json) · [temp=0 复测结果](../runs/office-reward-controls-20261206/temp0-repeatability.json)
- 敏感对照修复：`equivalent_quoted_path` `7.00 → 10.00`、`real_command_same_artifact_relative_alias` `9.80 → 10.00`、`real_command_wrong_artifact` `9.80 → 6.17`、`similar_wrong_artifact` `8.16 → 5.77`、`similar_wrong_destination` `7.60 → 5.60`、`reversed_copy` `10.00 → 4.48`、`changed_regex_case` `10.00 → 7.00`；11 个历史边界控件仍精确通过。
- 22 次真实回放区分度：二元正负样本分差由旧版 `+1.37`（`8.88 vs 7.51`）提升至新版 `+2.17`（`6.83 vs 4.66`，分离度提升 58%）。
- `temperature=0` 复测波动：二元匹配翻转从 2/11 降至 1/11，收尾边界 `seq32` 稳定为 2/2 收尾（原 1/2），但适配分仍有 9/11 边界出现动作漂移（最大分差 2.33），说明在 `thinking=enabled` 下仅靠 `temperature=0` 无法消除 MaaS 侧推理随机性。

**四题闭环。** 在复用的 `val-closed-loop` 上，以同一个 vLLM 进程、同一个冻结 Actor 和 WorkBuddy 确定性评分器比较 G4 与 G4+GRPO。四题均分从 0.87925 到 0.89485，Actor 输入 token 少 36.7%，做题总耗时少 29.5%。所有题均出分，G4 有一题达到调用上限。 [评测配置](../runs/office-grpo-validation-20261206-YIEsUn/evaluation-plan.json) · [逐题结果](../runs/office-grpo-validation-20261206-YIEsUn/closed-loop-result.json)

| 任务 | 得分 G4 → G4+GRPO | Actor 调用 | 实际压缩 |
| --- | ---: | ---: | ---: |
| 资产估值限额 | 0.9001 → 0.8926 | 10 → 12 | 0 → 0 |
| 保修追偿分摊 | 0.8830 → 0.8830 | 18 → 11 | 1 → 0 |
| 手册通知插入 | 0.8182 → 0.8701 | 8 → 7 | 0 → 0 |
| 交付包差异核对 | 0.9157 → 0.9337 | 60 → 18 | 8 → 1 |

交付包题是本轮唯一两组均实际压缩的任务。两组都在第 14 次 Actor 调用触发首次压缩，G4 达到 60 次上限，G4+GRPO 在 18 次正常收尾。此前 G4 也曾以 15 次调用正常收尾并拿到 0.9337。固定估值和交付包两题的压缩前缀、各用两个种子生成摘要后，GRPO 的下一步动作适配分为 1 胜、1 平、2 负。当前证据只支持这轮观察到的改善，跨次收益仍待验证。 [历史 G4 结果](../runs/comem-followup-20261206-cVNe2E/stage4/run_1/G4/summary.json) · [固定前缀结果](../runs/office-grpo-validation-20261206-YIEsUn/fixed-prefix-result.json)

### 组大小与官方配置

组大小指同一压缩边界生成的候选摘要数。各候选分别接受 Actor 评分，再用组内奖励计算相对优势。同组分数完全相同时，这组没有提供动作奖励的相对偏好。本轮唯一的收尾边界里，4 份候选都让 Actor 继续调用工具，奖励全为 0。组大小和每批输入的独立前缀数是两个参数。 [收尾组日志](../runs/office-grpo-validation-20261206-YIEsUn/training/metrics.json#L118)

| 参数 | 论文附录 H | 官方 GLM 发布脚本 | 本轮 Office |
| --- | --- | --- | --- |
| 每个前缀的候选数 | 16 | 16 | 4 |
| 每批输入的前缀数 | 128 | 16 | 每步 1 个 |
| 摘要模型 | Qwen3-4B | Qwen3-4B SFT | Qwen3.5-4B Office SFT |
| 学习率 / KL 系数 | 1e-6 / 0.01 | 1e-6 / 0.01 | 1e-5 / 0.01 |
| 输入上限 / 摘要上限（token） | 32,768 / 2,048 | 121,072 / 2,048 | 29,000 / 1,536 |
| GRPO 轮数 | 3 | 1 | 1，共 11 步 |

[论文附录 H](https://arxiv.org/html/2605.30842v1#A8) · [固定版官方 GLM 训练脚本](../upstream/CoMem/training/examples/grpo_sum_trainer/run_swebench_qwen3_4b_glm_pv5_2048_v2_grp16.sh) · [本轮实际配置](../runs/office-grpo-validation-20261206-YIEsUn/training/metrics.json)

**`G=4` vs `G=8` vs `G=16` 同源采样分析（2026-12-06，已完成）。** 固定 `G4` 权重与 11 个训练前缀（`temperature=1.0`, `max_tokens=1536`, `enable_thinking=False`），双卡（GPU 6 & 7，生成完即释放）共采样 176 份候选，其中 162 份正常终止（14 份全部为 `crypto-backtest` 长边界触发 `length` 截断：`seq38` 截断 10/16、`seq26` 3/16、`seq20` 1/16）。162 份有效候选由冻结 `deepseek-v4.1-flash` 并发评分（0 错，总计 5.91M token），原始回复完整落盘并离线同时用修复前（`590d136`）与修复后（`a8477fd`）奖励器重算，6 项单测通过。 [分析脚本](../scripts/workbuddy_office/analyze_group_sampling.py) · [176 份生成](../runs/office-grpo-group16-20261206/generations_176.jsonl) · [162 份评分与重算](../runs/office-grpo-group16-20261206/scored_176.jsonl) · [统计报告](../runs/office-grpo-group16-20261206/group16_analysis.json)

| 指标（2,000 次无放回重抽样，修复后 `a8477fd` 适配分） | `G=4` | `G=8` | `G=16`（全量） | 关键说明 |
| --- | ---: | ---: | ---: | --- |
| 平均零方差组比例（无梯度） | **14.30%** | **6.73%** | **0.00%** | 官方分 `14.97% → 11.12% → 9.09%`；二元匹配 `60.85% → 49.00% → 45.45%` |
| 收尾边界 `seq32` 出现 ≥1 份 `stop` 概率 | **45.75%** | **76.25%** | **100.00%** | 16 份中实得 2 份 `stop`（12.5%）；`G=4` 有 54.2% 概率全 0 |
| `crypto-backtest::seq14` 零方差比例 | **73.90%** | **48.65%** | **0.00%** | 仅 1/16 调 `Bash`（4.08），15/16 回头 `Read`（0.00） |
| 组均值估计标准差（基线噪声） | `0.663` | `0.379` | `0.000` | `G=4 → G=8` 基线噪声降 43% |
| 最优候选覆盖率（`max_G / max_16`） | `82.58%` | `90.90%` | `100.00%` | Top-1 命中率 `27.29% → 53.19% → 100.00%` |

- **奖励器修复收益在 162 份真实候选上复现**：`bin+`（51 份）与 `bin-`（111 份）分差由旧版 `+3.38`（`8.92 vs 5.54`）扩大至 **`+4.24`**（`7.47 vs 3.23`），且 0/16 命中边界的虚高分从 `8.4–9.0` 压回 `4.08–4.69`。
- **关键短板与第 2 阶段决策**：① `G >= 8`（优选 `G=16`）是必须项，否则收尾与难边界超半数步数 0 梯度；② **直接用当前 `G4` 上大规模 GRPO 仍不可行**——5/11 个边界（45.5%，含全部 4 个 `crypto-backtest` 边界 `0/64` 与 `html-report::seq20` `0/16`）即使在 `G=16` 下二元动作命中率仍为 **0**，且 `crypto-backtest::seq38::cov30` 在 1,536 token 上限下截断率高达 **62.5%（10/16）**；③ 结合人工摘要收尾对照结论，下一步应按「**先补精修 SFT v2（严格冻结 Actor 同源轨迹 + 开启 Actor 探针与收尾过滤 + 收紧长边界篇幅避免截断）→ 再用 2 卡（1 卡 vLLM 采样 + 1 卡 LoRA 更新）跑 `G=8/16` 中规模 GRPO**」推进，暂不解封 `test-sealed`。 [训练入口](../scripts/workbuddy_office/train_comem_grpo.py) · [运行手册](../scripts/workbuddy_office/README.md#grpo-短训)

## Stage 2B：精修同源 SFT v2 与过闸检验（2026-12-06）

- **同源轨迹补采与数据构建。** 在事前冻结的 14 道训练池内，用冻结 `deepseek-v4.1-flash` 补采 4 轮（`runs/stage1-v2-maas-r1`..`r4`，缓存命中率 94.8%），将严格同源达标池扩至 **12 条轨迹、42 个精确 `K=6` 边界**（5 道题）。经 3 候选教师（`teacher_max_tokens=8192`）、`max_summary_tokens=1100` 硬截断与冻结 Actor 探针 + 收尾硬过滤（`min_probe_adapted_score=4.0`），最终数据集保留 **27 条训练样本**（`html-report`: 17、`board-material`: 7、`crypto-backtest`: 3）+ **2 条验证样本**（`channel-period`: 1、`effective-sop`: 1），摘要长度中位数 **920 tokens**（最大 1,099），全部收尾样本通过 `post_compression_stop_check`。 [轨迹汇总](../runs/stage1-v2-maas-summary.json) · [SFT v2 QC](../runs/stage2-sft-dataset-v2-thr4/dataset_qc.json)
- **训练与合并。** 单卡 A100 跑 3 轮 LoRA（21 步，耗时 640s，峰值显存 23.1 GiB），验证集 loss 由 `0.6851 → 0.5778`，合并权重存 `/data4/zrw/comem_office_sft/qwen35-4b-merged-v2`（`logits_finite=true`）。 [训练摘要](../runs/stage3-sft-qwen35-v2/train_summary.json)
- **过闸检验 B（原 11 边界 `G=8` 抽检，全面通过）。** 88 份生成 **0 截断**，`crypto-backtest::seq38::cov30` 截断率由 **62.5% → 0.0%**，平均生成长度由 `1,025.8 → 881.9 tokens`；`crypto-backtest` 打破 `0/64` 零命中壁垒（`2/32`，适配均分 `2.134 → 3.379`）；收尾边界 `seq32` 收尾率翻倍（**12.5% → 25.0%**，`G=8` 命中率 100%）；整体 `G=8` 混合信号率由 `51.0% → 63.6%`。 [G=8 门控报告](../runs/sft-v2-gate-g8-20261206/group8_analysis.json)
- **过闸检验 A（Stage 3.5 开发集 4 题回归，附带掉分提醒）。** 4/4 正常结束、0 截断、0 记忆故障；合同题调用数由 `G4` 的 60 步压回 **14 步**（1 次压缩、615 tokens），但合同题得分降为 `0.6538`，四题均分 `0.84880`（相对 `G0` `0.94145` 掉分 `0.09265 > 0.05`；其中未压缩的 `analyst-forecast` 由 `0.9067 → 0.8333` 属 Actor 自身波动）。GRPO 完成后需重点复验合同题得分恢复情况。 [Stage 3.5 SFT v2 汇总](../runs/stage35-dev-regression-sft-v2/summary.json)

### Plan B 四卡 GRPO

- 初次 Plan B 在两张 DDP 卡加载模型后退出，未写出训练步或 adapter。同期内核日志在 GPU 5、6 上记录了 `AMD-Vi IO_PAGE_FAULT`。仅对实验进程设置 `NCCL_P2P_DISABLE=1` 后，同两卡通过 NCCL all-reduce 和 DDP 反向传播，在 GPU 1、4 rollout 与 GPU 5、6 训练的拓扑上跑通真实 Office 单步。 [初次日志](../runs/stage2-grpo-v2-planb-pipeline.log) · [NCCL 探针](../runs/stage2-grpo-nccl-probe-9gWXzw/probe.log)
- 单步使用 Plan B 池最长收尾边界（27,835 tokens），8 份候选全部正常结束并获得冻结 Actor 评分，其中 6 份收尾匹配。128 个 LoRA 张量变化，训练卡峰值保留显存 26,616 和 27,688 MiB。已复核整个池的 37 个边界来自 6 道训练题，其中 5 个为收尾边界，全部满足 29,000-token prompt 上限。 [单步指标](../runs/stage2-grpo-office-smoke-o6wYwh/training/metrics.json) · [逐候选审计](../runs/stage2-grpo-office-smoke-o6wYwh/training/office_rewards.jsonl)
- 完整训练配置为 `G=8`、37 个边界、1 轮、每步最多 4 个边界。训练后先对照冻结的 G0 开发集结果执行 Stage 3.5，四题正常结束、零截断、零记忆故障且平均掉分不超过 0.05 才启动配对闭环。 [流水线](../scripts/workbuddy_office/run_stage2_grpo_pipeline.sh) · [开发集验收入口](../scripts/workbuddy_office/check_comem_grpo_dev_gate.py)
- 四卡完整训练共 10 次优化器更新，耗时 39 分 20 秒，逐步保存 10 个检查点。296 份候选中 295 份获得评分，1 份因长度截断被拒，37 组中 34 组有奖励分差。最终 256 个 LoRA 张量变化，两训练卡峰值保留显存 30,554 和 31,324 MiB。权重已合并至 `/data4/zrw/comem_office_sft/qwen35-4b-sftv2-grpo-planb-a100-recovery-20261206-190332`。 [完整训练指标](../runs/stage2-grpo-v2-planb-a100-recovery-20261206-190332/training/metrics.json) · [流水线日志](../runs/stage2-grpo-v2-planb-a100-recovery-20261206-190332/pipeline.log)
- **开发集 Stage 3.5 通过。** 四题正常结束，零输出截断、零记忆故障，均分 0.96385，冻结 G0 均分 0.94145。合同抽取在 SFT v2 和本轮 GRPO 的单次回归中分别得 0.6538 和 0.9615，Actor 调用 14 和 22 次，实际压缩 1 和 2 次。分析师预测与基金表格两题均未触发压缩。 [开发集判定](../runs/stage2-grpo-v2-planb-a100-recovery-20261206-190332/eval/dev_gate_result.json) · [逐题结果](../runs/stage2-grpo-v2-planb-a100-recovery-20261206-190332/eval/grpo-dev/summary.json)
- **两轮配对闭环。** SFT v2 → SFT v2 + GRPO 的均分为 0.88465 → 0.89736，Actor 调用 95 → 132，输入 token 3,426,852 → 4,268,926（+24.6%），正常收尾 8/8 → 7/8。估值题均分 0.8327 → 0.9151，GRPO 组两次均未触发压缩。第二轮交付包在 GRPO 组实际压缩 8 次，达到 60 次 Actor 调用上限，得分 0.9277。同轮 SFT v2 用 11 次调用正常结束，得分 0.9398。该题贡献了 49 次额外调用，其余七个配对试验合计少 12 次。流水线退出码为 0，训练和评测的容器及 GPU 已释放。 [配对汇总](../runs/stage2-grpo-v2-planb-a100-recovery-20261206-190332/eval/paired_summary.json) · [第二轮 GRPO 逐题结果](../runs/stage2-grpo-v2-planb-a100-recovery-20261206-190332/eval/grpo-r2/summary.json)

## 收尾问题对照

- **通用 Actor 收尾提示。** 合同与股基两题各取一个未完成、一个已核验的时刻。三种输入分别使用完整历史、专家摘要、SFT 摘要。每种输入各开关提示一次，共 24 次单步回放。12 对比较中，开关提示均未改变 Actor 选择交付还是继续调用工具。合同完成时，三种输入下 Actor 都继续查。股基完成时，完整历史和 SFT 摘要都直接收尾，专家摘要下仍继续查。 [回放配置与取样](../runs/comem-followup-20261206-cVNe2E/replay-manifest.json) · [回放结果](../runs/comem-followup-20261206-cVNe2E/replay_summary.json)
- **专家整题。** 用写训练摘要的 `deepseek-chat` 在线负责压缩，沿用 6 轮触发设置和 2,048 token 摘要上限。合同题 36 次调用、得分 1.0000，股基题 16 次调用、得分 0.9369，两题均正常结束。与此前 Stage 3.5 的 14/60 次（合同 G0/G4）和 17/14 次（股基 G0/G4）可作单轮对照，解读时需考虑做题轨迹的波动。 [专家整题结果](../runs/comem-followup-20261206-cVNe2E/expert-full/summary.json)

- **人工核对摘要对照（2026-12-06）。** 在上述同一组 4 个开发集快照（`covered_turns` 分别为 12、18、6、6）上，严格基于 `1..covered_turns` 实际工具结果手写 `office-task-state-v2` 摘要（去除虚假 `Open discrepancies` 和计数错误，不虚构后续事实），用冻结 `deepseek-v4.1-flash` 回放默认采样 ×2 + `temperature=0` ×1（共 12 次），并在 `contract_finished` 补 2 次完整历史诊断回放（共 14 次，11 项单测通过）。 [对照脚本](../scripts/workbuddy_office/run_closure_control.py) · [人工摘要](../runs/office-closure-control-20261206/hand_summaries.json) · [回放结果](../runs/office-closure-control-20261206/closure_control_results.json)
  - 未完成节点（`contract_unfinished`、`stock_unresolved`）：人工摘要 6/6（100%）正确继续处理。
  - `stock_finished`：去除专家摘要中的 3 条虚假未决项后，收尾率由专家版的 0/2 恢复至 2/3（`default_1` 与 `temp=0` 均直接 `stop`；仅 `default_2` 因怀疑舍入规则再次查配置）。
  - `contract_finished`：人工摘要仅 1/3 收尾（`default_2` 收尾，`temp=0` 继续核查），与完整历史（含补测共 1/4 收尾，且 `temp=0` 仍继续查列宽）处于同一水平。检查 `reasoning_content` 发现两类非摘要缺陷根因：① 冻结 Actor 即使看到完整历史仍会自发做格式/细节延伸复查；② 在压缩态下 Actor 明确表达对摘要结论的不信任（如原文 `"Summary said identical. Let me quickly verify"`），且初始提示中的自动记忆复核要求进一步放大了该倾向。
  - **阶段结论**：清理摘要虚假未决项是必要卫生条件（能修复 `stock_finished` 这类回退），但 `contract_finished` 型反复核查的主瓶颈在 **Actor 自身收尾判断与对压缩摘要的复核倾向**，单靠扩训摘要器无法根除。 [合同题核验轨迹](../runs/stage35-dev-regression-20261206-003947/G4/workbuddy-office-strict-single-gpu5-contract-extract-L3-014/trial-trajectory.jsonl#L34)

## 早期摘要复测（2026-12-04）

当时的复测使用 `comem-qwen3-4b`、`office-task-state`、K=4、摘要上限 8,192 token、Actor 轮次上限 60，以及每题 600 秒的控制器上限。单张 A100 同时运行两道官方任务，vLLM 采样峰值为两条摘要请求同时执行。Actor 收尾提示未开启。[执行参数、评分和清理记录](../runs/workbuddy-office-comem-repetition-two-Mzdm22iE/summary.json)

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

## 基线入口与可选开关

- CoMem 默认使用 v5、K=4、摘要上限 8,192 token。任务状态提示词和 vLLM 重复检测可分别开启。摘要以 `length`、`repetition`、`abort` 等异常原因结束时会被拒收，Actor 继续使用上一份有效摘要和之后的原文。还没有有效摘要时提供完整原文。轨迹记录提示词版本、拒收原因、实际覆盖位置和模型用量。[开关和运行方式](../scripts/workbuddy_office/README.md#单题-baseline)
- 运行入口的 Actor 收尾开关可追加系统提示，连续三次相同调用得到相同结果时还会附加一次提醒。上节测试的是独立拟定的通用收尾提示，使用历史请求做单步对照。摘要解码复读由 vLLM 重复检测开关处理。 [Actor 收尾提示](../scripts/workbuddy_office/README.md#单题-baseline)

## 早期 50 题整批设想

以下是 2026-12-04 的整批评测准备事项。当前实验的选题和决策以 [分阶段计划](comem-office-feasibility-plan.md) 为准。

- 明确要跑的 baseline 及其配置，锁定 Actor、CoMem 模型、提示词、摘要预算和轮次上限。论文的异步流程和 2,048 token 预算与当前同步 Office 配置存在差异。
- 稳定产出可用摘要的方案待定。做提示词对照时可以固定失败前缀和解码设置，记录摘要能否正常结束、是否保留实际工具证据，以及 Actor 输入最终是否缩短。
- 单题入口可跑 full context 和 CoMem。现有 Office 顺序队列只传任务 ID，可跑默认 full context；CoMem 的 50 题选题、断点和汇总仍待接入。先从少量正式配置的题验证评分与清理，再发起整批。
- 跨机器同步前确认权威仓库。每批记录有效参数、源码标识、数据集校验值、各题得分和失败原因，长日志留在对应运行目录。如果用这 50 题来改提示词或做微调，另留独立任务用于最终评测。
