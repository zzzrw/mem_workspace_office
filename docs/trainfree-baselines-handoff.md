# WorkBuddy Office Train-Free Baselines 交接文档

更新于 2026-12-07。分支 `feat/train-free-baselines`，开发工作树 `/home/zrw/mem_workspace_office/.worktrees/train-free-baselines`（主工作区保持未改动）。已完成三种 train-free baseline（`obs_masking`、`acon`、`acm`）的工程接入、代理集成、`dev-regression`（4 题）调优与冻结配置 `v1`、正式运行前 Codex 审计与 P0/P1 修复，以及 **全量 50 题 × 4 组（200/200 trials，100% 通过严格审计与清理校验）** 的配对评测。结果已完整归档至 `/data3/zrw/workbuddy-office-runs/office-full50-trainfree-20261207/`，临时 vLLM 容器与暂存目录已全部清理，GPU 4 已释放。

- **全量 50 题最终汇总（`/data3`）**：[summary.json](file:///data3/zrw/workbuddy-office-runs/office-full50-trainfree-20261207/summary.json) · [comparison.md](file:///data3/zrw/workbuddy-office-runs/office-full50-trainfree-20261207/comparison.md)
- 冻结配置：[configs/trainfree_baselines_office_v1.json](../configs/trainfree_baselines_office_v1.json)
- Codex 运行前审计报告：[codex-audit-pre-full50.md](../runs/codex-audit-pre-full50.md)
- `dev-regression` 原始汇总：[summary.json](../runs/dev-regression-trainfree-20261206-230506/summary.json) · [comparison.md](../runs/dev-regression-trainfree-20261206-230506/comparison.md)
- 单题冒烟归档：[smoke summary.json](../runs/trainfree-baselines-smoke-20261206-220332/summary.json)
- 运行手册：[scripts/workbuddy_office/README.md](../scripts/workbuddy_office/README.md#train-free-baselineobs_masking--acon--acm)

---

## 1. 已接入模块与核心机制

| 模块 / 入口 | 职责与关键实现 | 单元测试 |
| --- | --- | --- |
| [obs_masking_core.py](../src/mem_demo/benchmarks/workbuddy_office/baselines/obs_masking_core.py) | **Observation Masking**（*The Complexity Trap*, arXiv:2508.21433）：`OfficeObsMaskingCore` 按滑动窗口 $M$ 原样保留最近 $M$ 轮及全部 `assistant` 推理/动作，将更早的 `tool` 返回替换为行数占位符；零额外 LLM 开销。 | [test_obs_masking_core.py](../tests/workbuddy_office/test_obs_masking_core.py) |
| [acon_core.py](../src/mem_demo/benchmarks/workbuddy_office/baselines/acon_core.py) | **ACON**（arXiv:2510.00615）：`ACONCompressor` + `OfficeACONCore` 实现自然语言 guideline 双路压缩（大观察值 $T_{\text{obs}}$ 缓存替换 + 增量历史 $T_{\text{hist}}$ 摘要），严格校验 `finish_reason == "stop"` 并 fail-safe 回退原文。 | [test_acon_core.py](../tests/workbuddy_office/test_acon_core.py) |
| [acm_core.py](../src/mem_demo/benchmarks/workbuddy_office/baselines/acm_core.py) | **ACM**（arXiv:2607.23809）：`ACMContextLLM` + `OfficeACMCore` 在代理层注入 strict 虚拟工具 `manage_context` 与 `query_memory`，支持 `keep_recent_turns` 与无损归档落盘（`acm_archives/summary_*.json`），不修改冻结 CBC Docker 镜像。 | [test_acm_core.py](../tests/workbuddy_office/test_acm_core.py) |
| [strict_proxy.py](../src/mem_demo/benchmarks/workbuddy_office/strict_proxy.py) | 接入 `obs_masking` / `acon` / `acm` 三种 `WB_OFFICE_MEMORY_MODE`；实现 `projection_changed` 注入检测及 ACM 虚拟工具拦截循环（纯虚拟调用内循环、混合调用剥离、工具 schema 哈希锁定、`strict-audit.jsonl` 与 `trial-trajectory.jsonl` 1:1 对账）。 | [test_trainfree_baselines_proxy.py](../tests/workbuddy_office/test_trainfree_baselines_proxy.py) |
| [run_single_strict.py](../scripts/workbuddy_office/run_single_strict.py) | 扩展 `--baseline {comem,obs_masking,acon,acm}` 及超参 CLI（`--obs-mask-window`、`--acon-*`、`--acm-*`）。 | [test_single_strict_config.py](../tests/workbuddy_office/test_single_strict_config.py) |
| [run_trainfree_baselines_eval.py](../scripts/workbuddy_office/run_trainfree_baselines_eval.py) | 多组配对评测编排器：并发调度多组任务，计算加权缓存命中率、有效输入成本 `cache_miss + 0.1 * cache_hit`、压缩与延迟指标，支持 `--resume` 与 `--dry-run`。 | [test_trainfree_baselines_eval.py](../tests/workbuddy_office/test_trainfree_baselines_eval.py) |

---

## 2. 工程与实验关键发现

1. **ACON 历史触发口径修复与阈值调优**：
   - 初版 `_active_history_chars()` 误将 `history_summary` 与 `keep_recent_turns` 计入历史长度，导致达到阈值后每步重复压缩（单题 20 次压缩、411s 延迟超时）；改为 `_compressible_history_chars(target_cover)` 仅统计未覆盖可压缩区间 `covered_turns .. target_cover` 后消除循环。
   - 在 `dev-regression` 上进一步发现 `contract-extract-L3-014` 与 `fund-product-table-normalize-L3-017` 的正常文件读取集中在 **4.8k–8.2k 字符**，`obs=4000 / hist=16000` 及 `obs=10000 / hist=24000` 在零样本 `Qwen3.5-4B` 下均因高频压缩引发核查循环（2/4 正常收尾）。将阈值放宽至 **`obs=16000, hist=48000, keep_recent=4`** 后恢复 **4/4 正常收尾、0 拒收**，有效成本降 13.2%。
   - **边界说明**：当前冻结组 `acon_o16k_h48k_r4` 使用零样本静态 guideline（`ACON-init`）+ 裸 `Qwen3.5-4B`；如需激进压缩阈值，可在 `train-feasibility` 上跑原论文的无梯度 guideline 优化并通过 `WB_OFFICE_ACON_OBS_GUIDELINE_PATH` / `WB_OFFICE_ACON_HIST_GUIDELINE_PATH` 传入。
2. **ACM（prompt-guided train-free）连续性与检查点提示**：
   - 未经 post-training 的 `deepseek-v4.1-flash` 在被动提示下 0 次调用 `manage_context`；改为显式 `[Context Management Checkpoint]` 后虽稳定归档，但若清空全部已确认历史（`keep_recent_turns=0`）会导致单题步数从 12 步膨胀至 31 步。
   - 新增 `--acm-keep-recent 2` 并在 `soft_hint_turns=8`（基于 `archivable = transitions - keep_recent - covered_turns`）触发后，`acm_h8_r2` 实现 **4/4 正常收尾**、全场最低调用数（48 次）与最短耗时（507.7s）；但受 `8+2` 门槛影响，4 题开发集中仅 `contract-extract-L3-014`（23 步）触发 1 次归档且全程未触发 `query_memory`。
3. **主分支重复提醒与交付检查的适用性排查**：
   - 离线用 `strict_proxy._reached_three_identical_tool_turns` 回放 `acon_o4k_h16k_r2` 的两道死循环轨迹（58 步与 60 步），触发次数均为 **0**（Actor 每次微调 Python/Bash 查询脚本，非连续 3 轮字节级完全重复）。
   - 主分支未提交的 `delivery_report_check.py` 仅针对 `delivery-package-readonly-diff` 校验特定 YAML 报告，不适用于通用题集。
   - 正式对照沿用 `WB_OFFICE_ACTOR_FINISH_GUIDANCE=0`，保持各组变量干净。

---

## 3. `dev-regression`（4 题）8 组配对评测与冻结选型

固定设置：`deepseek-v4.1-flash`（MAAS）、`--max-turns 60`、`--agent-timeout-sec 600`、`concurrency=2`、`WB_OFFICE_ACTOR_FINISH_GUIDANCE=0`；本地压缩器 `/data3/zrw/models/Qwen3.5-4B`（`enable_thinking=False`）。

| 组别 | Baseline | Normal 收尾 | Mean Reward | Actor Calls | Prompt Tokens | Cache Hit | Eff. Cost Units | 压缩题数 / 次数 | Mem 耗时 | 总墙钟 | 结论 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`full`**（`G0`） | `full` | 4/4 | 0.93563 | 68 | 2,226,858 | **93.7%** | 349,674.0 | 0 / 0 | 0.0s | 578.0s | 对照基准 |
| **`obs_masking_m6`** | `obs_masking` | **4/4** | **0.95685** | 60 | 1,787,836 | 62.4% | 783,176.8 | **4 / 28** | 0.0s | 603.9s | **冻结胜出** |
| `obs_masking_m10` | `obs_masking` | 4/4 | 0.93752 | 66 | 2,313,593 | 71.8% | 818,412.2 | 2 / 22 | 0.0s | 608.6s | 仅 2/4 题触发 |
| `acon_o4k_h16k_r2` | `acon` | 2/4 | 0.69148 | 140 | 2,898,452 | 84.8% | 685,920.8 | 4 / 50 | 743.7s | 1552.1s | 过激压缩超时 |
| `acon_o10k_h24k_r2` | `acon` | 2/4 | 0.92768 | 159 | 3,554,814 | 86.0% | 803,146.8 | 3 / 34 | 424.0s | 1587.9s | 高频摘要触发循环 |
| **`acon_o16k_h48k_r4`** | `acon` | **4/4** | 0.92815 | **57** | **1,504,595** | 88.7% | **303,404.6** | 2 / 2 | 20.0s | 519.9s | **冻结胜出** |
| **`acm_h8_r2`** | `acm` | **4/4** | **0.93830** | **48** | **1,416,166** | 87.2% | **304,831.6** | 1 / 1 | 10.1s | **507.7s** | **冻结胜出** |
| `acm_h6_r2` | `acm` | 4/4 | 0.95322 | 82 | 2,328,706 | 89.6% | 450,139.6 | 1 / 5 | 52.5s | 704.8s | 长题步数膨胀 |

---

## 4. 全量 50 题（200/200 trials）正式配对评测结果

- **归档路径**：`/data3/zrw/workbuddy-office-runs/office-full50-trainfree-20261207/`（[summary.json](file:///data3/zrw/workbuddy-office-runs/office-full50-trainfree-20261207/summary.json) · [comparison.md](file:///data3/zrw/workbuddy-office-runs/office-full50-trainfree-20261207/comparison.md)）
- 每组的单题目录保留 `trial-trajectory.jsonl`，与 `report.json` 和 `strict-audit.jsonl` 同目录。按任务查找的方法和服务器读取权限见[原始轨迹归档](../scripts/workbuddy_office/README.md#原始轨迹归档)。
- **运行前审计与修复**：
  - 提交 `3db8891` 补全峰值上下文（`max_prompt_tokens` / `mean_prompt_tokens_per_call`）、`by_category`、临时 `harness-rootfs.tar` / `.workspace/tmp/staged/` 清理、跨盘 `--archive-dir` 与 `--merge-summaries`。
  - Codex 只读审计（[codex-audit-pre-full50.md](../runs/codex-audit-pre-full50.md)）指出 1 个 P0 与 5 个 P1 工程缺陷，全部在提交 `0a17224` 修复并通过 `232 passed, 1 skipped`（含 `test_stage0_runners.py`）：禁止重叠 staging/archive 根目录、禁止无 `--resume` 覆盖已有归档、原子跨盘归档与 `.archive-complete.json` 校验、超时先发 `SIGTERM` 留 90s 优雅清理、ACM 内部虚拟轮次不误计入 `hit_max_turns`、未过审分数不计入均值。
  - 首轮 200 题中个别长思考题撞到 `strict_proxy.py` 硬编码的 `120s` 非流式上游 `ReadTimeout`，在提交 `02acf03` 改为 `WB_OFFICE_UPSTREAM_TIMEOUT_SECONDS`（多题评测默认 `300s`）并仅对超时失败题 `--resume` 补齐；全部 200/200 题均使用同一 `deepseek-v4.1-flash`（MAAS）端点，未发生跨端点混用，`200/200` 通过 `strict_audit` 与 `docker.cleanup_passed`，0 记忆故障。

### 4.1 全量 50 题主表（同预算：`max-turns=60`, `agent-timeout-sec=600`, `WB_OFFICE_ACTOR_FINISH_GUIDANCE=0`）

| 组别 | Baseline | Passed / Scored | Normal 收尾 | Mean Reward | Actor Calls | Prompt Tokens | Completion Tokens | Cache Hit | Eff. Cost Units | Peak Ctx (Max / Mean) | 压缩题数 / 次数 | Mem Tokens (P / C) | Mem 耗时 | 总墙钟 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`full`** (`G0`) | `full` | **50 / 50** | **50 / 50** | **0.84279** | **824** | 36,809,149 | 1,292,666 | **93.5%** | 5,827,491.4 | 142,234 / 58,203 | 0 / 0 | 0 / 0 | 0.0s | **8,634.9s** |
| **`obs_masking_m6`** | `obs_masking` | **50 / 50** | 42 / 50 | 0.72236 | 1,344 | 49,972,852 | 1,381,388 | 68.0% | 19,380,916.0 | **100,968** / 50,138 | 45 / 950 | 0 / 0 | 0.0s | 10,150.7s |
| **`acon_o16k_h48k_r4`** | `acon` (`ACON-init`) | **50 / 50** | 43 / 50 | **0.81135** | 1,102 | 34,532,523 | 1,464,901 | 85.8% | 7,874,091.0 | 102,057 / **49,009** | 27 / 96 *(20 obs + 76 hist)* | 4,383,772 / 222,247 | 2,421.0s | 12,422.8s |
| **`acm_h8_r2`** | `acm` (train-free) | **50 / 50** | 46 / 50 | 0.77543 | 877 | **27,986,966** | **1,198,607** | **89.8%** | **5,369,174.0** | 112,061 / 50,722 | 12 / 36 *(36 archive, 0 query)* | 880,113 / 43,857 | 525.6s | 9,761.7s |

### 4.2 分集与分类拆分（去除 4 道调参题的 Held-out 46 题 & `test-sealed` 28 题 & `val-closed-loop` 4 题）

| 组别 | Held-out 46 Mean Reward (Normal / Hit / Eff. Cost) | `test-sealed` 28 Mean Reward (Normal / Hit / Eff. Cost) | `val-closed-loop` 4 Mean Reward | `data-file-ops` (24) | `doc-ops` (17) | `automation-workdir` (9) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **`full`** | **0.83253** (46/46 · 93.6% · 5.50M) | **0.84896** (28/28 · 92.9% · 2.97M) | 0.88200 | **0.84447** | **0.82968** | **0.86310** |
| **`obs_masking_m6`** | 0.70288 (38/46 · 68.6% · 18.24M) | 0.70774 (22/28 · 67.7% · 9.56M) | 0.89267 | 0.74143 | 0.70276 | 0.70851 |
| **`acon_o16k_h48k_r4`** | **0.80129** (39/46 · 85.5% · 7.56M) | **0.81582** (25/28 · 85.3% · 4.33M) | 0.86660 | **0.83861** | 0.77236 | 0.81229 |
| **`acm_h8_r2`** | 0.76759 (42/46 · 89.7% · **5.03M**) | 0.78184 (26/28 · 89.1% · **2.87M**) | **0.89843** | 0.76169 | 0.77107 | **0.82030** |

### 4.3 关键机理洞察与压缩后重读定量统计
1. **排序在所有子集完全一致**：无论 All-50、Held-out 46 还是 `test-sealed` 28，均分均为 `full > acon (ACON-init) > acm (train-free) > obs_masking_m6`。
2. **200 题压缩后重复 `Read` 量化（解释 74% 非正常收尾与有效成本反转）**：

| 组别 | 总 `Read` | 重复 `Read` | 压缩后触发重读 | ≥1 次重读题数 | 发生重读题的 Normal 率 / 成本倍率 |
| --- | ---: | ---: | ---: | ---: | --- |
| `full` | 555 | 5 | 0 | 3 / 50 | 100% / 1.00× |
| `obs_masking_m6` | 1,194 | 639 (128×) | **631 / 639 (98.7%)** | 20 / 50 | 60.0% / **4.42×**（掉分 `-0.240`） |
| `acon_o16k_h48k_r4` | 871 | 305 (61×) | **293 / 305 (96.1%)** | 10 / 50 | 60.0% / 1.78× |
| `acm_h8_r2` | 481 | 86 (17×) | **83 / 86 (96.5%)** | 6 / 50 | 66.7% / **2.12×**（无重读题仅 `0.78×`） |

   - **重读对象的极端偏态**：1,007 次压缩后重读中，规范文档 `.md/.txt`（40.4%）+ 配置/Schema `.json/.yaml`（19.7%）+ 源码/自写脚本（38.8%）合计占 **98.9%**，而大体积数据表 `.csv/.tsv/.xlsx` 仅占 **0.9%**；**68.1%** 指向前 1–8 轮读入的早期锚点文件。
   - **三类典型超限根因**：
     - `obs_masking_m6`（8 题打满 60 轮）：掩码丢细节触发大量重读（总调用由 824 膨至 1,344），且每步改写前缀导致 KV Cache 跌至 `68.0%`、有效成本高达 `full` 的 **3.33×**；
     - `acon_o16k_h48k_r4`（3 题打满 60 轮 + 4 题撞 600s 超时）：在 `data-file-ops` 保分最好（`0.83861` 几乎追平 `full` 的 `0.84447`），但同步 4B 摘要耗时累计 `2,421s`，个别题因 4B 拒收空转（如 `L5-036` 拒收 14 次、耗 `327s`）挤占 600s 墙钟预算；
     - `acm_h8_r2`（3 题打满 60 轮 + 1 题撞 600s 超时）：总 Prompt Tokens 最低（`-24.0%`）、有效输入成本最低（`-7.9%`），在 12 道长题主动触发 36 次 `manage_context` 归档；但冻结闭源 Actor 未经后训练且磁盘原始文件可直接 `Read`，全程 `query_memory` 触发 **0 次**，在精确核对类题上重读返工拖慢进度。
   - 延伸科研调研与方法构想记录见主分支 `docs/context-thrashing-and-anchor-pinning-research-note.md`。

---

## 5. 常用复现命令与运维说明

以下均在 worktree 根目录 `/home/zrw/mem_workspace_office/.worktrees/train-free-baselines` 执行。

### 4.1 全量核心单测与集成测试（当前 `163 passed, 1 skipped`）

```sh
PYTHONPATH=".:src:upstream/workbuddy-bench/src" .venv-office/bin/pytest \
  tests/workbuddy_office/test_obs_masking_core.py \
  tests/workbuddy_office/test_acon_core.py \
  tests/workbuddy_office/test_acm_core.py \
  tests/workbuddy_office/test_trainfree_baselines_proxy.py \
  tests/workbuddy_office/test_trainfree_baselines_eval.py \
  tests/workbuddy_office/test_comem_core.py \
  tests/workbuddy_office/test_strict_proxy.py \
  tests/workbuddy_office/test_strict_audit.py \
  tests/workbuddy_office/test_single_strict_config.py \
  tests/workbuddy_office/test_runtime_gate.py -q
```

### 4.2 启停本地 `Qwen3.5-4B` vLLM（运行 `acon` / `acm` 前先检查 GPU）

```sh
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
free -h

# 选定空闲 GPU 后启动（示例 GPU=6, PORT=8145）
docker run --detach --rm --pull never --name zrw-trainfree-qwen35-4b \
  --gpus device=6 --shm-size 4g --publish 127.0.0.1:8145:8000 \
  --mount type=bind,src=/data3/zrw/models/Qwen3.5-4B,dst=/model,readonly \
  sha256:22bea3378819e053d989c577bcea71ded9cc80b7e63c7abb359389d673787f18 \
  --model /model --served-model-name qwen35-4b --dtype bfloat16 \
  --max-model-len 131072 --gpu-memory-utilization 0.85 --enable-prefix-caching

curl -fsS http://127.0.0.1:8145/health
```

评测结束后务必清理：`docker rm -f zrw-trainfree-qwen35-4b` 并核对 `nvidia-smi`、`docker ps -a --filter name=zrw`。

### 4.3 下一步：`val-closed-loop`（4 题）冻结配对评测

```sh
PYTHONPATH=".:src:upstream/workbuddy-bench/src" .venv-office/bin/python \
  -m scripts.workbuddy_office.run_trainfree_baselines_eval \
  --run-dir "runs/val-closed-loop-trainfree-$(date +%Y%m%d-%H%M%S)" \
  --groups full obs_masking_m6 acon_o16k_h48k_r4 acm_h8_r2 \
  --tasks \
    portfolio-valuation-limits-L4-009 \
    warranty-recovery-allocation-L5-033 \
    handbook-notice-insert-L3L4-030 \
    delivery-package-readonly-diff \
  --concurrency 2 --max-turns 60 --agent-timeout-sec 600 --trial-timeout-sec 720 \
  --memory-base-url http://127.0.0.1:8145 \
  --memory-model qwen35-4b \
  --memory-api-key local
```
