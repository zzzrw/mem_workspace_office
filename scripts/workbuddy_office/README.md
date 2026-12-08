# WorkBuddy Office baseline 运行手册

[当前交接](../../docs/experiment-handoff.md)记录已验证结果和待办。这里记录操作。标准入口使用官方 Harbor runner 和评分器，以及本地 Office strict bridge。

## 环境检查

下面的环境检查在工作区根目录执行。

```sh
export PYTHONPATH=src:upstream/workbuddy-bench/src
.venv-office/bin/python -m scripts.workbuddy_office.bootstrap_env --check
```

- agy 搭建的项目解释器是 `.venv-office/bin/python`（Python 3.12.4）。需要重建时，使用 `/usr/local/anaconda3/bin/python3.12 -m scripts.workbuddy_office.bootstrap_env`，项目依赖安装到本地虚拟环境。
- 50 题数据在 `upstream/workbuddy-bench/datasets/wb-bench-office-v1.0/`。本机官方归档备份在 `/data3/zrw/wb/wb-bench-office-v1.0.tar.gz`，恢复前校验归档。数据、运行轨迹和凭据保留在本机。使用前查阅 [WorkBuddy Bench 许可证](../../upstream/workbuddy-bench/LICENSE)和[来源记录](../../docs/provenance.md)。
- Actor 的 DeepSeek 凭据由项目读取 `configs/credentials.local.json`。模型服务与运行记录中仅记录模型标识和非敏感配置。
- 固定 CBC 镜像为 `workbuddy-office/cbc-2.109.3:20261128-031958-cef39f57`。单题控制器负责数据集与镜像校验、run 私有配置下的 CBC 原生压缩关闭、strict 工具调用、Harbor 评分和清理。Docker 只清理本次 Compose 项目的容器与网络，`environment.delete` 保持 `false`。

## 单题 baseline

**Full context** 示例沿用回测 smoke 的任务 ID 和 60 轮预算。

```sh
.venv-office/bin/python -m scripts.workbuddy_office.run_single_strict \
  --task-id crypto-backtest-chain-L4-002 --max-turns 60
```

**CoMem** 先检查 GPU 和内存负载，再启动自己的服务。agy 准备的权重在 `/data3/zrw/models/CoMem-GRPO-GLM-Qwen3-4B`。本机原服务默认在 `127.0.0.1:8123`，模型名 `comem-qwen3-4b`。如果已有本人的停止态容器并确认原 GPU 空闲，用 `docker start zrw-comem-vllm`。首次创建用 `GPU_ID=<空闲GPU编号> bash /data3/zrw/models/start_comem_vllm.sh`。其他 checkpoint 已下载的情况以本机模型目录为准。

```sh
curl -fsS http://127.0.0.1:8123/health
WB_OFFICE_MEMORY_BASE_URL=http://127.0.0.1:8123 \
WB_OFFICE_MEMORY_MODEL=comem-qwen3-4b \
WB_OFFICE_MEMORY_API_KEY=local \
WB_OFFICE_COMEM_MAX_TOKENS=8192 \
  .venv-office/bin/python -m scripts.workbuddy_office.run_single_strict \
  --task-id crypto-backtest-chain-L4-002 --baseline comem --comem-k 4 --max-turns 60
```

该命令是已用于诊断的示例。正式评测显式指定选定的摘要预算和 Actor 轮次上限，方便复现。回环 CoMem 当前无服务端鉴权，命令里 `local` 只是客户端占位。任务结束后停止自己启动的 CoMem 服务，并检查 GPU、本人进程和该试验的 Docker 资源。保留已生成的运行目录。

设置 `WB_OFFICE_COMEM_PROMPT_VERSION=office-task-state` 可运行「任务状态交接」提示词。默认版本是 `comem-compressor-prompt-v5`，轨迹和评分报告会记录实际版本。

使用 vLLM 时，设置 `WB_OFFICE_COMEM_REPETITION_DETECTION=1` 可启用摘要解码的重复检测。当前配置检测长度 1 到 64 token 的模式连续重复 8 次。摘要以 `length`、`repetition`、`abort` 等异常原因结束时会被拒收，原文保留到下一次成功压缩。

设置 `WB_OFFICE_ACTOR_FINISH_GUIDANCE=1` 可启用 Office Actor 收尾提示。连续三次相同工具调用得到相同结果时，Actor 会收到一次复核提醒。工具结果或任务要求变化后可以再次触发。轨迹记录是否触发，官方评分仍依据实际产物。

交付包题可单独启用 `--delivery-report-check`。单题入口搭配 `--task-id delivery-package-readonly-diff`，smoke 入口搭配 `--tasks delivery-package-readonly-diff`。它在 Actor 工具操作完成后只读检查当前报告的 YAML、必填项、计数和排序，并将结果反馈给 Actor。Harbor 仍对实际产物独立评分。该开关默认关闭，可在同一份冻结权重上做开关对照。`report.json` 记录检查状态、耗时和首次通过后新增的 Actor 调用数。

## 跨域 CoMem 冒烟

入口 `run_subset_comem` 支持 Code、Web 和 Security 的单题 CoMem 冒烟。它校验上游归档及评测配置，按题复制到私有运行目录。默认沿用 Office 的摘要参数和六种工具。Web 使用独立的视觉评分路由，Security 默认任务只读本地 SOC 日志。

```sh
PYTHONPATH=src .venv-office/bin/python -m scripts.workbuddy_office.run_subset_comem \
  --subset code --preflight-only
```

`--preflight-only` 核对选题、Harbor 配置和评分路由。已有官方归档及配置可用 `--archive` 和 `--bench-config` 传入。实跑时先确认冻结 CoMem 模型服务已就绪，去掉 `--preflight-only`，设置 `--actor-url`，或由 `WB_OFFICE_UPSTREAM_URL` 提供 Actor 端点。摘要服务默认是 `http://127.0.0.1:8176` 上的 `sft-v2-grpo`。Web 默认裁判是 `qwen3-vl-plus`，可用 `--web-judge-model` 指定同一端点上的视觉模型。若 Security 镜像仓库无法访问且本机有相同的镜像，可加 `--security-local-sidecar`，入口会先验证镜像摘要。

Web 首次准备 Chromium 可用 `--build-only`，从运行目录的 `image-build.log` 查看实时构建进度。预构建沿用该题的构建超时，后续 Harbor 可复用 Docker 构建缓存。

每题的 `report.json` 记录 Actor 调用、终止原因、摘要更新和注入、原生评分及清理状态。评分器没执行的试验会保留诊断信息，正式得分为空。

### Train-free baseline（obs_masking / acon / acm）

三种 train-free baseline 已集成到 `run_single_strict` 与配对评测器 `run_trainfree_baselines_eval`，在 `dev-regression` 上冻结的参数见 [trainfree_baselines_office_v1.json](../../configs/trainfree_baselines_office_v1.json) 与 [Train-free 交接文档](../../docs/trainfree-baselines-handoff.md)。

- **`obs_masking`**（无需本地 GPU / vLLM，冻结 `M=6`）：

```sh
PYTHONPATH=".:src:upstream/workbuddy-bench/src" .venv-office/bin/python \
  -m scripts.workbuddy_office.run_single_strict \
  --task-id stock-fund-return-compare-L3-010 \
  --baseline obs_masking --obs-mask-window 6 --max-turns 60 --agent-timeout-sec 600
```

- **`acon` / `acm` 与全量 50 题跨盘归档**（需先启动本地 `Qwen3.5-4B` vLLM 服务；`--archive-dir` 会自动清理单题临时 `harness-rootfs.tar` / `harness-root/` / `.workspace/tmp/staged/` 并将完整产物原子归档至外部数据盘，默认设置 `WB_OFFICE_UPSTREAM_TIMEOUT_SECONDS=300`）：

```sh
WB_OFFICE_MEMORY_BASE_URL=http://127.0.0.1:8145 \
WB_OFFICE_MEMORY_MODEL=qwen35-4b \
WB_OFFICE_MEMORY_API_KEY=local \
WB_OFFICE_MEMORY_DISABLE_THINKING=1 \
PYTHONPATH=".:src:upstream/workbuddy-bench/src" .venv-office/bin/python \
  -m scripts.workbuddy_office.run_trainfree_baselines_eval \
  --run-dir "runs/.staging-full50-acon" \
  --archive-dir "/data3/zrw/workbuddy-office-runs/office-full50-trainfree-20261207/acon_o16k_h48k_r4" \
  --groups acon_o16k_h48k_r4 --all-office-tasks \
  --concurrency 2 --max-turns 60 --agent-timeout-sec 600 --trial-timeout-sec 720 --resume
```

- 多路独立进程跑完各组后，用 `--merge-summaries` 合并为统一 `summary.json` 与 `comparison.md`：

```sh
PYTHONPATH=".:src:upstream/workbuddy-bench/src" .venv-office/bin/python \
  -m scripts.workbuddy_office.run_trainfree_baselines_eval \
  --merge-summaries \
    /data3/zrw/workbuddy-office-runs/office-full50-trainfree-20261207/full/summary.json \
    /data3/zrw/workbuddy-office-runs/office-full50-trainfree-20261207/obs_masking_m6/summary.json \
    /data3/zrw/workbuddy-office-runs/office-full50-trainfree-20261207/acon_o16k_h48k_r4/summary.json \
    /data3/zrw/workbuddy-office-runs/office-full50-trainfree-20261207/acm_h8_r2/summary.json \
  --merge-output /data3/zrw/workbuddy-office-runs/office-full50-trainfree-20261207
```

## GRPO 短训

验证使用独立环境 `/data3/zrw/venv-grpo/bin/python`，安装了 TRL 1.19.0、Transformers 5.26.0 和 PEFT 0.22.0。训练入口直接加载本地 G4 权重，摘要生成和 LoRA 更新在同一张 GPU 上执行。冻结的 `deepseek-v4.1-flash` Actor 通过现有 MAAS 路由给候选摘要评分。 [已验证的环境和参数](../../runs/office-grpo-validation-20261206-YIEsUn/training/metrics.json)

从仓库根目录执行。先用 `nvidia-smi`、`free -h` 和 `ps -u "$(id -un)"` 核对负载，再把所选空闲 GPU 编号设置为 `GRPO_GPU_ID`。以下参数复现单卡短训配置，运行目录须为新目录。

```sh
CUDA_VISIBLE_DEVICES="${GRPO_GPU_ID:?请设置已核对空闲的 GPU 编号}" \
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 \
  /data3/zrw/venv-grpo/bin/python -m scripts.workbuddy_office.train_comem_grpo \
  --mode office --office-reward adapted --all-office-examples \
  --num-generations 4 --max-prompt-tokens 29000 --max-completion-length 1536 \
  --learning-rate 1e-5 --beta 0.01 --save-every 3 \
  --output-dir "runs/office-grpo-$(date +%Y%m%d-%H%M%S)" \
  --tensorboard-dir "runs/office-grpo-$(date +%Y%m%d-%H%M%S)-tb"
```

`--all-office-examples` 只使用通过来源和冻结 Actor 核验的训练边界。单边界试跑可用 `--example-index` 选择样本。输出包含训练进度 `metrics.json`、逐候选分数 `office_rewards.jsonl`、周期检查点及有效更新后的 `adapter/`。传入 `--tensorboard-dir`（须为新目录且不同于 `--output-dir`）会在训练中实时写入 `rollout/*`、`office/*` 和 `train/*` 标量。

已有运行目录可离线导出 TensorBoard 事件（可选附带已完成的闭环评测结果）：

```sh
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 \
  /data3/zrw/venv-grpo/bin/python -m scripts.workbuddy_office.comem_grpo_tensorboard \
  --run-dir runs/office-grpo-validation-20261206-YIEsUn/training \
  --log-dir runs/office-grpo-validation-20261206-YIEsUn/tensorboard \
  --evaluation runs/office-grpo-validation-20261206-YIEsUn/closed-loop-result.json

/data3/zrw/venv-grpo/bin/tensorboard \
  --logdir runs/office-grpo-validation-20261206-YIEsUn/tensorboard \
  --host 127.0.0.1 --port 6006
```

训练版和基线的闭环比较应在权重冻结后进行，使用同一 vLLM 服务和 WorkBuddy 官方评分器。现训练入口已支持 `G=2..16`、多前缀梯度累积（`--prompts-per-step`）、并发 Actor 评分（`--actor-workers`），以及 `--auto-gpus` 多卡解耦训练（优先 4 卡：2 卡 vLLM rollout 实时热加载 LoRA + 2 卡 PyTorch DDP 训练；空闲不足 4 卡时自动降级为 2 卡 `1+1`）。 [入口参数](train_comem_grpo.py) · [多卡解耦实现](comem_grpo_vllm.py) · [TensorBoard 导出](comem_grpo_tensorboard.py) · [配对评测的方法与结果](../../docs/experiment-handoff.md#grpo-小规模验证)

### SFT v2 Plan B

核对 GPU 和主机内存后，将 `ALLOWED_GPUS` 设为可用的物理 GPU 编号并运行 `bash scripts/workbuddy_office/run_stage2_grpo_pipeline.sh`。A100 上的流水线给本次进程设置 `NCCL_P2P_DISABLE=1`，绕开 GPU 5、6 启动时观察到的 I/O 页故障。每次训练默认生成独立的 `runs/stage2-grpo-v2-planb-<ID>/training`，在 `metrics.json` 写入当前阶段，并逐步保存 LoRA 权重检查点及步数记录。

可用 `PLANB_STOP_AFTER=train` 只训练，或用 `PLANB_STOP_AFTER=dev` 跑至开发集验收。已成功训练的 adapter 可用相同的 `PLANB_RUN_ID` 衔接后续评测。检查点包含 adapter 权重和训练记录，当前入口只接受完整 adapter 进入合并阶段。四题开发集达到 Stage 3.5 门槛后，流水线才开始配对闭环评测。 [流水线](run_stage2_grpo_pipeline.sh) · [开发集验收入口](check_comem_grpo_dev_gate.py) · [阶段判定](../../docs/comem-office-feasibility-plan.md)

## 50 题与结果核对

- 单卡两路 smoke 让两个独立单题控制器共用一个 vLLM 端口。双卡 smoke 每卡运行一个模型副本，各用独立的端口和容器名。最近两题复测通过控制器设置了每题 600 秒的墙钟上限，`--max-turns` 单独限制 CBC 轮次。复测配置、排队指标和清理结果见[交接页](../../docs/experiment-handoff.md#摘要复测)。
- `run_office_queue --dry-run` 可核对默认 Full Context 顺序队列的 50 个任务 ID。全量配对评测可用 `run_trainfree_baselines_eval --all-office-tasks`，配对评测器也支持配置 `comem` 组。
- 每题查看 `report.json` 的评分、strict 审计和 Docker 清理。进一步定位用 `strict-audit.jsonl`、`trial-trajectory.jsonl`、`docker-lifecycle.jsonl` 和工作簿等原始产物。运行中断和模型调用失败分别记录，避免把只有 gate 输出的目录计作已评分。
- `smoke_lifecycle.py` 是无模型的 Harbor/Docker 探针，可以核对启动、执行和清理。用模块方式运行，参数可通过 `-m scripts.workbuddy_office.smoke_lifecycle --help` 查询。真实得分用单题入口验证。
- A/B/C 和历史定向重试的说明见[归档交接](../../docs/archive/2026-12-02-ablation-handoff.md)。当前 baseline 走本页入口。

### 原始轨迹归档

单题原始轨迹保存在 `trial-trajectory.jsonl`，与 `report.json`、`strict-audit.jsonl` 同目录。工作区的运行产物从 `runs/<run-id>/` 查找。下表列出截至 2026 年 12 月 8 日已核对的本机 `/data3` 归档。

| 评测 | 归档根目录 | 原始轨迹 | 同机普通账号权限 |
| --- | --- | ---: | --- |
| 全量 train-free | `/data3/zrw/workbuddy-office-runs/office-full50-trainfree-20261207/` | 200 份，Full Context、Obs Masking、ACON、ACM 各 50 份 | 原始轨迹可读。根目录的 `summary.json` 仅 `zrw` 可读 |
| 全量 CoMem SFT v2 + GRPO | `/data3/zrw/workbuddy-office-runs/office-full50-grpo-20261207/` | 50 份 | 仅 `zrw` 可访问 |
| Cap 重测 | `/data3/zrw/workbuddy-office-runs/office-cap-retest-20261207/` | 30 份 | 仅 `zrw` 可访问 |
| Cap 256 重测 | `/data3/zrw/workbuddy-office-runs/office-cap256-retest-20261207/` | 11 份 | 仅 `zrw` 可访问 |

例如，在全量 train-free 归档中查找同一任务的四组轨迹。

```sh
find /data3/zrw/workbuddy-office-runs/office-full50-trainfree-20261207/ \
  -type f -path '*/workbuddy-office-strict-single-*-analyst-forecast-extract-L3-018/trial-trajectory.jsonl'
```
