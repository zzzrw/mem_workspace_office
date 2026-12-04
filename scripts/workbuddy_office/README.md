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

## 50 题与结果核对

- `run_office_queue --dry-run` 可核对现有 Office 顺序队列的 50 个任务 ID。当前队列选择默认 full context，CoMem 批跑入口的状态见[当前交接](../../docs/experiment-handoff.md)。
- 每题查看 `report.json` 的评分、strict 审计和 Docker 清理。进一步定位用 `strict-audit.jsonl`、`trial-trajectory.jsonl`、`docker-lifecycle.jsonl` 和工作簿等原始产物。运行中断和模型调用失败分别记录，避免把只有 gate 输出的目录计作已评分。
- `smoke_lifecycle.py` 是无模型的 Harbor/Docker 探针，可以核对启动、执行和清理。用模块方式运行，参数可通过 `-m scripts.workbuddy_office.smoke_lifecycle --help` 查询。真实得分用单题入口验证。
- A/B/C 和历史定向重试的说明见[归档交接](../../docs/archive/2026-12-02-ablation-handoff.md)。当前 baseline 走本页入口。
