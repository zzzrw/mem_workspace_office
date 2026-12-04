# 来源与初始仓库状态

日期：2026-11-15。本文仅描述已核查到的来源，不意味着所有依赖已安装或测试通过。

## 工作区

- direct180 `/home/zat/mem_workspace` 在操作前不存在；父目录可写。
- 已按用户要求新建，使用 remotectl 的临时窄范围 custom mount，不使用默认旧项目或 home mount。
- 主仓库新建 main 分支，无旧提交、无用户预存 staged/unstaged 修改。随后新增应用、测试与配置；最初暂存文档未清理或重置。
- `/Users/angela/Developer/RemoteWorkspace` 本身不是 Git 仓库；没有修改其路径逻辑或私有 profile 配置，不需要运行针对映射代码的 test-paths。

## LDSMC 本地参考

来源目录：`/Users/angela/Documents/Notebooks/科研笔记/Mem工作/前置部分/research_collection/02_workflow_code/workflow`。

属于笔记仓库 `/Users/angela/Documents/Notebooks/科研笔记`，分支 main，不是独立上游 checkout。本轮只读、不改动、不提交笔记仓库。

读取时 tracked status：3 项未暂存修改、230 项未暂存删除；未通过重置/清理处理这些既有改动，未做全量 untracked 文件枚举。tracked status 原始字节 SHA256 为 `ff7e59a392aee25eaa8f2925b54820f4a643f5b551a34c3f71d010f26824a7cd`。Obsidian 自身可能继续更新配置，不能把其活动归因于本项目修改。

| 文件 | SHA256 |
| --- | --- |
| alfworld_runner.py | 25468d9fc9f9847410d53f4667ed3e3442d03aeeaba9c8f867aa1f61b72668c0 |
| ldsmc/core.py | b1b32b44ca39de41e386c7f05cc232be716aeb6b31ef70a81f00f44e35bd0193 |
| ldsmc/trace.py | 176b5f70d40ef9657ff15ddaf28644e5d220f2087a937a02344312d9dc8ce54d |
| ldsmc/client.py | edb18aa2ad8f26af08bb07340983bb484e12147b7a710300393155d94b2595c7 |
| ldsmc/prompt.py | 95d37ad96040587aa44967ca899329d7822891369ecfe999d29fbe38dd4b498e |

实际复用：原 ldsmc/core.py 复制为 src/mem_demo/ldsmc_core.py，只增加实例 budgets 并用 mem.budgets 代替全局预算，保留 Event/Memory/apply_action/replay。memory.py 包装整批事务与公开证据过滤。原 trace.py 仅取 CaseTrace 类及依赖，行为改动为 open 的 w 改 x，拒绝覆盖；不取 ALFWorld 压缩循环。通用 runner、角色 prompt 与 adapter 另行实现。

未在该参考目录发现独立 LICENSE；它是用户提供的本地研究代码，本轮仅作私有改造来源，不因此推定可对外按 MIT/Apache 发布。

## PPT

`/Users/angela/Documents/Notebooks/科研笔记/Mem工作/前置部分/LDSMC_10-28_v2.pptx`

SHA256：`acd3954124c6eb6581946af0318c4cb4fd7c83db50ed44f320943e2a6d04d474`。

通过标准库 zipfile/XML 提取全部 11 页文本；基准表位于第 7 页。PPT 内旧训练设计是参考背景，不构成本轮 SFT/RL 指令。

## WorkBench

- 官方仓库：https://github.com/olly-styles/WorkBench
- 核查分支 main；固定 commit `49c7dfd00c03d384ec59ea57374f50b766aa5613`。
- 已读取固定版 LICENSE，确认为 MIT、Copyright (c) 2024 Mindsdb；后续分发保留仓库 LICENSE，不能把该许可推广到其他来源。
- 当前版本 Python >=3.12，依赖包含 pandas、numpy、openai 等；以固定版本 pyproject/锁文件为准。本轮不沿用此前 CoMem 的 Python 3.10 建议。
- 已通过公开固定版本源代码核查 README、pyproject、Tool/ToolState、toolkits、actions、inference 和 evaluator 的接口。
- clone 成功，固定 detached HEAD，上游未改。后续建立独立 Python 3.12.13 venv，安装适配器所需 pandas/numpy 和测试依赖，见 requirements-workbench.lock；未安装上游 agent loop 依赖。早期 HTTP HEAD 超时不意味着 GitHub 完全不可达。
- 任务与参考结果采用当前 v2 版本；上游旧 v1 结果不能直接混合比较。

## WorkBuddy Bench Office

- 官方仓库为 `https://github.com/Tencent/workbuddy-bench`。初始固定 commit 为
  `625b2233093ae4f23e76be28c1f341d41cc70373`。当前工作区保留
  `upstream/workbuddy-bench/` 的源码副本，历史 commit 来自原交接记录。
- Office v1.0 包含 50 题，已安装到 `upstream/workbuddy-bench/datasets/wb-bench-office-v1.0/`。
  本机归档与恢复入口见 [Office 运行手册](../scripts/workbuddy_office/README.md)。
- `upstream/workbuddy-bench/LICENSE` 是 WorkBuddy Bench License，并明确写有
  `WorkBuddy Bench IS NOT INTENDED FOR USE WITHIN THE EUROPEAN UNION.`；这不是
  本项目对上游许可证的重新解释。
- `src/mem_demo/benchmarks/workbuddy_office/` 是本项目的静态 adapter，不复制上游
  scorer，也不改变 upstream checkout。`scripts/workbuddy_office/inspect.py` 和
  `dry_run.py` 的输出中应保持 `docker_commands_run: []`。

## 其他参考

本机 `upstream/CoMem/` 的 HEAD 为 `b8acd6d549299ce1e1ad75642e76e0cf69428f19`。
Office baseline 使用原版 v5 压缩提示词和官方 CoMem GRPO（GLM 版）权重，
由本项目的同步适配器运行。模型服务和权重路径见 [Office 运行手册](../scripts/workbuddy_office/README.md)。

Jev：https://docs.typesafe.ai/models 、https://docs.typesafe.ai/cookbooks/basic_memory 。真实接入前固定 API/SDK 版本；当前没有真实调用证据。
