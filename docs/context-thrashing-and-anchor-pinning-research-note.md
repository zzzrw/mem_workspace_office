# 科研调研备忘：长程 Agent 的“压缩—重读—缓存坍塌”循环与锚点保留思路

记录时间：2026-12-07。本文整理自 WorkBuddy Office 全量 50 题 × 4 组（200 trials）train-free baseline 评测、前期 CoMem（SFT/GRPO）闭环实验，以及截至 2026 年底相关文献与 AdaCoM 的对照调研，供后续立项评估使用。

- 全量 200 题实测数据归档：`/data3/zrw/workbuddy-office-runs/office-full50-trainfree-20261207/{summary.json,comparison.md}`
- Train-free baseline 工程交接（分支 `feat/train-free-baselines`）：`.worktrees/train-free-baselines/docs/trainfree-baselines-handoff.md`
- CoMem 历史闭环诊断：`docs/experiment-handoff.md`

---

## 1. 核心痛点与实证发现

现有上下文记忆/压缩工作大多聚焦在 **“如何压缩得更短、如何把摘要写得更像原轨迹”**，却普遍忽略了两个决定冻结强推理 Actor（如 `deepseek-v4.1-flash`）实际表现的根本问题：

1. **只考虑“怎么压”，没考虑“哪些绝不该压”**：按时间顺序滚动压缩/掩码，会把开局读入、全流程反复核对的高持久度“宪法/锚点”对象与一次性瞬时大日志混在一起压碎。
2. **冻结 Actor 与外挂记忆之间的双向认知断联（Actor–Memory Epistemic Disconnect）**：
   - **Memory 不知道 Actor 的置信门槛**：即使外挂记忆模块能看到完整对话记录，它也不知道哪些精确字段/原句被抹掉后会触发冻结 Actor 拒绝信任摘要而返工重读；
   - **Actor 不知道 Memory 保留了什么、丢了什么**：在前期 CoMem 人工 100% 准确摘要对照实验中（`docs/experiment-handoff.md`），冻结 Actor 的 `reasoning_content` 仍显式出现 `"Summary said identical. Let me quickly verify"`，并在 `delivery-package-readonly-diff` 上压缩 8 次后撞满 60 轮上限。

### 1.1 200 题全集定量证据（`deepseek-v4.1-flash` + 裸 `Qwen3.5-4B`，同预算 `max_turns=60, timeout=600s`）

| 组别 | Mean Reward (All-50 / Held-out 46 / `test-sealed` 28) | Normal 收尾 | 总 Calls | Cache Hit | Eff. Cost (`miss + 0.1×hit`) | 总 `Read` / 重复 `Read` | **压缩后触发重读** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `full` (`G0`) | **0.84279** / **0.83253** / **0.84896** | **50/50** | **824** | **93.5%** | 5.83M (1.00×) | 555 / **5** | 0 |
| `obs_masking_m6` | 0.72236 / 0.70288 / 0.70774 | 42/50 | 1,344 | 68.0% | 19.38M (**3.33×**) | 1,194 / **639** (128×) | **631/639 (98.7%)** |
| `acon_o16k_h48k_r4` | **0.81135** / **0.80129** / **0.81582** | 43/50 | 1,102 | 85.8% | 7.87M (1.35×) | 871 / **305** (61×) | **293/305 (96.1%)** |
| `acm_h8_r2` | 0.77543 / 0.76759 / 0.78184 | 46/50 | 877 | **89.8%** | **5.37M (0.92×)** | 481 / **86** (17×) | **83/86 (96.5%)** |

关键定量结论：
- **压缩直接引爆重读抖动（Thrashing）**：`full` 50 题总共仅有 `5` 次重复 `Read`；压缩后重复 `Read` 暴涨 **17×–128×**，且 **96.1%–98.7%（1,007 / 1,030）** 发生在首次读入轮次已被压缩/掩码之后（>97% 行范围重叠，非分页读取）。
- **重读直接导致超限与费用反转**：发生 ≥1 次压缩后重读的任务贡献了 **14/19（74%）** 的非正常收尾（`obs_masking_m6` 为 8/8）；单题调用数翻倍以上（`15–18 → 38–42`），正常收尾率跌至 `60%–67%`，且直接反转成本优势：
  - `acm_h8_r2`：无重读题（44 题）有效成本为 `full` 的 **0.78×**；一旦触发重读（6 题），成本飙升至 **2.12×**，均分相对 `full` 掉 `-0.100`；
  - `obs_masking_m6`：触发重读的 20 题有效成本高达 `full` 的 **4.42×**，均分相对 `full` 掉 **`-0.240`**。
- **“绝不该压缩的对象”存在极端偏态**：全部 1,007 次压缩后重读中：
  - 规范/规则文档（`.md`/`.txt`）：**40.4%**（407 次）
  - 配置/Schema（`.json`/`.yaml`/`.toml`）：**19.7%**（198 次）
  - 仓库源码与自写脚本（`.py`/`.cpp`/`.h`/`.ts` 等）：**38.8%**（390 次）
  - **以上三类合计占 98.9%**，且 **68.1%** 指向前 1–8 轮读入的早期锚点（`acm` 中高达 90.4%）；
  - 真正占大量 token 的**原始数据表（`.csv`/`.tsv`/`.xlsx`）仅占 0.9%（9 次）**。

### 1.2 典型正反馈循环轨迹案例
- **`rank-ic-topn-L4-001`（`full` 18 步 vs `ACM` 60 步超限）**：`full` 仅读 `rules.md` 与 `analysis_config.json` 各 1 次即完成（`0.8000`）；`acm_h8_r2` 每 8 步归档 1 次，每次归档把规则与刚写好的 `/tmp/build_rank_ic_report.py` 压成概括句后，Actor 立刻重新检查 `scipy`、重读 `rules.md`（共 **4 次**）、`analysis_config.json`（**3 次**）和自写脚本（**3 次**），直至打满 60 轮。
- **`recruiting-search-skill-mock-mcp-hardened`（`full` 22 步 vs `ACON` 60 步超限）**：`full` 8 个核心规范/配置文件各只读 **1 次**；`acon` 压缩后 `SKILL.md` 被重读 **6 次**、`search_schema.json` **5 次**、其余 6 个规范/日志/模板文件各 **4 次**——每重读一批核心文件又重新顶破 48k 阈值并再次触发压缩，形成闭环。

---

## 2. 文献调研与撞车风险评估（截至 2026 年底）

### 2.1 AdaCoM 是否已解决该问题？
- **AdaCoM** — *Learning Agent-Compatible Context Management for Long-Horizon Tasks*（通义实验室/人大，2026.05，`arXiv:2605.30785`）：
  - **机制**：与你们记忆中一致，采用“冻结 Actor + 外部独立 RL 管理器”的分离式架构；管理器输出结构化 JSON 编辑（`prune / modify / keep`），并发现了 *Fidelity–Reliability Trade-off*（强 Actor 需要高保真保留，弱 Actor 适合更激进压缩）。
  - **尚未解决的三大缺口**：
    1. 动态原地删改历史中间轮次会**直接破坏 KV Cache 前缀复用**，未纳入真实前缀缓存计费成本；
    2. 依赖终局稀疏 outcome reward 训练，未显式利用**压缩后重读/重复核查**这一密集信号，也未针对文件工作区重读抖动建模；
    3. 未建立 **Memory → Actor** 的保真溯源契约，未正面处理冻结强推理 Actor 对模糊摘要的认知不信任。

### 2.2 其他高度相关文献与已占坑卖点

| 文献 | 核心贡献 | 与本方向的边界 / 避坑点 |
| --- | --- | --- |
| **CoMem** (`arXiv:2605.30842`, ICML 2026) | 分离式 4B 异步摘要 + GRPO 功能等价奖励 | 优化摘要延迟与等价性，未做锚点前缀钉住，未解核查循环 |
| **ACON** (`arXiv:2510.00615`, 2025.10) | 失败轨迹优化自然语言 guideline + 蒸馏 | 无原文钉住机制，无前缀缓存意识 |
| **ACM** (`arXiv:2607.23809`, 2026.07) | Agent 自主调用 `manage_context` / `query_memory` | 冻结闭源 Actor 无法后训练，磁盘可直读时几乎不调用 `query_memory` |
| **Observation Masking** (*The Complexity Trap*, `arXiv:2508.21433`, NeurIPS 2025) | 滑动窗口掩码旧观察 | 忽视 KV Cache 破坏（有效成本反增 3.33×）与重读抖动 |
| *What Does Context Compression Cost an Agent?* (`arXiv:2608.16370`, 2026.08) | 首次系统记录压缩引发的 **reacquisition（~3× 重复检索/读取）** | **已占坑“重读现象本身”**，不可单卖“压缩会引起重读” |
| *Context Has a Price* (`arXiv:2611.22238`, 华为, 2026.11) | 指出 10× 缓存定价下中段裁剪反增实际费用 38–116% | **已占坑“中段裁剪毁缓存”**，不可单卖缓存成本分析 |
| **TokenPilot** (`arXiv:2606.17016`, EMNLP 2026 Findings) & *Break Later or Never* (PSU, 2026.11) | 生命周期感知批量驱逐 / 延迟破坏前缀以保 KV Cache | 按时间批量保留或改推理引擎 KV 层，未区分语义锚点与黑盒 API 认知对齐 |
| *Compress the Context, Keep the Commitments* (`arXiv:2605.17304`, 2026.05) | 结构化溯源原子（Critical Atom Recall） | 偏编解码摘要格式，非前缀缓存不变且无冻结 Actor 自监督对齐 |

**撞车结论**：单独讲“压缩诱发重读”、“中段压缩毁 KV Cache”或“分离式 RL 管理器适配冻结 Actor（AdaCoM/CoMem）”均已有 2026 年论文占位；**真正空白且高价值的立题点在于把三者统一为一个耦合闭环，并同时用前缀不变锚点区 + 自监督重读信号求解。**

---

## 3. 候选科研方法构想：Anchor-Pinned, Prefix-Invariant & Epistemically-Aligned Context Management

围绕三个紧密耦合的组件构建方法论（适用于黑盒/冻结闭源强推理 Actor + 轻量外挂记忆模块）：

### 3.1 问题形式化：压缩—重读—缓存坍塌耦合抖动（Coupled Thrashing Attractor）
将长程上下文管理建模为同时约束 **任务精度 $R$、轮次预算 $T$、与前缀缓存计费成本 $C_{\text{eff}} = N_{\text{miss}} + \alpha N_{\text{hit}}$** 的闭环控制问题，刻画“丢弃高持久锚点 → 触发重读 → 上下文重填 → 再次压缩”的正反馈失稳条件。

### 3.2 架构：三区前缀不变工作集（Anchor-Pinned Prefix-Invariant Partitioning）
摒弃 AdaCoM 的中段原地改写（毁缓存）与 ACON/CoMem 的纯时间序滚动压缩（压碎早期规范），将上下文显式划分为三个缓存友好区域：
1. **Immutable Pinned Anchor Zone（前缀不可变原文锚点区）**：由轻量外部判别器识别高持久度参考对象（任务规范 `.md`、schema/config `.json/.yaml`、活跃脚本锚点），在写入时按只增不改的方式固定在静态前缀区——**同时消除重读诱因并保证 KV Cache 前缀哈希全程不失效**；
2. **Epoch-Compacted Episodic Zone（中段粗粒度周期压缩区）**：只对瞬时大表数据（`.csv`/`.xlsx`）、冗长终端日志与失败探索分支按粗粒度 epoch 压缩，最大程度减少前缀失效次数；
3. **Raw Working Tail（末尾原始窗口）**：原样保留最近 $k$ 轮交互维持局部连续性。

### 3.3 双向 Actor–Memory 认知对齐（Closing the Epistemic Gap）
1. **Actor → Memory（零标注、密集步骤级自监督信号）**：
   - 无需昂贵的终局 RL 稀疏奖励（解决 AdaCoM/CoMem 信用分配难、0 梯度步数多的问题）：只要冻结 Actor 在压缩后对某个已被压缩对象发起了**重复 `Read` / 重复核查命令**，代理层即可零成本捕获一条精确到具体文件与步数的 **Epistemic Violation（认知违约）负信号**；
   - 该信号既可用于**在线自愈**（自动将该文件提拔进 Pinned Anchor Zone 阻止二次重读），也可直接作为**自监督训练目标**，针对任意冻结黑盒 Actor 学会它的专属“不可压缩边界”。
2. **Memory → Actor（显式保真溯源契约）**：
   - 向 Actor 暴露极简结构化清单（`Pinned Verbatim: [...]` / `Summarized (Lossy): [...]` / `Verified Deliverables: [...]`），让强推理 Actor 明确知道哪些依据仍在原文锚点区无需重复核查、哪些内容是概括态，正面缓解 `"Summary said identical. Let me quickly verify"` 式的本能不信任。

---

## 4. 低成本 MVP 验证与立项 Go / No-Go 建议

正式决定投入训练资源之前，建议先花极低成本做一次 **train-free 诊断性验证（无需微调模型）**：
1. **验证集选取**：直接选取本次 200 题中已观测到压缩后重读或超限的 10–15 道代表题（覆盖 `rank-ic-topn-L4-001`、`recruiting-search`、`device-incident-attribution-L5-037`、`crypto-backtest-chain-L4-002` 等）。
2. **最小原型对照**：在 `obs_masking_m6` 与 `acon_o16k_h48k_r4` 上叠加「轻量锚点钉住（只保留前缀不可变锚点 + 压缩数据表/日志）+ 在线重读自提拔 + 极简保真清单」。
3. **立项 Go 门槛（三项同时明显改善即值得深入做论文）**：
   - 压缩后重复 `Read` 次数压降 **≥ 70%**；
   - 60 轮/600s 非正常收尾显著下降，均分逼近 `full`（回补大部分掉分）；
   - KV Cache 命中率回升至 **≥ 88%–90%**，有效输入成本显著低于 `full`（破解 `obs_masking 3.33×` / `acon 1.35×` 的费用倒挂）。
