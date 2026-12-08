# 纯 PDF 端到端学术论文封面 Agent（`Qwen3.8-27B` QLoRA 训练与双模式评测仓库）

[![Backbone](https://img.shields.io/badge/Model-Qwen3.8--27B_NF4_QLoRA-4338CA.svg)](experiments/pure-pdf-v2/runner/run.sh)
[![Framework](https://img.shields.io/badge/Trainer-ms--swift_4.6.1_DDP-1B365D.svg)](experiments/pure-pdf-v2/run-nf4-lr3e5/args.json)
[![Hardware](https://img.shields.io/badge/Compute-2×NVIDIA_A40_96GB-0F766E.svg)](experiments/pure-pdf-v2/gpu-nf4-lr3e5.csv)
[![Dataset](https://img.shields.io/badge/Dataset-ppt--sft--traces_V2_(305)-16A34A.svg)](https://github.com/laishuo133/ppt-sft-traces)

本仓库专门存放 **纯 PDF 端到端学术论文封面 Agent（`Qwen3.8-27B` NF4 QLoRA）** 的多轮训练配方、Slurm/vLLM 评测框架、6 轮对照实验记录、Loss 曲线、视觉效果对比图及逐行轨迹故障取证报告。

> **配套数据集仓库**：纯 PDF 轨迹数据本体（305 条 V2 轨迹 / 549 张观察图 / 16 项自动化校验）已独立拆分至 [`laishuo133/ppt-sft-traces`](https://github.com/laishuo133/ppt-sft-traces)。

[完整训练与评测复盘报告（在线图文）](docs/TRAINING_REPORT.md) · [详细复盘 Word 版](docs/训练与评测详细复盘报告.docx) · [V2 训练与评测 Runner](experiments/pure-pdf-v2/runner/) · [V1 实验档案](experiments/pure-pdf-v1/) · [路线 A 对照代码](experiments/route-a-stage2/)

---

## 一、实验平台与已验证微调配方

- **基座模型与微调栈**：`Qwen3.8-27B`（`ms-swift 4.6.1` NF4 4-bit QLoRA + BF16 计算 + 2-GPU DDP + `use_liger_kernel=true` + 非重入 `gradient_checkpointing`）。
- **显存排雷（`2 × NVIDIA A40 96GB`）**：全参数或 BF16 ZeRO-3 常规 LoRA 在反向传播阶段约差 `311 MiB` OOM；采用 **NF4 QLoRA + 冻结 ViT + LLM 全线性层 LoRA（rank=16, alpha=32）+ `enable_thinking=False`** 后，单卡峰值显存稳定控制在 `34.6 – 38.5 GiB`。
- **有效超参区间**：有效 batch size = `8`（单卡 `1` × 梯度累积 `4` × `2` 卡），推荐 **`learning_rate = 3e-5`**、训练 `2 Epoch`（每 20 步存盘），优先选择 **`loss ≈ 0.18 – 0.25`** 黄金区间 checkpoint，避免 `< 0.10` 引发状态机过拟合僵化。
- **推理与评测配置**：工作区初始仅放 `paper.pdf`；`vLLM BF16 TP=2` 部署，`temperature = 0.2`、`presence_penalty = 0.2`、`seed = 42`、`enable_thinking = False`、预算 `max_turns = 18` / `max_calls = 36`；渲染层强制校验 `text` 与 `runs` 严格互斥。

---

## 二、六轮训练与评测实验全景对比

| 实验轮次 | 训练集与核心配方 | Loss 与显存 | 评测设置与实测结果 | 核心科学结论 |
| :--- | :--- | :--- | :--- | :--- |
| **Round 1** (`probe-7583`) | 30 条纯 PDF（`001–030`）<br>`lr=2e-5`, 20 steps | `0.5476 → 0.4627`<br>35.1 GiB | 欠拟合；暴露 `T=0` 贪心死循环与 OfficeCLI `text+runs` 双渲 bug | 修复渲染互斥 bug，切换 `T=0.2`，增大步数与 `lr` |
| **Round 2** (`probe-7583`) | 30 条纯 PDF（`001–030`）<br>`lr=8e-5`, 6 ep (48 steps) | `ckpt-32: 0.1562`<br>34.9 GiB | 纯 PDF 端到端 **`3/3`（100%）** 自主交付、`100%` 先看整页再裁图 | 证实 27B QLoRA 能学会纯 PDF 状态机，决定扩充高美学封面 |
| **Round 3** (`v6-160`) | 160 条混训（`001–030×2` + `031–130` 预喂 `assets/`）<br>`lr=5e-5`, 60 steps | `0.5812 → 0.1434`<br>35.9 GiB | 纯 PDF 端到端交付崩溃至 **`0/6`** | **预喂 `assets/` 与纯 PDF 入口存在严重分布冲突，不可混训** |
| **路线 A 对照** (`stage2` / 作业 `7859`) | Stage 1 脚本抽图 + Stage 2 模型只做排版 | `v6 ckpt-40: 0.228`<br>`spec-60/80 ≤ 0.10` | 4 篇 0 重叠论文：`ckpt-40` 获 **`4/4` 全优**（Base `1/4`）；过拟合 `spec-60/80` 掉回 `3/4` | 确定 **早停黄金区间 `loss ≈ 0.18–0.25`**；因依赖前置脚本偏离纯端到端目标而弃用 |
| **Pure-PDF V1** (作业 `8094`) | **265 条 100% 纯 PDF**<br>`lr=5e-5`, 3 ep (102 steps) | Ep1 末 `0.1403`<br>Ep2 末 `0.0671` | Base `0/4`；Ep1 `1/4`（Subword）；Ep2 `1/4`（FPN 10 轮高美学交付） | 证实纯 PDF 高美学完全可训出；定位评测搜索源退化 + 缺止损 + 44 URL 搜词三大死因 |
| **Pure-PDF V2** (作业 `8131`/`8139`) | **305 条纯 PDF V2**<br>`lr=3e-5`, 2 ep (78 steps) | `step 60: 0.2287`<br>`step 78: 0.2305` | 正常模式：`step60` `2/4` 有效/`0/4` 交付；`step78` `2/4` 有效/`1/4` 交付；压力模式：`0/4` 交付 | 逐行排查 `trajectory.jsonl` 锁定最深层瓶颈：**无思考 27B 长链自回归逐字复读死循环** |

---

## 三、四条核心实证发现

1. **早停黄金区间律**：`Qwen3.8-27B` NF4 QLoRA 在 `200–350` 条多模态轨迹规模下，最佳权重稳定落在 **`loss ≈ 0.18 – 0.25`**；压低到 `≤ 0.10` 会导致状态机僵化与过拟合。
2. **入口分布严格隔离律**：「预喂 `assets/`」与「纯 `paper.pdf` 端到端」混训会直接破坏自主探索能力；全面剥离 `assets/` 并通过物理溯源重构纯 PDF 数据集后，模型恢复自主扫图与高美学排版。
3. **短闭环视觉排版能力已充分具备**：路线 A 对照证明模型在纯排版闭环上已稳定达到 **`4/4`**（Base `1/4`），说明核心 `OfficeCLI` 视觉设计能力已被有效激活。
4. **单模型长链真正瓶颈定位（逐字复读）**：V2 在修好搜索源、清零 URL 搜词并锁定 `loss=0.23` 后，多篇论文（如 `FPN`、`Mask R-CNN`、`Subword`）已在前 5–8 轮成功定位图注并裁出可用图甚至画出成品，却在遇到 `FutureWarning`、未见空返回字面串或微小修稿缺陷后，在 `enable_thinking=False` 的无工作记忆状态下陷入连续 10+ 轮「逐字复读完全同一工具调用」直到耗尽 18 轮预算。

---

## 四、训练曲线与评测视觉对比

| Pure-PDF V1 训练 Loss 曲线（Job 8094） | Pure-PDF V2 训练 Loss 曲线（Job 8131） |
| :---: | :---: |
| ![V1 Loss](docs/assets/v1_training_loss.png) | ![V2 Loss](docs/assets/v2_training_loss.png) |

| V1 纯 PDF 自主交付成品（`FPN` & `Subword`） | V2 正常模式 4 篇 × 3 臂视觉对比（Job 8139） |
| :---: | :---: |
| ![V1 Pure PDF Outputs](docs/assets/v1_pure_pdf_outputs.png) | ![V2 Normal Eval](docs/assets/v2_eval_normal.png) |

| V2 断网压力模式对比（Job 8139） | 路线 A Stage-2 对照评测（Job 7859） |
| :---: | :---: |
| ![V2 Stress Eval](docs/assets/v2_eval_stress.png) | ![Stage 2 Comparison](docs/assets/stage2_cover_comparison.png) |

---

## 五、仓库目录结构与下一步破局路线

```text
ppt-agent-training/
├── README.md
├── .gitignore
├── docs/
│   ├── TRAINING_REPORT.md                 # 六轮训练、V2 双模式评测取证与完整技术复盘
│   ├── 训练与评测详细复盘报告.docx          # 完整排版 Word 版复盘汇报文档
│   └── assets/                            # Loss 曲线与各轮视觉效果对比图
└── experiments/
    ├── round1-2-probe-7583/               # Round 1 & Round 2 配置、指标与视觉对比
    ├── round3-v6-160/                     # Round 3 混训冲突实验（v6-160）
    ├── route-a-stage2/                    # 路线 A (Job 7859) 前置抽图+Stage2 对照脚本与汇总
    ├── pure-pdf-v1/                       # V1 (Job 8094) 完整训练/评测 runner、args 与日志
    └── pure-pdf-v2/                       # V2 (Jobs 8131/8139) 训练/评测/冒烟与双模式汇总
```

### 下一步建议路线
1. **15 分钟零重训因果对照（`v2-step78`）**：在评测 Runner 侧屏蔽 `FutureWarning` 并加上连续相同 tool call 拦截提示（同时对照短思考开关），直接验证打破复读锁死后的真实上限。
2. **原子工具收敛 + 显式短反思**：将手写 `bash(fitz/PIL)` 收敛为低熵原子 PDF 工具并将 18 轮长链压短至 6–8 轮。
3. **Agentic RL（GRPO）**：以 V2 为 cold-start，直接对「重复空转/耗尽轮次」施加负 Reward，对「≤10 轮交付 + 视觉审稿无遮挡」给予正 Reward，从优化目标上根治自回归死循环。
