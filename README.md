# 纯 PDF 端到端学术论文封面 Agent（`Qwen3.8-27B` QLoRA 训练与双模式评测仓库）

[![Backbone](https://img.shields.io/badge/Model-Qwen3.8--27B_NF4_QLoRA-4338CA.svg)](experiments/pure-pdf-v2/runner/run.sh)
[![Framework](https://img.shields.io/badge/Trainer-ms--swift_4.6.1_DDP-1B365D.svg)](experiments/pure-pdf-v2/run-nf4-lr3e5/args.json)
[![Hardware](https://img.shields.io/badge/Compute-2×NVIDIA_A40_96GB-0F766E.svg)](experiments/pure-pdf-v2/gpu-nf4-lr3e5.csv)
[![Experiments](https://img.shields.io/badge/Rounds-8_Controlled_Experiments-B45309.svg)](docs/TRAINING_REPORT.md)
[![Dataset](https://img.shields.io/badge/Dataset-ppt--sft--traces_V2_(305)-16A34A.svg)](https://github.com/laishuo133/ppt-sft-traces)

本仓库专门存放 **纯 PDF 端到端学术论文封面 Agent（`Qwen3.8-27B` NF4 QLoRA）** 的多轮训练配方、Slurm/vLLM 评测框架、**8 轮完整对照实验记录（Round 1–3 → Route A → V1 → V2 → Guard-Think 零重训对照 → V3-Think 合成短思考 SFT）**、Loss 曲线、视觉效果对比图及逐行轨迹故障取证报告。

> **配套数据集仓库**：纯 PDF 轨迹数据本体（305 条 V2 轨迹 / 549 张观察图 / 16 项自动化校验）已独立拆分至 [`laishuo133/ppt-sft-traces`](https://github.com/laishuo133/ppt-sft-traces)。

[完整训练与评测复盘报告（在线图文）](docs/TRAINING_REPORT.md) · [详细复盘 Word 版](docs/训练与评测详细复盘报告.docx) · [Guard-Think 零重训对照](experiments/v2-guard-ablation/eval/comparison.md) · [V3-Think 实验档案](experiments/pure-pdf-v3-think/) · [V2 实验档案](experiments/pure-pdf-v2/) · [路线 A 对照代码](experiments/route-a-stage2/)

---

## 一、实验平台与已验证微调配方

- **基座模型与微调栈**：`Qwen3.8-27B`（`ms-swift 4.6.1` NF4 4-bit QLoRA + BF16 计算 + 2-GPU DDP + `use_liger_kernel=true` + 非重入 `gradient_checkpointing`）。
- **显存排雷（`2 × NVIDIA A40 96GB`）**：全参数或 BF16 ZeRO-3 常规 LoRA 在反向传播阶段约差 `311 MiB` OOM；采用 **NF4 QLoRA + 冻结 ViT + LLM 全线性层 LoRA（rank=16, alpha=32）** 后，单卡峰值显存稳定控制在 `34.6 – 38.5 GiB`。
- **有效超参区间**：有效 batch size = `8`（单卡 `1` × 梯度累积 `4` × `2` 卡），推荐 **`learning_rate = 3e-5`**、训练 `2 Epoch`（每 20 步存盘），优先选择 **`loss ≈ 0.18 – 0.25`** 黄金区间 checkpoint，避免 `< 0.10` 引发状态机过拟合僵化。
- **推理与评测配置**：工作区初始仅放 `paper.pdf`；`vLLM BF16 TP=2` 部署，`temperature = 0.2`、`presence_penalty = 0.2`、`seed = 42`、预算 `max_turns = 18` / `max_calls = 36`；渲染层强制校验 `text` 与 `runs` 严格互斥。

---

## 二、八轮训练与评测实验全景对比

| 实验轮次 | 训练集与核心配方 | Loss 与显存 | 评测设置与实测结果 | 核心科学结论 |
| :--- | :--- | :--- | :--- | :--- |
| **Round 1** (`probe-7583`) | 30 条纯 PDF（`001–030`）<br>`lr=2e-5`, 20 steps | `0.5476 → 0.4627`<br>35.1 GiB | 欠拟合；暴露 `T=0` 贪心死循环与 OfficeCLI `text+runs` 双渲 bug | 修复渲染互斥 bug，切换 `T=0.2`，增大步数与 `lr` |
| **Round 2** (`probe-7583`) | 30 条纯 PDF（`001–030`）<br>`lr=8e-5`, 6 ep (48 steps) | `ckpt-32: 0.1562`<br>34.9 GiB | 纯 PDF 端到端 **`3/3`（100%）** 自主交付、`100%` 先看整页再裁图 | 证实 27B QLoRA 能学会纯 PDF 状态机，决定扩充高美学封面 |
| **Round 3** (`v6-160`) | 160 条混训（`001–030×2` + `031–130` 预喂 `assets/`）<br>`lr=5e-5`, 60 steps | `0.5812 → 0.1434`<br>35.9 GiB | 纯 PDF 端到端交付崩溃至 **`0/6`** | **预喂 `assets/` 与纯 PDF 入口存在严重分布冲突，不可混训** |
| **路线 A 对照** (`stage2` / 作业 `7859`) | Stage 1 脚本抽图 + Stage 2 模型只做排版 | `v6 ckpt-40: 0.228`<br>`spec-60/80 ≤ 0.10` | 4 篇 0 重叠论文：`ckpt-40` 获 **`4/4` 全优**（Base `1/4`）；过拟合 `spec-60/80` 掉回 `3/4` | 确定 **早停黄金区间 `loss ≈ 0.18–0.25`**；因依赖前置脚本偏离纯端到端目标而弃用 |
| **Pure-PDF V1** (作业 `8094`) | **265 条 100% 纯 PDF**<br>`lr=5e-5`, 3 ep (102 steps) | Ep1 末 `0.1403`<br>Ep2 末 `0.0671` | Base `0/4`；Ep1 `1/4`（Subword）；Ep2 `1/4`（FPN 10 轮高美学交付） | 证实纯 PDF 高美学完全可训出；定位评测搜索源退化 + 缺止损 + 44 URL 搜词三大死因 |
| **Pure-PDF V2** (作业 `8131`/`8139`) | **305 条纯 PDF V2**<br>`lr=3e-5`, 2 ep (78 steps), `enable_thinking=False` | `step 60: 0.2287`<br>`step 78: 0.2305` | 正常模式：`step60` `2/4` 有效/`0/4` 交付；`step78` `2/4` 有效/`1/4` 交付；压力模式：`0/4` 交付 | 逐行排查锁定核心瓶颈：**无思考 27B 长链自回归逐字复读死循环** |
| **V2 Guard-Think 对照**<br>(作业 `8175`/`8176` · 零重训) | **复用 `v2-step78`**（不重训）<br>屏蔽 `FutureWarning` + 防复读护栏 + `enable_thinking=True` | 无需重训<br>（直接复用 V2 `step 78`） | **目前综合最强**：正常 **`3/4` 有效 / `2/4` 交付**（护栏触发 `33→1`，`Mask R-CNN` 历史首次抓 CVF 标并 12 轮交付）；压力 **`2/4` 交付**（搜索 `34→3`，`Subword` 画出深蓝卡片封面） | **实证打破复读的关键是原生 `<think>`**：护栏+思考把重复压零并激活高审美，但未经过 `<think>` 监督导致退回慢翻页/多轮调裁/空搜索脑补 12 次未接地 URL |
| **Pure-PDF V3-Think** | 305 条离线补 25–70 字中文短思考 + 18.7% 开放指令<br>`lr=3e-5`, 78 steps, `enable_thinking=True` | `step 60: 0.4431`<br>`step 78: 0.4416`（卡在 0.44 欠拟合） | 正常：`v3-step60` `1/4`，`v3-step78` `2/4`（`subword` 7–8 轮交付、**`0` 未接地 URL**）；压力：`step60` `1/4`，`step78` `0/4`（护栏狂撞 32 次） | **证伪离线合成短思考**：人工模板中文短句与原生 `<think>` 分布冲突导致 loss 卡在 `0.44`，历史短思考回传反将复读升级为连续 17 轮复读同一句思考 |

---

## 三、六条核心实证发现

1. **早停黄金区间律**：`Qwen3.8-27B` NF4 QLoRA 在 `200–350` 条多模态轨迹规模下，最佳权重稳定落在 **`loss ≈ 0.18 – 0.25`**；压低到 `≤ 0.10` 会导致状态机僵化与过拟合，而卡在 `> 0.40`（如 V3 `0.44`）则明显欠拟合。
2. **入口分布严格隔离律**：「预喂 `assets/`」与「纯 `paper.pdf` 端到端」混训会直接破坏自主探索能力；全面剥离 `assets/` 并通过物理溯源重构纯 PDF 数据集后，模型恢复自主扫图与高美学排版。
3. **短闭环视觉排版能力已充分具备**：路线 A 对照证明模型在纯排版闭环上已稳定达到 **`4/4`**（Base `1/4`），说明核心 `OfficeCLI` 视觉设计能力已被有效激活。
4. **单模型无思考长链瓶颈（机械复读）**：V2 关闭思考训练与推理时，遇到 `FutureWarning`、未见空返回字面串或微小修稿缺陷后，在无工作记忆状态下陷入连续 10+ 轮「逐字复读完全同一工具调用」的死锁。
5. **原生思考打破复读与审美上限（`v2-step78-guard-think` 实证）**：零重训直接开启原生思考 + 防复读护栏后，护栏触发骤降至 `1` 次，4 篇全部产出了不同模式下的高颜值成品（包括 `Mask R-CNN` 抓出 CVF 标与深蓝版 `Subword`）；但因为原生思考未受 SFT 纪律约束，会在 `<think>` 中退回慢速逐页翻看 PDF、反复盲调裁图框或空搜索时脑补 URL。
6. **人工合成短思考反伤原生推理分布（V3 证伪结论）**：离线脚本强行生成的 25–70 字中文模板短思考与 Qwen 原生思考分布冲突，导致训练 loss 停在 `0.44`、失去原生构图创造力，且回传历史短思考反而加剧整段复读。若要监督思考过程，必须通过真机原生输出做 Rejection Sampling / RFT，而非人工填模板短句。

---

## 四、训练曲线与评测视觉对比

### 4.1 V2 护栏与原生思考零重训对照（目前最强基准 · `v2-step78-guard-think`）

| 正常搜索模式（4 篇 × 3 条件） | 差搜索压力模式（4 篇 × 3 条件） |
| :---: | :---: |
| ![V2 Guard Normal](docs/assets/v2_guard_normal.png) | ![V2 Guard Stress](docs/assets/v2_guard_stress.png) |

### 4.2 V3-Think 合成短思考 SFT 训练与评测对照

| Pure-PDF V3 训练 Loss 曲线（卡死在 `0.44`） | V3 正常模式对比（`subword` 8 轮 / `fpn` 12 轮） | V3 压力模式对比（`v3-step60` `mobilenet` 16 轮） |
| :---: | :---: | :---: |
| ![V3 Loss](docs/assets/v3_training_loss.png) | ![V3 Normal Eval](docs/assets/v3_eval_normal.png) | ![V3 Stress Eval](docs/assets/v3_eval_stress.png) |

### 4.3 历史关键轮次对照（V1 / V2 / 路线 A）

| Pure-PDF V1 训练 Loss（Job 8094） | Pure-PDF V2 训练 Loss（Job 8131） | 路线 A Stage-2 对照（Job 7859） |
| :---: | :---: | :---: |
| ![V1 Loss](docs/assets/v1_training_loss.png) | ![V2 Loss](docs/assets/v2_training_loss.png) | ![Stage 2 Comparison](docs/assets/stage2_cover_comparison.png) |

| V1 纯 PDF 自主交付（`FPN` & `Subword`） | V2 正常模式对比（Job 8139） | V2 断网压力模式对比（Job 8139） |
| :---: | :---: | :---: |
| ![V1 Pure PDF Outputs](docs/assets/v1_pure_pdf_outputs.png) | ![V2 Normal Eval](docs/assets/v2_eval_normal.png) | ![V2 Stress Eval](docs/assets/v2_eval_stress.png) |

---

## 五、仓库目录结构与下一步破局路线

```text
ppt-agent-training/
├── README.md
├── .gitignore
├── docs/
│   ├── TRAINING_REPORT.md                 # 8 轮训练、Guard-Think 与 V3-Think 完整技术复盘
│   ├── 训练与评测详细复盘报告.docx          # 完整排版 Word 版阶段复盘报告
│   └── assets/                            # Loss 曲线与各轮视觉效果对比图（11 张）
└── experiments/
    ├── round1-2-probe-7583/               # Round 1 & Round 2 配置、指标与视觉对比
    ├── round3-v6-160/                     # Round 3 混训冲突实验（v6-160）
    ├── route-a-stage2/                    # 路线 A (Job 7859) 前置抽图+Stage2 对照脚本与汇总
    ├── pure-pdf-v1/                       # V1 (Job 8094) 完整训练/评测 runner、args 与日志
    ├── pure-pdf-v2/                       # V2 (Jobs 8131/8139) 训练/评测/冒烟与双模式汇总
    ├── v2-guard-ablation/                 # 零重训护栏与原生思考对照（Jobs 8175/8176）
    └── pure-pdf-v3-think/                 # V3 合成短思考 SFT 训练、模板对齐与双模式对照
```

### 下一步建议路线（以 `v2-step78-guard-think` 为最优底座）
1. **工具层零重训提效（最高性价比）**：在 `v2-step78-guard-think` 上保留其原生思考和防复读护栏，仅从工具侧补齐三项轻量能力：
   - 原子 PDF 扫图注工具（1 步返回首页信息 + 全篇 Figure 页码，彻底消灭 9 轮逐页翻 PDF）；
   - 渲染整页 PNG 自动叠加轻量像素坐标刻度网（1 步看图报准裁图框，彻底消灭 5–7 轮盲调 `PIL`）；
   - 评测层 URL 接地检查（直接拦截未出现在 PDF 或前序搜索结果里的臆测 `web_fetch` 地址）。
2. **原生思考 Rejection Sampling（RFT）与 Agentic RL（GRPO）**：不再人工合成模板短句，而是用强模型或当前 `v2-step78-guard-think` 真机运行自采原生思考高质量成功轨迹做 RFT，再接入 GRPO 惩罚复读空转与无效超时。
