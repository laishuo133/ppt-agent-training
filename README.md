# 纯 PDF 端到端学术论文封面 Agent（`Qwen3.8-27B` QLoRA 训练与双模式评测仓库）

[![Backbone](https://img.shields.io/badge/Model-Qwen3.8--27B_NF4_QLoRA-4338CA.svg)](experiments/pure-pdf-v2/runner/run.sh)
[![Framework](https://img.shields.io/badge/Trainer-ms--swift_4.6.1_DDP-1B365D.svg)](experiments/pure-pdf-v2/run-nf4-lr3e5/args.json)
[![Hardware](https://img.shields.io/badge/Compute-2×NVIDIA_A40_96GB-0F766E.svg)](experiments/pure-pdf-v2/gpu-nf4-lr3e5.csv)
[![Experiments](https://img.shields.io/badge/Rounds-15_Controlled_Experiments-B45309.svg)](docs/TRAINING_REPORT.md)
[![Held-Out 20](https://img.shields.io/badge/Bench20_v1--frozen-V2_95%25_(19%2F20)_vs_Base_90%25_vs_V4_80%25-16A34A.svg)](experiments/v4-slide1/eval/comparison.md)
[![V2-DSH38](https://img.shields.io/badge/V2--DSH38_Native_38t-20%2F20_Present_·_3.5K_tok_·_16_Deck_Slides-1D4ED8.svg)](experiments/v2-dsh38/eval/comparison.md)
[![Logo Tool](https://img.shields.io/badge/Direction_3-V2_5%2F5_Valid_(4%2F4_Logos)-0F766E.svg)](experiments/bench20-logo-tool/eval/comparison.md)
[![DSH 38-Tool](https://img.shields.io/badge/DSH_38--Tool-V2_5%2F5_Valid_(1%2F122_Non--Core)-1D4ED8.svg)](experiments/dsh38-compat/eval/comparison.md)
[![Multi-Slide Deck](https://img.shields.io/badge/Multi--Slide_Deck-V2_3%2F3_(18_Slides)_vs_Base_0%2F3-7C3AED.svg)](experiments/dsh38-strict-multislide/eval/stage2-multislide.md)
[![Dataset](https://img.shields.io/badge/Dataset-ppt--sft--traces_355_&_V2_305-16A34A.svg)](https://github.com/laishuo133/ppt-sft-traces)

本仓库专门存放 **纯 PDF 端到端学术论文封面与多页汇报 PPT Agent（`Qwen3.8-27B` NF4 QLoRA）** 的多轮训练配方、Slurm/vLLM 评测框架、**15 轮完整对照实验（含 `v1-frozen` 38 工具全量四方对照、`V2-DSH38` 纯 305 原生 38 工具重训、`V2` 95% 严交付、`V4-Slide1` 与多页回归）**、Loss 曲线、视觉效果对比图及逐行轨迹故障取证报告。

> **配套数据集仓库**：纯 PDF 轨迹数据本体（355 条 `v1-frozen` 38 工具轨迹 / 754 张观察图与 305 条 V2 基线 / 16 项自动化校验）已独立拆分至 [`laishuo133/ppt-sft-traces`](https://github.com/laishuo133/ppt-sft-traces)。

[V2-DSH38 原生 38 工具四方对照（20/20 `present` · 省 60% tok · 多页 16 页）](experiments/v2-dsh38/eval/comparison.md) · [V4-Slide1 微调与 v1-frozen 20 篇对照（V2 19/20 · 95%）](experiments/v4-slide1/eval/comparison.md) · [严格 38 工具回归 & 多页 MVP](experiments/dsh38-strict-multislide/eval/stage2-multislide.md) · [V4 多页错题本](experiments/dsh38-strict-multislide/eval/v4-training-findings.md) · [38 工具 DSH 兼容测试](experiments/dsh38-compat/eval/comparison.md) · [方向 3 标识工具复测](experiments/bench20-logo-tool/eval/comparison.md) · [20 篇 6 工具基准](experiments/bench20-base-vs-v2/eval/comparison.md) · [完整训练与评测复盘报告（在线图文）](docs/TRAINING_REPORT.md) · [详细复盘 Word 版](docs/训练与评测详细复盘报告.docx) · [路线 B 工具层对照](experiments/v2-tools-ablation/eval/comparison.md) · [Guard-Think 对照](experiments/v2-guard-ablation/eval/comparison.md) · [V3-Think 实验档案](experiments/pure-pdf-v3-think/) · [V2 实验档案](experiments/pure-pdf-v2/) · [路线 A 对照代码](experiments/route-a-stage2/)

---

## 一、实验平台与已验证微调配方

- **基座模型与微调栈**：`Qwen3.8-27B`（`ms-swift 4.6.1` NF4 4-bit QLoRA + BF16 计算 + 2-GPU DDP + `use_liger_kernel=true` + 非重入 `gradient_checkpointing`）。
- **显存排雷（`2 × NVIDIA A40 96GB`）**：全参数或 BF16 ZeRO-3 常规 LoRA 在反向传播阶段约差 `311 MiB` OOM；采用 **NF4 QLoRA + 冻结 ViT + LLM 全线性层 LoRA（rank=16, alpha=32）** 后，单卡峰值显存稳定控制在 `34.6 – 38.5 GiB`。
- **有效超参区间**：有效 batch size = `8`（单卡 `1` × 梯度累积 `4` × `2` 卡），推荐 **`learning_rate = 3e-5`**、训练 `2 Epoch`（每 20 步存盘），优先选择 **`loss ≈ 0.18 – 0.25`** 黄金区间 checkpoint，避免 `< 0.10` 引发状态机过拟合僵化。
- **推理与评测配置**：工作区初始仅放 `paper.pdf`；`vLLM BF16 TP=2` 部署，`temperature = 0.2`、`presence_penalty = 0.2`、`seed = 42`、预算 `max_turns = 18` / `max_calls = 36`；渲染层强制校验 `text` 与 `runs` 严格互斥。

---

## 二、十五轮实验与原生 38 工具全量四方对照

| 实验轮次 | 训练集与核心配方 | Loss 与显存 | 评测设置与实测结果 | 核心科学结论 |
| :--- | :--- | :--- | :--- | :--- |
| **Round 1** (`probe-7583`) | 30 条纯 PDF（`001–030`）<br>`lr=2e-5`, 20 steps | `0.5476 → 0.4627`<br>35.1 GiB | 欠拟合；暴露 `T=0` 贪心死循环与 OfficeCLI `text+runs` 双渲 bug | 修复渲染互斥 bug，切换 `T=0.2`，增大步数与 `lr` |
| **Round 2** (`probe-7583`) | 30 条纯 PDF（`001–030`）<br>`lr=8e-5`, 6 ep (48 steps) | `ckpt-32: 0.1562`<br>34.9 GiB | 纯 PDF 端到端 **`3/3`（100%）** 自主交付、`100%` 先看整页再裁图 | 证实 27B QLoRA 能学会纯 PDF 状态机，决定扩充高美学封面 |
| **Round 3** (`v6-160`) | 160 条混训（`001–030×2` + `031–130` 预喂 `assets/`）<br>`lr=5e-5`, 60 steps | `0.5812 → 0.1434`<br>35.9 GiB | 纯 PDF 端到端交付崩溃至 **`0/6`** | **预喂 `assets/` 与纯 PDF 入口存在严重分布冲突，不可混训** |
| **路线 A 对照** (`stage2` / 作业 `7859`) | Stage 1 脚本抽图 + Stage 2 模型只做排版 | `v6 ckpt-40: 0.228`<br>`spec-60/80 ≤ 0.10` | 4 篇 0 重叠论文：`ckpt-40` 获 **`4/4` 全优**（Base `1/4`）；过拟合 `spec-60/80` 掉回 `3/4` | 确定 **早停黄金区间 `loss ≈ 0.18–0.25`**；因依赖前置脚本偏离纯端到端目标而弃用 |
| **Pure-PDF V1** (作业 `8094`) | **265 条 100% 纯 PDF**<br>`lr=5e-5`, 3 ep (102 steps) | Ep1 末 `0.1403`<br>Ep2 末 `0.0671` | Base `0/4`；Ep1 `1/4`（Subword）；Ep2 `1/4`（FPN 10 轮高美学交付） | 证实纯 PDF 高美学完全可训出；定位评测搜索源退化 + 缺止损 + 44 URL 搜词三大死因 |
| **Pure-PDF V2** (作业 `8131`/`8139`) | **305 条纯 PDF V2**<br>`lr=3e-5`, 2 ep (78 steps), `enable_thinking=False` | `step 60: 0.2287`<br>`step 78: 0.2305` | 正常模式：`step60` `2/4` 有效/`0/4` 交付；`step78` `2/4` 有效/`1/4` 交付；压力模式：`0/4` 交付 | 逐行排查锁定核心瓶颈：**无思考 27B 长链自回归逐字复读死循环** |
| **V2 Guard-Think 对照**<br>(作业 `8175`/`8176` · 零重训) | **复用 `v2-step78`**（不重训）<br>屏蔽 `FutureWarning` + 防复读护栏 + `enable_thinking=True` | 无需重训<br>（直接复用 V2 `step 78`） | 正常 **`3/4` 有效 / `2/4` 交付**（护栏触发 `33→1`，`Mask R-CNN` 首次 12 轮交付）；压力 **`2/4` 交付**（搜索 `34→3`） | **实证原生 `<think>` 打破复读并解锁高审美**，但缺思考监督导致慢翻页/调裁/空搜索脑补 12 次假链接 |
| **Pure-PDF V3-Think** | 305 条离线补 25–70 字中文短思考 + 18.7% 开放指令<br>`lr=3e-5`, 78 steps, `enable_thinking=True` | `step 60: 0.4431`<br>`step 78: 0.4416`（卡在 0.44 欠拟合） | 正常：`v3-step60` `1/4`，`v3-step78` `2/4`（`subword` 7–8 轮、**`0` 未接地 URL**）；压力：`step60` `1/4`，`step78` `0/4` | **证伪离线合成短思考**：模板短句与原生思考冲突导致 loss 卡在 `0.44`，回传历史短思考反加剧复读 |
| **路线 B 工具层对照**<br>(`v2-tools-ablation` · 零重训) | **复用 `v2-step78` + `base` 对照**<br>`pdf-inspect` + 整页像素坐标刻度网 + 硬 URL 接地护栏 + `enable_thinking=True` | 无需重训<br>（直接复用 V2 `step 78`） | 4 篇双模式 **`6/8 (75%)`**：正常 **`3/4`**（均 `12.0` 轮）；压力 **`3/4`**（均 `9.5` 轮）；vs `base-tools-think` `5/8`（均 `14.5` 轮） | **三大黑洞全部清零**：`100%` 先看整页再裁图（`28/28` vs Base `10/14`）、`0` 护栏触发、`0` 假链接、`0` 网格泄漏 |
| **20 篇正式留出基准**<br>(`bench20-base-vs-v2` · 零重训) | **20 篇 `0` 重叠跨会议新基准**（`4` 锚点 + `16` 新论文）<br>Route B 工具链 + 思考续推与裁图防呆（40 次试次 + 换位双盲审美） | 无需重训<br>（直接复用 V2 `step 78`） | **`V2` 交付 `16/20 (80%)` vs `Base` `14/20 (70%)`**（`+10 pp`，`p=0.5`；有效与忠实均为 `18/20`）；`V2` 均 **`11.10` 轮** vs `Base` **`14.15` 轮**（省 20.7% token）；**开放指令 `8/8 (100%)`**，**非抓标 16 篇 `15/16 (93.8%)`**；双盲审美 `11` 平、`Base 5`、`V2 1`（`p=0.22`） | **大样本精准划出能力边界**：非抓标场景 V2 已稳达 `93.8%` 且明显更快更省；核心共性瓶颈在 **「原文图 + 抓官方标识」（`1/4`）**；V2 受浅色样本分布影响风格偏保守白底速通 |
| **方向 3 标识工具复测**<br>(`bench20-logo-tool` · Phase 1 5 篇硬骨头) | 在 Route B 上新增通用 `fetch-asset` CLI（`resvg_py` SVG/ZIP → 透明 PNG + 深浅底检测，0 预存素材），裁图提醒提前至第 3 次 | 无需重训<br>（直接复用 V2 `step 78`） | **`V2` 全部 5 篇 `5/5 (100%)` 有效**且 4 篇抓标 **`4/4` 全嵌高清官方透明标**（`fpn` 11 轮 4,063 tok 交付），均 **`5,354` tok**（较 `Base` `3/5` 有效、均 `8,537` tok **省 37% token**）；0 网格泄漏、0 未接地 URL | **彻底打穿 SVG→PNG 瓶颈**：3 篇抓标未记“交付”仅因 18 轮上限卡在最后 1–2 步（如 `paper211` 刚复查完、`paper370` 主动将 `Seattle 2027` 标纠错为 `Nashville 2025` 后刚渲染） |
| **DSH 38 工具兼容测试**<br>(`dsh38-compat` · 24 轮 · 作业 `8190`) | 5 篇代表论文 × 全量 38 项真实 DSH 工具定义（保留 `pdf-inspect` + `fetch-asset`，24 轮 / 48 调用） | 无需重训<br>（直接复用 V2 `step 78`） | **`V2` 有效 `5/5`、忠实 `4/5`、显式交付 `1/5`**（`fpn` 23 轮深色双栏成稿）vs `Base` 有效 `3/5`、忠实 `2/5`、交付 `0/5`；非核心 32 工具调用 V2 仅 **`1/122`**、Base `5/122`（偏离任务均为 `0`）；Prompt 增量 `+5,997` tok（最高单轮 `33,460`，`0` 超限）；**渲染/修改报错 Base `23/30`、V2 `26/42`** | **32 个额外 DSH 工具几乎零干扰；交付下降 100% 归因于原始 DSH 的 `render_slide`/`patch_commands` 参数 Schema 过于宽松**（10/10 首渲过外层校验但全被 OfficeCLI 拒收），修复 MCP 严格 Schema 是上线与多页前置必做项 |
| **严格 38 工具回归 & 多页 Deck MVP**<br>(`dsh38-strict-multislide` · 作业 `8191`) | 升级真实 MCP `server.py`（严格 Pydantic Schema + `slide_index` 多页支持）；Stage 1 测 5 篇单页（24 轮），Stage 2 测 3 篇 5–6 页完整学术汇报 PPT（42 轮） | 无需重训<br>（直接复用 V2 `step 78`） | **Stage 1**：`V2` 有效 **`5/5`**、忠实 **`5/5`**、交付 **`4/5`**、**首渲错 `0/5`**（Base `5/5` / `5/5` / `5/5` / 首渲错 `1/5`）；**Stage 2（5–6 页多页）**：**`V2` `3/3 (100%)` 完整建成 6 页（18 页全可编辑、0 几何告警、交付 `2/3`、峰值 `62.7K`）vs `Base` `0/3`（`mobilenet` 2 页、`fpn` 0 页、`paper370` 4 页撞爆 `65,536` 上限）**；`0` 网格泄漏、`0` 假链接、`19/19` 看页再裁 | **100% 证实严 Schema 彻底修复 38 工具单页；且零重训 V2 凭借 305 条纯 PDF SFT 效率复利在多页长程任务上全面碾压 Base（`3/3` vs `0/3`）**，并沉淀 5 项 V4 多页错题清单 |
| **`V4-Slide1` 微调与三臂全量对照**<br>(`v4-slide1` · 作业 `8222`/`8223`/`8224`) | `405` 条混合包（`305` 条 V2 38 工具 `1×` + `50` 条高审美 Slide-1 `2×`），`4×A40` DDP NF4 QLoRA，`max_length=24,576`（0 截断），`lr=3e-5`，2 ep (102 steps) | `step 80` 近 5 步均值 **`0.2175`**<br>峰值 `42.8 GiB` | **`v1-frozen` 38 工具 20 篇同协议全量重跑**：**`V2 Step 78` 创历史新高 `19/20 (95%)` 交付（`20/20` 有效、`5/20` 官方标、`3/4` 抓标嵌标）** > `Base` `18/20 (90%)` > `V4` `16/20 (80%)`（`0/20` 首渲错、`11.80` 轮/`5,676` tok 最省、`3/20` 深底，但 2 停 `present`、2 篇 18 次裁图耗尽）；换位双盲 `V4 vs Base` `3/12/5`、`V4 vs V2` `2/13/5`；**Part C 多页**：`V4` `0/3` 达 5 页（`4/4/2` 共 10 页）vs 冻结版 `V2` `2/3` | **锁定 `V2 Step 78 + v1-frozen 38 工具` 为单页冠军（95%）**；同时实证 **仅靠高比例单页 `patch`（52% 且 `2×` 上采样）且 0 多页轨迹，会诱发前页过度修补并拖垮多页推进** |
| **`V2-DSH38` 纯 305 原生 38 工具重训**<br>(`v2-dsh38` · 作业 `8226`/`8228–8230`) | 纯 `305` 条无损升格 38 工具底座（`0` 上采样、`0` 改动内容），`4×A40` DDP NF4 QLoRA，`max_length=24,576`（0 截断），`lr=3e-5`，2 ep (`78` steps) | `step 78` 近 5 步均值 **`0.2313`**<br>峰值 `42.5 GiB` | **单页 20 篇**：**`20/20` 有效、`20/20` 终稿复查、`20/20 (100%)` 自主 `stop` 并通过 `present` 交付终稿**（5 篇仅末轮正文漏复写文件名按严判记 `15/20`），均 **`10.05` 轮 / `3,477` tok**（较 Base 省 **60%**、较原 V2 省 **54.8%**），双盲对 Base **`4/12/4`（`p=1.0`）**；**多页 3 篇**：同合同全场最强 **`2/3` 成稿、`1/3` 交付（`paper370` 完整 6 页交付）、共 `16` 页（0 几何告警、2/3 看总览）** | **彻底证实 305 条原生 38 工具轨迹极快极稳**（消除训推合同差、省一半以上 token、多页同合同第一），并坐实 `V4-Slide1` 退化纯由 `50×2` 高 `patch` 过采导致 |

---

## 三、十二条核心实证发现

1. **早停黄金区间律**：`Qwen3.8-27B` NF4 QLoRA 在 `200–350` 条多模态轨迹规模下，最佳权重稳定落在 **`loss ≈ 0.18 – 0.25`**；压低到 `≤ 0.10` 会导致状态机僵化与过拟合，而卡在 `> 0.40`（如 V3 `0.44`）则明显欠拟合。
2. **入口分布严格隔离律**：「预喂 `assets/`」与「纯 `paper.pdf` 端到端」混训会直接破坏自主探索能力；全面剥离 `assets/` 并通过物理溯源重构纯 PDF 数据集后，模型恢复自主扫图与高美学排版。
3. **短闭环视觉排版能力已充分具备**：路线 A 对照证明模型在纯排版闭环上已稳定达到 **`4/4`**（Base `1/4`），说明核心 `OfficeCLI` 视觉设计能力已被有效激活。
4. **单模型无思考长链瓶颈（机械复读）**：V2 关闭思考训练与推理时，遇到 `FutureWarning`、未见空返回字面串或微小修稿缺陷后，在无工作记忆状态下陷入连续 10+ 轮「逐字复读完全同一工具调用」的死锁。
5. **原生思考打破复读与审美上限（`v2-step78-guard-think` 实证）**：零重训直接开启原生思考 + 防复读护栏后，护栏触发骤降至 `1` 次，4 篇全部产出了不同模式下的高颜值成品；但未受约束的原生思考会退回慢速逐页翻 PDF、反复盲调裁图与空搜索脑补 URL。
6. **人工合成短思考反伤原生推理分布（V3 证伪结论）**：离线脚本生成的 25–70 字中文模板短思考与 Qwen 原生思考分布冲突，导致训练 loss 停在 `0.44`、失去原生构图创造力，且回传历史短思考反而加剧整段复读。
7. **工具层设计实现 `1/8 → 4/8 → 6/8` 跃升（路线 B 实证）**：引入 `pdf-inspect`、整页像素坐标刻度网与 URL 接地规则后，将 4 篇双模式交付直接拉升至 **`6/8 (75.0%)`**（`28/28 = 100%` 先看页后裁图、`0` 假链接、`0` 网格泄漏）。
8. **20 篇正式留出基准揭示大样本真实边界（`bench20` 实证）**：在 20 篇严格零重叠基准（40 次试次）上，**V2 自主交付 `16/20 (80%)` > Base `14/20 (70%)`**、平均省 `3.05` 轮与 `20.7%` token（`0` 思考截断、`0` 假链接、`0` 网格泄漏），**开放指令 `8/8 (100%)`、非抓标 16 篇达 `15/16 (93.8%)`**。同时暴露两个明确改进靶点：**① 「原文图 + 抓官方标识」是两臂共同瓶颈（均仅 `1/4`）**；**② 独立双盲审美显示 `11` 对打平、`Base 5` 胜、`V2 1` 胜（`p=0.22`）**——V2 受浅色简洁样本占多数影响偏保守白底速通，而 Base 更愿意花轮次做深色与要点卡片装饰。
9. **完整 38 工具 DSH 零误调与宽松 Schema 诊断（`dsh38-compat` 实证）**：挂载全量 38 项真实 DSH 工具后，多出的 32 个工具对 V2 几乎零干扰（非核心调用仅 **`1/122`**、Base `5/122`，偏离任务均为 **`0`**），Prompt 增量 `+5,997` tok 且 `0` 次超限；交付率降至 Base `0/5` / V2 `1/5` 的唯一真凶是原始 DSH 对 `render_slide`/`patch_commands` 暴露了宽松 `commands: object[]` Schema，导致 **10/10 首次渲染全过外层校验却全被 OfficeCLI 拒收**（报错 Base `23/30`、V2 `26/42`；反观严格 6 工具下首渲 `9/9` 零错误）。这明确了上线与多页扩展的首要前提：必须在 OfficeCLI MCP 服务端直接对外暴露严格 JSON Schema。
10. **严格 Schema 恢复 38 工具单页且 V2 在多页长程碾压 Base（`dsh38-strict-multislide` 实证）**：在 MCP 服务端用 Pydantic 收紧 Schema 并兼容 `slide_index` 后，**Stage 1** 下 V2 首渲错误直接清零至 **`0/5`**（5/5 有效、5/5 忠实、4/5 交付）；同一 38 工具环境直接进 **Stage 2（5–6 页学术汇报 PPT）** 后，从未见过任何多页训练样本的 **V2 实现 `3/3 (100%)` 完整 6 页成稿（18 页全可编辑、页均 `0` 几何告警、`2/3` 显式交付、峰值 `62,739` 未超限）**，而 **`Base` 仅 `0/3`**（`mobilenet` 2 页、`fpn` 0 页、`paper370` 第 40 轮 4 页撞爆 `65,536` 上限）。同时沉淀出末尾留交付轮、改后重看新版、增量接口 `set /` 与单值 `margin`、实验表数字防混及裁图去残注 5 项 V4 多页训练靶点。
11. **`v1-frozen` 38 工具下 `V2` 刷新 95% 纪录与 `V4-Slide1` 单页过修诊断（`v4-slide1` 实证）**：在统一冻结版 38 工具契约上同协议重跑全量 20 篇后，**`V2 Step 78` 交付率由 6 工具 `16/20 (80%)` 跃升至 `19/20 (95%)`**（新 16 篇 `16/16` 全交、抓标 4 篇 `3/4` 真嵌高清标），成为单页最佳可用权重；反观将 50 条高比例修补（52% `patch`）单页轨迹 `2×` 上采样且不含多页样本训出的 **`V4-Slide1`**，虽拿到 `0/20` 首渲错、最省 token（`5,676`，较 Base `-34.4%`）与 `3/20` 深底封面，但单页交付回落至 `16/20`（2 篇停 `present`、2 篇 18 次裁图耗尽），多页也因反复修补前 2–4 页停在 `4/4/2` 页（`0/3` 达 5 页）。结论明确：保留 `V2 Step 78` 守住单页，多页突破须直接补入真正的多页长程轨迹并控制单页 `patch` 上采样比例。
12. **纯 305 原生 38 工具重训验证极致效率与四方因果闭环（`v2-dsh38` 实证）**：在不改 305 条内容分布、仅无损升级 38 工具契约训出 **`V2-DSH38`** 后，它在 20 篇留出集上达到 **`20/20` 有效、`20/20` 复查、`20/20 (100%)` 自主停在 `present` 交付**（仅 5 篇末轮回复漏复写文件名按严判记 `15/20`），平均仅 **`10.05` 轮 / `3,477` 输出 token**（较 Base 省 60%、较原 V2 省 54.8%），且在同合同 3 篇多页中拿下全场最多的 **`16` 页（`2/3` 成稿、`1/3` 完整交付 `paper370` 6 页、`0` 几何告警）**。这一严格对照彻底证明：305 条 V2 底座完全胜任原生 38 工具，此前 `V4-Slide1` 的退化确凿来自高 `patch` 过采。

---

## 四、训练曲线与评测视觉对比

### 4.1 20 篇正式留出基准对比（`Base` vs `V2 Step 78` · 40 次试次全览）

| 第 1–10 篇（含 4 篇锚点 + 6 篇新论文） | 第 11–20 篇（全新增顶会论文） |
| :---: | :---: |
| ![Bench20 Part 1](experiments/bench20-base-vs-v2/eval/cover-comparison-bench20-part1.png) | ![Bench20 Part 2](experiments/bench20-base-vs-v2/eval/cover-comparison-bench20-part2.png) |

### 4.2 方向 3 标识工具复测（5 篇硬骨头：`V2 5/5` 有效 & `4/4` 官方透明标 vs `Base 3/5`）

![Direction 3 Logo Tool Phase 1](experiments/bench20-logo-tool/eval/cover-comparison-phase1.png)

### 4.3 DSH 38 工具兼容测试对比（`Base` vs `V2 Step 78` · 24 轮）

![DSH 38-Tool Compat](experiments/dsh38-compat/eval/cover-comparison-dsh38.png)

### 4.4 严格 38 工具单页回归（`0/5` 首渲错误）

![Stage 1 Strict 38](experiments/dsh38-strict-multislide/eval/cover-comparison-stage1-strict38.png)

### 4.5 38 工具 5–6 页多页学术 PPT Deck MVP（`V2 3/3` 完整 6 页 vs `Base 0/3`）

![Stage 2 Multi-Slide Deck](experiments/dsh38-strict-multislide/eval/deck-comparison-stage2.png)

### 4.6 `V4-Slide1` 训练曲线、`v1-frozen` 20 篇三臂全量对照与多页回归

| `V4-Slide1` 4×A40 训练 Loss（选 `step 80`） | Part C 多页回归（`V2 2/3` vs `V4 0/3` 达 5 页） |
| :---: | :---: |
| ![V4 Training Loss](experiments/v4-slide1/eval/training-loss.png) | ![V4 Multi-Slide Regression](experiments/v4-slide1/eval/deck-comparison-v4.png) |

| `v1-frozen` 20 篇三臂对照 Part 1（`Base` / `V2` / `V4`） | `v1-frozen` 20 篇三臂对照 Part 2（`Base` / `V2` / `V4`） |
| :---: | :---: |
| ![V4 Bench20 Part 1](experiments/v4-slide1/eval/cover-comparison-v4-part1.jpg) | ![V4 Bench20 Part 2](experiments/v4-slide1/eval/cover-comparison-v4-part2.jpg) |

### 4.7 `V2-DSH38` 原生 38 工具重训曲线、四方 20 篇对比与多页同合同第一

| `V2-DSH38` 纯 305 原生 38 工具 Loss（选 `step 78`） | 3 篇多页同合同对照（`V2-DSH38` `16` 页 & `paper370` 交付） |
| :---: | :---: |
| ![V2-DSH38 Training Loss](experiments/v2-dsh38/eval/training-loss.png) | ![V2-DSH38 Multi-Slide](experiments/v2-dsh38/eval/deck-comparison-v2dsh38.png) |

| `v1-frozen` 四方全量对照 Part 1（`Base` / `V2` / `V4` / `V2-DSH38`） | `v1-frozen` 四方全量对照 Part 2（`Base` / `V2` / `V4` / `V2-DSH38`） |
| :---: | :---: |
| ![V2-DSH38 Bench20 Part 1](experiments/v2-dsh38/eval/cover-comparison-part1.jpg) | ![V2-DSH38 Bench20 Part 2](experiments/v2-dsh38/eval/cover-comparison-part2.jpg) |

### 4.8 路线 B 工具层对照（4 篇双模式 `6/8`）

| 正常搜索模式（`mobilenet` 8 轮 / `maskrcnn` 10 轮 / `subword` 12 轮） | 空搜索压力模式（`mobilenet` 9 轮 / `fpn` 12 轮 / `subword` 13 轮） |
| :---: | :---: |
| ![Route B Normal](docs/assets/v2_tools_normal.png) | ![Route B Stress](docs/assets/v2_tools_stress.png) |

### 4.9 V2 护栏与原生思考零重训对照（`v2-step78-guard-think`）

| 正常搜索模式（4 篇 × 3 条件） | 差搜索压力模式（4 篇 × 3 条件） |
| :---: | :---: |
| ![V2 Guard Normal](docs/assets/v2_guard_normal.png) | ![V2 Guard Stress](docs/assets/v2_guard_stress.png) |

### 4.10 V3-Think 合成短思考 SFT 训练与评测对照

| Pure-PDF V3 训练 Loss 曲线（卡死在 `0.44`） | V3 正常模式对比（`subword` 8 轮 / `fpn` 12 轮） | V3 压力模式对比（`v3-step60` `mobilenet` 16 轮） |
| :---: | :---: | :---: |
| ![V3 Loss](docs/assets/v3_training_loss.png) | ![V3 Normal Eval](docs/assets/v3_eval_normal.png) | ![V3 Stress Eval](docs/assets/v3_eval_stress.png) |

### 4.11 历史关键轮次对照（V1 / V2 / 路线 A）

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
│   ├── TRAINING_REPORT.md                 # 15 轮实验、v1-frozen 四方 20 篇对照与多页回归完整复盘
│   ├── 训练与评测详细复盘报告.docx          # 完整排版 Word 版阶段复盘报告
│   └── assets/                            # Loss 曲线与各轮视觉效果对比图（13 张）
└── experiments/
    ├── round1-2-probe-7583/               # Round 1 & Round 2 配置、指标与视觉对比
    ├── round3-v6-160/                     # Round 3 混训冲突实验（v6-160）
    ├── route-a-stage2/                    # 路线 A (Job 7859) 前置抽图+Stage2 对照脚本与汇总
    ├── pure-pdf-v1/                       # V1 (Job 8094) 完整训练/评测 runner、args 与日志
    ├── pure-pdf-v2/                       # V2 (Jobs 8131/8139) 训练/评测/冒烟与双模式汇总
    ├── v2-guard-ablation/                 # 零重训护栏与原生思考对照（Jobs 8175/8176）
    ├── pure-pdf-v3-think/                 # V3 合成短思考 SFT 训练、模板对齐与双模式对照
    ├── v2-tools-ablation/                 # 路线 B 工具层提效对照（pdf-inspect + 刻度网 + URL 接地，6/8）
    ├── bench20-base-vs-v2/                # 20 篇零重叠正式留出基准（V2 16/20 vs Base 14/20 + 换位双盲审美）
    ├── bench20-logo-tool/                 # 方向 3 fetch-asset 标识工具复测（5 篇硬骨头 V2 5/5 有效、4/4 官方标）
    ├── dsh38-compat/                      # 完整 38 工具 DSH 兼容评测（24 轮，零误调验证与宽松 Schema 诊断）
    ├── dsh38-strict-multislide/           # 严格 38 工具单页回归（0/5 首渲错）+ 5–6 页多页 MVP（V2 3/3 vs Base 0/3）
    ├── v4-slide1/                         # V4-Slide1 4×A40 微调、v1-frozen 20 篇三臂对照（V2 19/20）与多页回归
    └── v2-dsh38/                          # 纯 305 原生 38 工具重训、20/20 present 交付（3.5K tok）与多页 16 页四方对照
```

### 下一步建议路线
1. **单页 38 工具阶段正式收官**：`V2 Step 78`（严文本交付 **`19/20 = 95%`**）与 `V2-DSH38`（原生 38 工具 **`20/20` `present` 交付** · 均 **`3,477` tok** 省 60% · 同合同多页 `16` 页第一）共同构筑单页完整基线。
2. **挑选高颜值多页学术汇报母版 → 启动多页轨迹与 `V4-Deck` 合训**：等选定结构清晰的 5–7 版式学术汇报母版后，沿 `ppt-v4-traces-slide1` 的 `work/` 扩充 **60–80 条完整多页轨迹**（压低 `patch` 至 ≤25%、强制 Python 复算实验表、末尾看总览且文本带文件名交付），再与 `305` 条原生 38 工具底座合训终极 **`V4-Deck`**。
