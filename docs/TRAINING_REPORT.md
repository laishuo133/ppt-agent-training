# 纯 PDF 端到端学术论文封面 Agent（`Qwen3.8-27B` QLoRA）训练与评测技术复盘报告

> **基座模型与微调框架**：`Qwen3.8-27B` · `ms-swift 4.6.1` NF4 QLoRA + BF16 DDP · `vLLM BF16 TP=2`  
> **算力硬件**：`2 × NVIDIA A40 (96 GB VRAM)`  
> **配套轨迹仓库**：[`laishuo133/ppt-sft-traces`](https://github.com/laishuo133/ppt-sft-traces)（`dataset/train-pure-pdf-v2.jsonl`，305 条纯 PDF 轨迹）  
> **配套 Word 下载**：[训练与评测详细复盘报告（`.docx`）](训练与评测详细复盘报告.docx)

---

## 核心定位与六大实证结论

围绕 **「仅输入原始 `paper.pdf`，由单个 `Qwen3.8-27B` 多模态 Agent 端到端完成读论文、搜官网/抓标识、全篇扫图注、看整页精准裁图、OfficeCLI 生成可编辑 `cover.pptx`、视觉审稿纠错并交付」** 的研究目标，我们完成了 8 轮实验与对照（覆盖 Round 1–3、路线 A、Pure-PDF V1、Pure-PDF V2、零重训 Guard-Think 对照以及 V3 合成短思考 SFT），系统沉淀出以下 6 条核心实证结论：

1. **早停黄金区间律**：`Qwen3.8-27B` NF4 QLoRA 在 `200–350` 条轨迹规模下，最佳权重严格落在 **`loss ≈ 0.18–0.25`**；压低到 `≤ 0.10` 会导致状态机僵化与过拟合，而停在 `> 0.40`（如 V3 `0.44`）则会陷入严重欠拟合。
2. **入口分布不可混训律**：将「预喂 `assets/`」与「纯 `paper.pdf`」按 `100 : 60` 混训，模型会遗忘纯 PDF 自主探索链路导致交付率掉至 `0/6`；全面剥离 `assets/` 与 227 条原 PPT 自定义插画/头像并重构纯 PDF 数据集后，模型恢复自主扫图精裁与高美学交付。
3. **短闭环视觉排版能力已充分具备**：路线 A 对照实验（作业 `7859`）证明，一旦把前端抽图剥离出去，微调模型即可达到 **`4/4`（100%）显式交付、`4/4` 核心图清晰、`4/4` 首渲零几何错误**（零样本 Base 仅 `1/4`）。
4. **无思考长链的核心死因是「机械复读」**：V2 在 `loss=0.23` 黄金区间下，遇到 `FutureWarning`、未见空搜索提示或二次修稿微瑕时，因关闭思考且缺少状态记忆，在低熵下逐字复读同一工具调用直到耗尽 18 轮。
5. **原生 `<think>` 打破复读并释放顶会级审美，但缺 SFT 思考纪律**：在 `v2-step78` 上零重训开启原生思考 + 防复读护栏后，护栏触发骤降至 `1` 次，`Mask R-CNN` 历史首次抓出 CVF 官方标并 12 轮自主交付，压力模式下 `Subword` 0 搜索直接生成深蓝高颜值卡片封面；但未受监督的原生思考会退回 Base 习惯（慢速翻 9 页 PDF、多次调裁、空搜索脑补 12 次未接地 URL）。
6. **人工离线合成中文短思考不可行**：V3 强行用 25–70 字模板短思考监督 `<think>` 后，loss 卡在 `0.44` 降不下去，原生审美创造力受损，且历史短思考回传上下文后把「复读工具」放大成「连续 17 轮复读同一句思考」。若要训思考能力，应基于原生高质量输出做 Rejection Sampling / RFT，并从工具层直接消除翻页与盲算像素痛点。

---

## 一、评测工具链排查与 `2×A40` 显存配方

### 1.1 底层评测工程修补
在 Round 1 实测中暴露并修复了两个基础设施隐患（后续全轮次 `0` 复发）：
1. **OfficeCLI `text` 与 `runs` 双重渲染 Bug**：同元素同时存在 `text` 与 `runs` 时渲染器叠加输出双份文字；后续在 `render_slide` 与 `patch_commands` 封装层强制实施互斥并自动清理旧字段。
2. **`T=0` 贪心死循环**：确定性采样极易导致重复 tool call 锁死；全部正式评测统一采用 `temperature=0.2`、`presence_penalty=0.2`、`seed=42`，预算 `max_turns=18`、`max_calls=36`。

### 1.2 `2 × NVIDIA A40` 显存配置与 Loss Masking
- 尝试 BF16 DeepSpeed ZeRO-3 全参数或常规 LoRA 在反向传播阶段约差 **311 MiB** OOM；最终采用 **`ms-swift 4.6.1` + NF4 QLoRA + BF16 计算 + 2-GPU DDP + `use_liger_kernel=true` + 非重入梯度检查点 + 冻结 ViT**，对 LLM 全部 496 个线性模块挂载 LoRA（rank=`16`, alpha=`32`），单卡峰值显存稳定在 **`34.6 – 38.5 GiB`**。
- 训练中保留 `115` 轮残次初裁/初稿微瑕步并标记 `loss=false` 仅作上下文，重点监督看图诊断后的重裁与 `patch_commands` 纠错动作（`loss=true` 占 `96.3%`）。

---

## 二、八轮实验全景对比

| 实验轮次 | 训练集与配方 | 核心 Loss 与显存 | 评测设置与实测结果 | 关键发现 |
| :--- | :--- | :--- | :--- | :--- |
| **Round 1** | 30 条（`001–030`）<br>`lr=2e-5`, 20 steps | `0.5476 → 0.4627`<br>35.1 GiB | 欠拟合，暴露 `T=0` 死循环与 `text+runs` 双渲 | 修好渲染器文本互斥，切换 `T=0.2` |
| **Round 2** | 30 条（`001–030`）<br>`lr=8e-5`, 48 steps | `ckpt-32: 0.1562`<br>34.9 GiB | 纯 PDF 端到端 **`3/3`（100%）** 交付、**`100%`** 看页裁图 | 证实 QLoRA 能跑通纯 PDF，但版式偏素 |
| **Round 3** | 160 条混训（`30×2` + `100` `assets/`）<br>`lr=5e-5`, 60 steps | `0.5812 → 0.1434`<br>35.9 GiB | 纯 PDF 端到端崩溃至 **`0/6`** | **预喂 `assets/` 与纯 PDF 不可混训** |
| **路线 A 对照**<br>（作业 `7859`） | Stage 1 抽图脚本 + Stage 2 模型只做排版 | `v6 ckpt-40: 0.228`<br>`spec-60/80 ≤ 0.10` | 4 篇 0 重叠论文：`ckpt-40` **`4/4` 全优** vs Base `1/4`；过拟合 `spec-60/80` 掉回 `3/4` | 确定 **早停区间 `0.18–0.25`**；因依赖脚本偏离单模型端到端而弃用 |
| **Pure-PDF V1**<br>（作业 `8094`） | **265 条纯 PDF**<br>`lr=5e-5`, 102 steps | Ep1 末 `0.1403`<br>Ep2 末 `0.0671` | Base `0/4`；Ep1 `1/4`（Subword）；Ep2 `1/4`（FPN 10 轮高美学） | 证明纯 PDF 高美学可训出；锁定搜索退化 + 缺止损 + URL 搜词死因 |
| **Pure-PDF V2**<br>（作业 `8131`/`8139`） | **305 条纯 PDF V2**<br>`lr=3e-5`, 78 steps, `thinking=False` | `step 60: 0.2287`<br>`step 78: 0.2305` | 正常模式：`step60` `2/4` 有效/`0/4` 交付；`step78` `2/4` 有效/`1/4` 交付；压力模式：`0/4` 交付 | 暴露 **27B 无思考长链自回归逐字复读** 最深层瓶颈 |
| **Guard-Think 对照**<br>（作业 `8175`/`8176`） | **零重训复用 `v2-step78`**<br>防复读护栏 + 消 `FutureWarning` + `thinking=True` | 无需重训 | **目前最优**：正常 `3/4` 有效 / `2/4` 交付（护栏 `33→1`）；压力 `2/4` 交付（搜索 `34→3`） | 证实原生思考可彻底打破复读并解锁顶会级视觉效果 |
| **Pure-PDF V3-Think** | 305 条人工中文短思考（25–70 字）+ 18.7% 开放指令<br>`lr=3e-5`, 78 steps, `thinking=True` | `step 60: 0.4431`<br>`step 78: 0.4416` | 正常：`step60` `1/4`, `step78` `2/4`（0 假链接）；压力：`step60` `1/4`, `step78` `0/4` | 实证离线模板短思考与原生思考分布冲突且加剧文字复读 |

---

## 三、Pure-PDF V1（Job 8094）训练与逐篇剖析

在 `2×A40` 上完成 3 Epoch（`102` steps，有效 batch size = `8`），单卡峰值显存 `38,545 MiB` / `35,915 MiB`。`V1-Ep1` 在极简开放指令下 15 轮自主交付 `Subword Units`，`V1-Ep2` 10 轮全自主完成 `FPN` 全篇扫图注 → 精裁四联图 → 双栏交付；而 `Mask R-CNN` 前 9 轮完美裁图后在第 10–18 轮陷入“往搜索框塞 `https://`”死循环，直接促成了 V2 的清洗与 40 条止损轨迹建设。

| Pure-PDF V1 训练 Loss 曲线 | Pure-PDF V1 纯 PDF 自主交付成品 |
| :---: | :---: |
| ![V1 Loss](assets/v1_training_loss.png) | ![V1 Pure PDF Outputs](assets/v1_pure_pdf_outputs.png) |

---

## 四、Pure-PDF V2（Jobs 8131 / 8139）双模式评测取证

V2 将学习率降至 `3e-5`（78 步），成功把 `step 60`（`0.2287`）与 `step 78`（`0.2305`）稳定锁在 `0.16–0.26` 黄金区间，并在重构后的搜索后端上跑完 12 次正常模式 + 4 次断网压力测试。虽然 `MobileNetV2` 成功交付、且 `FPN` / `Mask R-CNN` 前段均成功定位图注，但在 `enable_thinking=False` 下 `Subword`（遇 1 行 `FutureWarning`）、`FPN`（修稿像素未变）、`Mask R-CNN` 与压力版 `MobileNetV2`（遇 `No relevant results found.`）均连续 4–15 轮逐字复读同一调用直至耗尽 18 轮。

![Pure-PDF V2 训练 Loss 曲线](assets/v2_training_loss.png)

| V2 正常模式 4 篇 × 3 臂对比图 | V2 断网 / 噪音压力模式对比图 |
| :---: | :---: |
| ![V2 Normal Eval](assets/v2_eval_normal.png) | ![V2 Stress Eval](assets/v2_eval_stress.png) |

---

## 五、V2 防复读护栏与原生思考零重训对照（Jobs 8175 / 8176）

为验证「打破复读锁死后的真实上限」，我们不改任何权重，直接复用 `v2-step78` 在 [`experiments/v2-guard-ablation`](../experiments/v2-guard-ablation/) 中对照 `guard`（屏蔽 `FutureWarning` + 连续重复调用拦截）与 `guard-think`（额外开启 `enable_thinking=True`）：

| 场景 | 条件 | 有效 PPTX | 自主交付 | 护栏触发 | 搜索执行 | 核心观察 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **正常** | `v2-step78` 原版 | 2/4 | 1/4 | 0 | 2 | `subword`、`maskrcnn` 机械复读 `bash` 14–15 次死锁 |
| **正常** | `v2-step78-guard` | 2/4 | 1/4 | **33** | 4 | 不思考时即使护栏提示仍机械硬撞 13–14 次；`fpn` 9 轮交付 |
| **正常** | **`v2-step78-guard-think`** | **3/4** | **2/4** | **1** | **1** | **复读几乎消失！`Mask R-CNN` 历史首次 12 轮抓出 CVF Logo 并交付；`MobileNetV2` 14 轮交付大幅放大架构图** |
| **压力** | `v2-step78` 原版 | 1/4 | 0/4 | 0 | **34** | 全军覆没，狂刷 34 次无效搜索 |
| **压力** | `v2-step78-guard` | **3/4** | **2/4** | 22 | 10 | `fpn` 9 轮交付、`maskrcnn` 16 轮交付高清图 |
| **压力** | **`v2-step78-guard-think`** | 2/4 | **2/4** | 6 | **3** | **搜索 34→3 次！`Subword`（0 搜索）画出深蓝底+金色 ACL 2016 + 底部三栏 BPE 卡片；`FPN` 11 轮 0 搜索交付** |

**对 `guard-think` 剩余 4 篇未交付试次逐行溯源**：
- 均并非“复读”或“不会排版”，而是因为 `v2-step78` 未在 `<think>` 下训练，开启原生思考后部分退回了慢节奏 Base 行为：`normal/subword` 将全部 9 页 PDF 渲染并逐页 `read_image` 翻看了 9 轮；`normal/fpn` 与 `stress/mobilenet` 花 5–7 轮反复微调 `PIL` 像素裁图框；`stress/maskrcnn` 在空搜索后自行脑补 5 个域名提交了 12 次未接地 `web_fetch`。

| 护栏与思考对照 · 正常模式 | 护栏与思考对照 · 压力模式 |
| :---: | :---: |
| ![V2 Guard Normal](assets/v2_guard_normal.png) | ![V2 Guard Stress](assets/v2_guard_stress.png) |

---

## 六、Pure-PDF V3-Think 合成短思考 SFT 证伪实验

针对上述“开思考缺少 SFT 纪律”的诊断，我们在 [`experiments/pure-pdf-v3-think`](../experiments/pure-pdf-v3-think/) 离线为 305 条 V2 全量 3,091 个助手轮次补上了 25–70 字的接地中文短思考，并将开放指令提至 18.7%，在模板逐 token 严格校验（`6/6` 前缀全匹配、最长 16,945 token、0 超长）后用 `enable_thinking=True`、`lr=3e-5` 重训 78 步，得到明确的证伪结论：

| 实验指标 | `v2-step78-guard-think`（参考） | `v3-step60` | `v3-step78` |
| :--- | :---: | :---: | :---: |
| **末 5 步均值 Loss** | `0.2305`（黄金区） | `0.44305`（欠拟合横盘） | `0.44164`（欠拟合横盘） |
| **正常模式（有效 / 交付 / 护栏 / 假链接）** | **3/4** / **2/4** / **1** / 0 | 3/4 / 1/4 / 29 / **0** | 3/4 / **2/4** / 4 / **0** |
| **压力模式（有效 / 交付 / 护栏 / 假链接）** | 2/4 / **2/4** / 6 / 12 | **3/4** / 1/4 / 28 / **0** | 0/4 / 0/4 / 32 / **0** |

- **原因实锤**：① 人工模板中文短句与 Qwen 原生思考分布差异巨大，导致训练 loss 从第 50 步开始横盘在 `0.44` 降不下去，反把原生审美与自由规划压缩成保守白底排版；② 历史 `<think>` 回传进上下文后，直接诱导 `normal/maskrcnn`（`v3-step78`）与 `stress/fpn` 连续 **11–17 轮一字不差地复读同一句思考**；③ 正面价值是证实了 **0 未接地 URL**（从 12 降到 0）且 `subword` 可 7–8 轮快速交付。

![Pure-PDF V3 训练 Loss 曲线](assets/v3_training_loss.png)

| V3 正常模式对照图 | V3 断网压力模式对照图 |
| :---: | :---: |
| ![V3 Normal Eval](assets/v3_eval_normal.png) | ![V3 Stress Eval](assets/v3_eval_stress.png) |

---

## 七、后续破局路线（基于最优底座 `v2-step78-guard-think`）

综合全 8 轮实验，明确不再投入离线人工短思考 SFT，推荐直接围绕目前最强的 **`v2-step78-guard-think`** 推进：

1. **工具层零重训提效（短期最高性价比）**：
   - 原子 PDF 扫图注工具：1 步返回首页元数据 + 全篇 Figure 页码（消除 9 轮逐页翻 PDF）；
   - 渲染整页自动叠加轻量 `(x, y)` 像素刻度网格：看一眼整页即 1 步精准框裁（消除 5–7 轮盲调 `PIL`）；
   - 评测层 URL 接地检查：硬拦截未在论文或前序搜索结果中出现过的臆测 `web_fetch` 地址。
2. **原生思考 Rejection Sampling（RFT）+ Agentic RL（GRPO）**：通过真机运行采出模型原生高质量思考轨迹做 RFT，再接入 GRPO 惩罚空转/复读、奖励高美学少轮次交付，从根本上统一审美、纪律与推理。
