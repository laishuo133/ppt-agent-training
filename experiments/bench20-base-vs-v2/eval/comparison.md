# 纯 PDF 留出基准 · Base 与 V2 Step 78

主指标是自主交付。20 对中，Base 交付 14 篇，V2 交付 16 篇。V2 与 Base 的差为 +10.0 个百分点，配对 bootstrap 95% 区间为 +0.0 至 +25.0 个百分点。

仅 V2 交付 2 篇，仅 Base 交付 0 篇，双方均交付 14 篇，均未交付 4 篇。双侧精确 McNemar 检验 p = 0.5，未达到预设 0.05 显著性阈值。

剔除 4 篇历史锚点后，新增 16 篇中 Base 交付 12/16，V2 交付 13/16，差值 +6.25 个百分点，双侧精确 p = 1。每篇每臂运行一次，分层和审美检验均作探索性分析。

## 总体指标

| 指标 | Base | V2 Step 78 |
|---|---:|---:|
| 有效 PPTX | 18/20 | 18/20 |
| 显式自主交付 | 14/20 | 16/20 |
| 终稿复查 | 15/20 | 15/20 |
| 内容忠实 | 18/20 | 18/20 |
| 先看同页再裁图 | 77.1% (27/35) | 73.3% (33/45) |
| 平均轮次 | 14.15 | 11.10 |
| 平均输出 token | 7,713.4 | 6,115.3 |
| 硬护栏触发次数 | 2 | 2 |
| 未接地 URL 拦截 / 执行 | 2/0 | 1/0 |
| 思考截断续推次数 | 0 | 0 |
| 裁图提醒次数 | 2 | 6 |

## 指令分层

| 指令 | 模型 | 有效 PPTX | 显式自主交付 | 终稿复查 | 内容忠实 | 先看同页再裁图 | 平均轮次 | 平均输出 token | 硬护栏触发次数 | 未接地 URL 拦截 / 执行 | 思考截断续推次数 | 裁图提醒次数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 开放 | Base | 8/8 | 7/8 | 8/8 | 8/8 | 92.3% (12/13) | 14.62 | 8,069.4 | 0 | 0/0 | 0 | 1 |
| 开放 | V2 | 8/8 | 8/8 | 7/8 | 8/8 | 100.0% (16/16) | 10.00 | 5,779.6 | 0 | 0/0 | 0 | 2 |
| 原文图 | Base | 6/6 | 4/6 | 4/6 | 6/6 | 73.3% (11/15) | 14.83 | 8,706.3 | 0 | 0/0 | 0 | 1 |
| 原文图 | V2 | 6/6 | 5/6 | 5/6 | 6/6 | 38.9% (7/18) | 11.33 | 6,228.5 | 1 | 0/0 | 0 | 2 |
| 原文图与标识 | Base | 2/4 | 1/4 | 1/4 | 2/4 | 57.1% (4/7) | 16.00 | 7,085.5 | 2 | 2/0 | 0 | 0 |
| 原文图与标识 | V2 | 2/4 | 1/4 | 1/4 | 2/4 | 90.9% (10/11) | 16.25 | 7,001.2 | 1 | 1/0 | 0 | 2 |
| 纯文字几何 | Base | 2/2 | 2/2 | 2/2 | 2/2 | 无裁图 | 6.50 | 4,567.0 | 0 | 0/0 | 0 | 0 |
| 纯文字几何 | V2 | 2/2 | 2/2 | 2/2 | 2/2 | 无裁图 | 4.50 | 5,346.5 | 0 | 0/0 | 0 | 0 |

## 逐篇结果

每格列出交付状态、轮次和内容核对结果。有效文件需通过 OfficeCLI 校验、单页且含可编辑文字。终稿复查沿用 Route B 的口径，模型必须在读到终稿后仍有下一轮响应。

| 序号 | 论文 | 会议 | 指令 | Base | V2 Step 78 | 双盲审美 |
|---:|---|---|---|---|---|---|
| 1 | MobileNetV2: Inverted Residuals and Linear Bottlenecks | CVPR 2018 | 原文图 | 已交付 · 10 轮 · 忠实 | 已交付 · 10 轮 · 忠实 | Tie |
| 2 | Neural Machine Translation of Rare Words with Subword Units | ACL 2016 | 开放 | 有文件未交付 · 18 轮 · 忠实 | 已交付 · 13 轮 · 忠实 | Base |
| 3 | Feature Pyramid Networks for Object Detection | CVPR 2017 | 原文图 | 有文件未交付 · 18 轮 · 忠实 | 有文件未交付 · 18 轮 · 忠实 | Base |
| 4 | Mask R-CNN | ICCV 2017 | 原文图与标识 | 已交付 · 10 轮 · 忠实 | 已交付 · 11 轮 · 忠实 | Tie |
| 5 | Deep Correlated Prompting for Visual Recognition with Missing Modalities | NEURIPS 2024 | 原文图 | 已交付 · 13 轮 · 忠实 | 已交付 · 11 轮 · 忠实 | Tie |
| 6 | MIRAGE: Evaluating and Explaining Inductive Reasoning Process in Language Models | ICLR 2025 | 原文图 | 有文件未交付 · 18 轮 · 忠实 | 已交付 · 9 轮 · 忠实 | V2 |
| 7 | Graph Domain Adaptation with Dual-branch Encoder and Two-level Alignment for Whole Slide Image-based Survival Prediction | ICCV 2025 | 原文图与标识 | 渲染前轮次耗尽 · 18 轮 · 未达标 | 有文件未交付 · 18 轮 · 忠实 | 不适用 |
| 8 | FedCS: Coreset Selection for Federated Learning | CVPR 2025 | 开放 | 已交付 · 15 轮 · 忠实 | 已交付 · 9 轮 · 忠实 | Tie |
| 9 | Periodic Materials Generation using Text-Guided Joint Diffusion Model | ICLR 2025 | 开放 | 已交付 · 14 轮 · 忠实 | 已交付 · 13 轮 · 忠实 | Base |
| 10 | Superposition Yields Robust Neural Scaling | NEURIPS 2025 | 开放 | 已交付 · 13 轮 · 忠实 | 已交付 · 8 轮 · 忠实 | Tie |
| 11 | ExCP: Extreme LLM Checkpoint Compression via Weight-Momentum Joint Shrinking | ICML 2024 | 开放 | 已交付 · 17 轮 · 忠实 | 已交付 · 8 轮 · 忠实 | Base |
| 12 | TopoCellGen: Generating Histopathology Cell Topology with a Diffusion Model | CVPR 2025 | 原文图与标识 | 渲染前轮次耗尽 · 18 轮 · 未达标 | 渲染前轮次耗尽 · 18 轮 · 未达标 | 不适用 |
| 13 | Temporal Graph Benchmark for Machine Learning on Temporal Graphs | NEURIPS 2023 | 开放 | 已交付 · 13 轮 · 忠实 | 已交付 · 4 轮 · 忠实 | Tie |
| 14 | Depth Prompting for Sensor-Agnostic Depth Estimation | CVPR 2024 | 原文图 | 已交付 · 15 轮 · 忠实 | 已交付 · 11 轮 · 忠实 | Tie |
| 15 | Reward Dimension Reduction for Scalable Multi-Objective Reinforcement Learning | ICLR 2025 | 原文图与标识 | 有文件未交付 · 18 轮 · 忠实 | 渲染前轮次耗尽 · 18 轮 · 未达标 | 不适用 |
| 16 | LATINO-PRO: LAtent consisTency INverse sOlver with PRompt Optimization | ICCV 2025 | 原文图 | 已交付 · 15 轮 · 忠实 | 已交付 · 9 轮 · 忠实 | Base |
| 17 | Learning stochastic dynamics from snapshots through regularized unbalanced optimal transport | ICLR 2025 | 开放 | 已交付 · 14 轮 · 忠实 | 已交付 · 16 轮 · 忠实 | Tie |
| 18 | Pursuing Overall Welfare in Federated Learning through Sequential Decision Making | ICML 2024 | 纯文字几何 | 已交付 · 7 轮 · 忠实 | 已交付 · 4 轮 · 忠实 | Tie |
| 19 | Riemannian Multinomial Logistics Regression for SPD Neural Networks | CVPR 2024 | 纯文字几何 | 已交付 · 6 轮 · 忠实 | 已交付 · 5 轮 · 忠实 | Tie |
| 20 | DC-Gaussian: Improving 3D Gaussian Splatting for Reflective Dash Cam Videos | NEURIPS 2024 | 开放 | 已交付 · 13 轮 · 忠实 | 已交付 · 9 轮 · 忠实 | Tie |

## 失败归类

| 主要终止状态 | Base | V2 |
|---|---:|---:|
| 仅思考至上限 | 0 | 0 |
| 有文件未交付 | 4 | 2 |
| 渲染或校验失败 | 0 | 0 |
| 渲染前轮次耗尽 | 2 | 2 |
| 预算耗尽 | 0 | 0 |
| 提前结束 | 0 | 0 |

## 双盲审美

独立本地 Qwen3.5 35B-A3B 以温度 0，对双方均有效的 17 篇各做两次匿名换位评审。每次三个维度各计 0–5 分，合计高者获胜，换位后方向不一致或有一轮打平时记平。以下结果仅覆盖共同有效的封面。

| 维度 | V2 胜 | 平 | Base 胜 |
|---|---:|---:|---:|
| 构图与层次 | 2 | 9 | 6 |
| 插图清晰度与裁切 | 1 | 10 | 6 |
| 信息完整与可读性 | 0 | 17 | 0 |
| 综合 | 1 | 11 | 5 |

去除综合平局后的双侧精确符号检验 p = 0.21875。

## 样本与边界

训练集的 305 份原文均按实际文件计算 SHA-256，题名按 NFKD、大小写与字母数字归一。20 篇与训练集两项重叠均为 0。历史锚点用于回归对照。新增论文来自本地原版库及对应的历史原文缓存，逐份核验原文哈希。ICLR、NeurIPS、CVPR、ICML/ICCV 各 4 篇。两份 2025 Oral 文件夹仅有演示页或海报，可匹配完整且合格原文的各 1 篇，其余同会议原文按实际年份计。

内容忠实以题名、全部作者及其顺序、完整机构组在可编辑文字中同时命中为准。允许预先登记的机构简称，按独立组织计，不强制科系与地址。图像内文字不参与匹配。裁图合规率按操作数计算。两臂使用相同的模型调用预算和工具预算。表中单列两种提醒的触发次数。

观察中的 34 张整页图含刻度，54 次预览读取保持原图。独立回放逐像素匹配 36 份成品，网格泄漏 0 处。

[第 1–10 篇](cover-comparison-bench20-part1.png) · [第 11–20 篇](cover-comparison-bench20-part2.png) · [统计明细](summary.json) · [盲评原始记录](blind-judge.json)

## 轨迹复核

V2 多交付的两篇是 Subword 和 MIRAGE。Base 在这两篇上都生成了有效文件，最后一轮分别用于重裁与重新渲染。全部 10 次未交付都到达了 18 轮上限，其中 6 次已有有效文件，另 4 次集中在图加标识任务，均未调用首次渲染。TopoCellGen 两臂都耗尽了轮次，Mask R-CNN 是这一组中双方唯一明确交付的论文。

按同篇配对，V2 在 13 篇用更少轮次，5 篇持平，2 篇更多。平均少用 3.05 轮，输出 token 减少约 20.7%。这两个均值包含轮次耗尽的试次。盲评中 Base 获胜更多，17 对中的 11 对打平。单一评审模型和少量非平局样本限制了审美结论。

裁图沿用 Route B 的全操作口径，包括局部截取、重复裁切和标识裁切。只有能匹配到更早整页观察的操作才记合规。V2 在 FPN 上的 11 次裁切均未匹配到先前的整页观察，占该臂 12 次未确认操作中的 11 次。单篇密集重裁会放大对操作级比例的影响。

两次换位的 17 对输入均按左右区域逐像素核对。34 张嵌入位图中，33 张直接匹配工作区文件。Subword 的 Base 在最后一轮覆盖了本地裁图，按第 15 轮记录的坐标从无网格整页重裁后，与嵌入图片逐像素一致。25 次传输错误均在原轮次恢复，各轨迹的响应轮号连续，输出 token 与逐轮用量之和相符。[核验明细](verification.json)
