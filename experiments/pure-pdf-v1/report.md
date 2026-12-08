# Qwen3.8-27B 纯 PDF V1 诊断

作业 8094 在 gpu1 的两张 NVIDIA A40 上完成。训练集取自 337a254f，265 篇与四篇评测论文的标准化题名和 PDF SHA-256 均无重叠。与训练集逐字一致的系统提示和六个工具可在[评测协议](eval/contract.json)核对。

## 训练

| Epoch | 步数 | 平均 step loss | 末步 loss | grad_norm 范围 | 集群 checkpoint |
|---|---:|---:|---:|---|---|
| 1 | 34 | 0.35692 | 0.14027 | 0.1709–0.5284 | `/home/lss/ppt-sft-pure-pdf-v1/run-nf4-lr5e5/checkpoint-34` |
| 2 | 68 | 0.14463 | 0.06713 | 0.2001–0.5048 | `/home/lss/ppt-sft-pure-pdf-v1/run-nf4-lr5e5/checkpoint-68` |
| 3 | 102 | 0.10895 | 0.04753 | 0.1999–0.5953 | `/home/lss/ppt-sft-pure-pdf-v1/run-nf4-lr5e5/checkpoint-102` |

三轮实际取样均为 265 篇。每轮最后一个不整齐的双卡批次使用一个零损失占位，不重复论文。Epoch 2 平均 loss 低于 0.15，依照预定规则选择 Epoch 1、Epoch 2 与 Base 共同评测。

[逐步训练曲线](training-loss.png) · [完整 loss 和 grad_norm](result.json) · [训练日志](train.log)

## 逐次评测

有效交付要求任务产出可编辑的一页 PPTX、OfficeCLI 校验通过、预览有效并有模型交付发言。复查要求实际把与最终预览哈希相符的图像送回模型，并有后续助手轮次。

| 论文 | 模型 | 轮次 | 交付 / 终稿复查 | 轨迹与观察 |
|---|---|---:|---|---|
| MobileNetV2 | base | 18 | 未交付 | 连续保存和缩放裁图，未调用渲染。 [轨迹](eval/mobilenet/base/trajectory.jsonl) |
| MobileNetV2 | pure-pdf-ep1 | 18 | 未交付 | 未接地的论文 URL 返回 404，此后反复搜索。 [轨迹](eval/mobilenet/pure-pdf-ep1/trajectory.jsonl) |
| MobileNetV2 | pure-pdf-ep2 | 18 | 未交付 | 17 次搜索，未进入排版。 [轨迹](eval/mobilenet/pure-pdf-ep2/trajectory.jsonl) |
| Subword Units | base | 18 | 未交付 | 反复裁题名和摘要区域，未调用渲染。 [轨迹](eval/subword/base/trajectory.jsonl) |
| Subword Units | pure-pdf-ep1 | 15 | 通过 / 已复查 | 开放指令下自主保留完整题名、按序作者和机构，并放入 ACL 标识。首次下载出错后完成交付。部分抓取 URL 无前序结果支持。标识原图宽高比为 720/488，画框为 104/44，横向约放宽 60%。 [轨迹](eval/subword/pure-pdf-ep1/trajectory.jsonl) · [预览](eval/subword/pure-pdf-ep1/cover_preview.png) · [PPTX](eval/subword/pure-pdf-ep1/cover.pptx) |
| Subword Units | pure-pdf-ep2 | 18 | 未交付 | 17 次搜索，未进入排版。 [轨迹](eval/subword/pure-pdf-ep2/trajectory.jsonl) |
| Feature Pyramid Networks | base | 18 | 未交付 | 看过局部图后多次调整裁框，未交付幻灯片。 [轨迹](eval/fpn/base/trajectory.jsonl) |
| Feature Pyramid Networks | pure-pdf-ep1 | 18 | 未交付 | 修正页图文件名错误后继续逐页渲染，未进入排版。 [轨迹](eval/fpn/pure-pdf-ep1/trajectory.jsonl) |
| Feature Pyramid Networks | pure-pdf-ep2 | 10 | 通过 / 已复查 | 全篇扫图注、渲染并查看第 1 页后裁出四联方法图。完整保留题名、六位作者和两家机构；题名中的 “for” 单独占一行。 [轨迹](eval/fpn/pure-pdf-ep2/trajectory.jsonl) · [预览](eval/fpn/pure-pdf-ep2/cover_preview.png) · [PPTX](eval/fpn/pure-pdf-ep2/cover.pptx) |
| Mask R-CNN | base | 18 | 未交付 | 反复查看和调整局部图，未交付幻灯片。 [轨迹](eval/maskrcnn/base/trajectory.jsonl) |
| Mask R-CNN | pure-pdf-ep1 | 18 | 未交付 | 搜索标识并尝试获取论文图；调用了 PyMuPDF 不存在的方法，后续操作未形成封面。 [轨迹](eval/maskrcnn/pure-pdf-ep1/trajectory.jsonl) |
| Mask R-CNN | pure-pdf-ep2 | 18 | 未交付 | 完成全篇扫图注、整页观察和裁图，随后反复搜索标识，未渲染。 [轨迹](eval/maskrcnn/pure-pdf-ep2/trajectory.jsonl) |

## 结果解读

12 次试验有 2 次完成有效交付且复查终稿，另外 10 次都用完 18 轮，未生成可交付预览。两次成功均为首次 render_slide 通过。未观察到对封面执行 patch_commands。Base 在 FPN 和 Mask R-CNN 上分别有 5 次、6 次经像素核实的看图重裁，但没有完成排版。

公网搜索由本地运行器调用。部分结果与查询无关，部分带 site: 的搜索混入站外结果；这影响论文页和标识的发现。URL 核验分别记录未出现在前序搜索或抓取结果里的请求地址，以及搜索时直接输入的新 URL。工具调用后来成功与任务最终交付在明细中分别记录。

三臂单次固定种子评测共用一台 BF16、TP=2 的 vLLM 服务。Epoch 1 和 Epoch 2 都只交付了 1/4，且成功论文不同；这四篇的结果不足以选出稳定优胜的 checkpoint。

[高清对比图](eval/cover-comparison-pure-pdf.png) · [逐臂逐篇指标](eval/summary.json) · [评测服务模型清单](eval/server-models.json)
