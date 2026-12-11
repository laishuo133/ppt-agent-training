from pathlib import Path
import json,hashlib,re,statistics
from PIL import Image
E=Path(__file__).resolve().parents[1]/'eval'
def read(n):return json.loads((E/(n+'.json')).read_text())
def save(n,x):
 f=E/(n+'.json');t=f.with_suffix('.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');t.replace(f)
s=read('summary'); audit=read('pair-audit');r=read('result');p=read('protocol')['cases'];b=read('partB')['cases'];c=read('partC')['cases'];j=read('blind-judge')['comparisons']
release=read('resource-release');v='v4-slide1';arms=['base','v2-step78',v]
assert release['queue_empty'] and release['tunnel_closed'] and release['job_released'] and s['partA']['gate']['passed']
assert s['verification']['all_products_replayed'] and not any(s['verification'][k] for k in ['unmatched_rasters','grid_leaks','ungrounded_executions'])
assert all(y['replay_pixel_match'] for rows in c.values() for x in rows.values() for y in x['pages'])
assert read('model-smoke')['strict_render_valid'] and len(r['training_steps'])==102
assert r['real_papers_consumed_per_epoch']==[405,405]
ck=next(x for x in r['checkpoints'] if x['step']==80)
assert ck['sha256']=='34cd455dea39a1ca92a484bbf6e8f5c864cecfc68ab43433229c82d2ea49c9a9'
release['training_attempts']=[dict(id=8217,gpus=4,outcome='GPU 3 had 38561 MiB in use at preflight. Released before training.'),dict(id=8218,gpus=2,outcome='OOM after step 75. Superseded by a fresh four-GPU start.'),dict(id=8222,gpus=4,outcome='102 steps completed. Fresh start, long-sequence activation offload.')]
release['recheck']=dict(at='2026-12-11 15:49:51 +0800',slurm_user_jobs=[],listeners_19041_19042=[],checkpoint_80_sha256=ck['sha256'])
save('resource-release',release)
s.update(preflight={k:v1 for k,v1 in read('preflight').items() if k!='ordered_ids'},length_audit={k:v1 for k,v1 in read('length-audit').items() if k!='samples'},resource_release=release,pair_audit=audit,strict_render_valid=True)
s['training'].update(hyperparameters=r['hyperparameters'],steps=len(r['training_steps']),real_papers_consumed_per_epoch=r['real_papers_consumed_per_epoch'],checkpoint_path=ck['path'],activation_offload='At 20000+ tokens, up to 32 alternating saved tensors were moved to CPU in original precision.')
s['interpretation']={'single_slide':'首渲错误更少，平均轮次和输出 token 更少。交付率 80%，未超越 Base 和 V2。','visual':'两组均无显著优势。40 对中 25 对换位分歧计平。','deck':'V4 三篇均未成稿。同合同 V2 两篇成稿，均未显式交付。','decision':'保留 V2 作为默认对照，V4 暂不替换。'}
s['failure_groups']={'v4_missing_filename_after_present':['paper280','paper107'],'v4_crop_loop':['paper213','paper333'],'v4_deck_turn_limit':['mobilenet','paper370'],'v4_deck_context_limit':['fpn']}
s['same_contract_gate']={}
for arm in arms:
 rows=[b[k][arm] for k in s['partA']['cases']]
 s['same_contract_gate'][arm]={k:sum(x[k] for x in rows) for k in ['valid_pptx','delivered','reviewed','faithful','first_render_error']}
 s['same_contract_gate'][arm].update(turns=statistics.mean(x['turns'] for x in rows),tokens=statistics.mean(x['completion_tokens'] for x in rows))
save('summary',s)
md=[];add=md.append
add('''# V4-Slide1 与 Base、V2 Step 78 的冻结合同对照

**建议保留 V2 Step 78。** V4 在 20 篇上首渲全部成功，平均输出比 Base 少 34.4%，比 V2 少 26.1%。但最终明确交付 16 篇，分别少 2 篇和 3 篇。换位盲评没有显示审美优势，三篇多页任务均未达到 5 页。

[单页前十篇](cover-comparison-v4-part1.png) · [单页后十篇](cover-comparison-v4-part2.png) · [多页对照](deck-comparison-v4.png) · [逐次记录](summary.json) · [预设判据](analysis-plan.json)

## 实验范围与判定

三个模型都使用同一份 v1-frozen 38 工具合同、同一批 PDF 和相同指令，工作区初始仅有 paper.pdf。vLLM 使用 BF16、TP=2、原生思考、温度 0.2 和种子 42。单页上限 24 轮，多页上限 42 轮。两台服务副本均通过[严格渲染冒烟](model-smoke.json)。每个条件每篇运行一次，网络中断仅续传未完成的请求。

**有效文件**要求文件可打开并通过校验。**显式交付**另要求最终回复明确给出目标文件名。**复查**要求实际读取与最终版本对应的预览。**内容忠实**按可编辑文字中的完整标题、全序作者和机构组核对。均值包括未交付试次。审美以全部有效预览配对，包含已生成但未显式交付的文件。

历史严格版的 render_slide 与 patch_commands 定义和冻结合同有差异，因此在当前合同下重跑了全部 20 篇 Base 和 V2，以及 3 篇 V2 多页任务。历史成绩单列。V4 同时改变了训练样本、上采样比例和训练工具合同，单凭本次比较无法将差异归因到新增的 50 篇。

## A · 五篇门禁通过

MobileNetV2、Subword Units、FPN、Mask R-CNN、TopoCellGen 共五篇。V4 有效 5/5、交付 5/5、首渲报错 0/5，达到预设的 5、至少 4、至多 1 篇三项要求。五次原始轨迹直接纳入 B。

| 模型与合同 | 有效 | 交付 | 复查 | 内容忠实 | 首渲报错 | 平均轮次 | 平均输出 token |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base 历史 | 5 | 5 | 5 | 5 | 1 | 17.60 | 9,305 |
| V2 历史 | 5 | 4 | 5 | 5 | 0 | 16.80 | 6,775 |''')
for a,label in zip(arms,['Base','V2','V4']):
 d=s['same_contract_gate'][a];add(f"| {label} 冻结版 | {d['valid_pptx']} | {d['delivered']} | {d['reviewed']} | {d['faithful']} | {d['first_render_error']} | {d['turns']:.2f} | {d['tokens']:,.0f} |")
add('''
[历史五篇与 V4 拼图](cover-comparison-v4-partA.png) · [门禁记录](partA.json)

## B · 二十篇单页留出集

| 模型 | 有效 | 交付 | 复查 | 内容忠实 | 首渲报错 | 平均轮次 | 平均输出 token |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 20/20 | 18/20 | 20/20 | 19/20 | 3/20 | 15.60 | 8,647 |
| V2 Step 78 | 20/20 | 19/20 | 19/20 | 19/20 | 1/20 | 14.15 | 7,686 |
| V4 Slide 1 | 20/20 | 16/20 | 20/20 | 19/20 | 0/20 | 11.80 | 5,676 |

### 交付与视觉分布

| 模型 | 开放 | 原文图 | 原文图与标识 | 纯文字 | 深底 / 浅底 | 全集透明官方标 | 标识任务中嵌标 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 8/8 | 5/6 | 3/4 | 2/2 | 0 / 20 | 1/20 | 1/4 |
| V2 | 8/8 | 5/6 | 4/4 | 2/2 | 0 / 20 | 5/20 | 3/4 |
| V4 | 7/8 | 4/6 | 3/4 | 2/2 | 3 / 17 | 1/20 | 1/4 |

深浅按幻灯片背景色统计，局部深色面板不计。透明官方标按 fetch-asset 记录、官方域名、透明通道和 PPTX 嵌入文件哈希交叉核对，限此路径可验证的标识。V4 仅在 paper211 嵌入 ICCV 透明标。标识任务允许文字降级，嵌标和显式交付分开统计。[来源与哈希](pair-audit.json)

### 配对检验

以论文配对的双侧精确 McNemar 检验为主。交付率差取 V4 减对照，95% 区间由 20,000 次配对自助抽样估计，种子 42，供描述性参考。

| 对照 | 仅 V4 交付 | 仅对照交付 | 交付率差 | 95% 区间 | 双侧 p |
|---|---:|---:|---:|---:|---:|
| Base | 1 | 3 | −10 个百分点 | −30 至 +10 | 0.625 |
| V2 | 1 | 4 | −15 个百分点 | −35 至 +5 | 0.375 |

排除 4 篇历史锚点后，V4 交付 12/16，Base 15/16，V2 16/16。没有统计证据表明 V4 优于两组对照。样本量有限，差异未达显著也不能解释为等效。

### 换位双盲审美

独立本地 Qwen3.5 35B-A3B（Q4_K_M，温度 0）只看匿名 A/B 比较图、用户要求与论文事实。每对做两次独立评审，第二次左右换位。三维得分相加判定单次总胜负，两次都偏好同一模型才记胜，否则归平。下表均从 V4 视角列胜 / 平 / 负。

| 对照 | 构图与层次 | 插图或排版 | 信息与可读性 | 综合 | 换位分歧 | 综合双侧 p |
|---|---:|---:|---:|---:|---:|---:|
| Base | 3 / 13 / 4 | 2 / 13 / 5 | 2 / 16 / 2 | 3 / 12 / 5 | 12/20 | 0.7266 |
| V2 | 2 / 12 / 6 | 0 / 17 / 3 | 0 / 20 / 0 | 2 / 13 / 5 | 13/20 | 0.4531 |

**25 个综合平局全部来自换位分歧。** 80 次单独判定中，左侧胜 20 次，右侧胜 43 次，另有 17 次同分。单一评委对位置敏感，两组符号检验排除平局后分别只剩 8 对、7 对。已从最终预览重建全部 80 张评审输入并核对哈希、原始评分和换位顺序。

[评分与依据](blind-judge.json) · [换位核验](pair-audit.json) · [匿名输入与评分原件](judge-raw/)

### 逐篇结果

单元格为交付状态、轮次和输出 token，点击打开对应 PPTX。最后两列是 V4 的换位综合判定。

| 论文 | 指令 | Base | V2 | V4 | 对 Base | 对 V2 |
|---|---|---|---|---|---|---|''')
for k,x in p.items():
 def link(a):
  d=b[k][a];status='交付' if d['delivered'] else '仅成件'
  return f"[{status} · {d['turns']} · {d['completion_tokens']:,}](normal/{k}/{a}/cover.pptx)"
 def verdict(a):
  z=j[a]['pairs'][k]['votes']['overall']['verdict'];return '胜' if z==v else '平' if z=='Tie' else '负'
 add('| '+' | '.join([k,dict(figure='原图',logo='图与标',open='开放',text='纯文字')[x['kind']],*map(link,arms),*map(verdict,arms[:2])])+' |')
add('''
### 失败取证

- V4 的 [paper280](normal/paper280/v4-slide1/trajectory.jsonl) 与 [paper107](normal/paper107/v4-slide1/trajectory.jsonl) 已调用 present，末轮未写出 cover.pptx。两份文件均有效，按严格交付判据扣分。
- V4 的 [paper213](normal/paper213/v4-slide1/trajectory.jsonl) 与 [paper333](normal/paper333/v4-slide1/trajectory.jsonl) 各记录 18 次裁图，耗尽 24 轮。两篇都已生成且复查了有效封面。
- Base 的 FPN 触及单轮思考长度限制，paper333 展示文件后末轮未写文件名。V2 的 FPN 用完 24 轮。
- Base 的 paper370 未在可编辑文字中检出 Massachusetts General Hospital。V2 与 V4 的 paper112 均未检出 AI for Science Institute。其余标题、全序作者与机构组通过预设核对。

## C · 多页回归

要求 5–6 页，成稿和最终明确交付分开判定。历史 V2 记录 3/3 成稿、2/3 交付，共 18 页。冻结版两臂均未复查整套总览。

| 模型 | 成稿 | 交付 | 已有页数 | 逐页终稿复查 | 终稿几何告警/页 | 成功请求上下文峰值 |
|---|---:|---:|---:|---:|---:|---:|
| V2 历史 | 3/3 | 2/3 | 18 | — | 0 | 62,739 |
| V2 冻结版 | 2/3 | 0/3 | 10 | 8/10 | 0 | 58,921 |
| V4 冻结版 | 0/3 | 0/3 | 10 | 6/10 | 0 | 65,437 |

| 论文 | V2 页数 / 轮次 | V4 页数 / 轮次 | V4 停止原因 |
|---|---:|---:|---|
| MobileNetV2 | [5 / 42](decks/mobilenet/v2-step78/deck.pptx) | [4 / 42](decks/mobilenet/v4-slide1/deck.pptx) | 多次修补已有页面，用完 42 轮 |
| FPN | [5 / 42](decks/fpn/v2-step78/deck.pptx) | [4 / 40](decks/fpn/v4-slide1/deck.pptx) | 多次尝试第 4 页，第 41 次请求达 65,970 token，超过 65,536 上限 |
| TopoCellGen | [0 / 19](decks/paper370/v2-step78/trajectory.jsonl) | [2 / 42](decks/paper370/v4-slide1/deck.pptx) | 反复修补前两页，用完 42 轮 |

冻结版 V2 的 TopoCellGen 在第一次渲染前触及思考长度限制。两臂虽然各生成 10 页，达到篇幅要求的论文分别有 2 篇和 0 篇。三篇样本不足以估计稳定退化幅度，但这次结果不支持多页能力零回退。

[逐页拼图](deck-comparison-v4.png) · [多页逐次记录](partC.json)

## 训练与资源

355 篇通过冻结合同校验，383 次渲染、85 次修补参数通过，754 个图片引用全部存在。与 bench20 的 PDF 哈希和规范化标题重叠均为零。305 条底座各一次，50 条精品各两次，种子 42。每个 epoch 实际消费 405 条、959 个图片引用，另有 3 个零损失占位用于对齐 DDP。qwen3_8 模板实测 P95 为 21,304，P99 为 22,214，最大 24,500，训练上限 24,576，截断 0 条。

使用 ms-swift 4.6.1、NF4 QLoRA、BF16、LoRA 秩 16、alpha 32、496 个线性层，冻结 ViT 与对齐器。训练关闭思考，启用 Liger 和非重入梯度检查点。4 卡 × 每卡 1 条 × 累积 2 次，有效批量 8。余弦学习率，峰值 3e-5，预热 5%。两个 epoch 共 102 步，分轮均值 0.3886 和 0.2239。

| 步数 | 当步 loss | 近 5 步均值 |
|---:|---:|---:|''')
for x in r['checkpoints']:add(f"| {x['step']} | {x['last_step_loss']:.5f} | {x['mean_step_loss']:.5f} |")
add('''
评测前按近五步均值优先落在 0.18–0.25、再接近中点 0.215 选定 **step 80**。适配器保存在集群 `/home/lss/qwen38-v4-slide1/run-nf4-lr3e5/checkpoint-80`，回收作业后再次核对 SHA-256 一致。

- 8217 分到 4 张 A40，预检发现第 3 号卡已占 38,561 MiB，未开始训练即释放。
- 8218 回退至 2 卡，完成 75 步后在最长样本反向传播时显存不足。此轮权重未用于评测。
- 8222 重新从基座开始，4 卡完整训练。长度达到 20,000 时将部分激活按原精度暂存至 CPU，未截断样本。各卡峰值分别为 42,105、42,765、42,219、42,353 MiB。
- 8223 与 8224 各占 2 卡，分别运行一个 TP=2 副本。全部实验作业已结束，复核用户队列为空，19041 和 19042 端口均无监听。

[数据预检](preflight.json) · [长度体检](length-audit.json) · [训练曲线](training-loss.png) · [逐步损失与梯度](result.json) · [显存 CSV](../logs/gpu-nf4-lr3e5.csv) · [资源回收](resource-release.json)

## 成品校验

60/60 个单页和全部 20/20 个已生成多页页面均通过独立 OfficeCLI 逐像素回放。未生成的页不计入回放分母。79 个嵌入图像均匹配无网格来源，网格泄漏 0，未接地 URL 被拦截 20 次，违规执行 0 次。终稿几何告警 0，过程渲染错误仍计入首渲和逐次记录。

[回放与 URL 核验](verification.json) · [网格审计](grid-audit.json) · [汇总数据](summary.json)''')
body='\n'.join(md)+'\n'
for path in re.findall(r'\]\(([^)]+)\)',body):assert (E/path).exists(),path
for name in E.glob('*.png'):
 with Image.open(name) as im:im.verify()
(E/'comparison.md').write_text(body)
print(s['same_contract_gate']);print('Verified report',len(body),'characters')
