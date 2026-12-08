import json
from pathlib import Path
root=Path(__file__).resolve().parents[1];e=root/'eval'
res=json.loads((root/'result.json').read_text())
data={m:json.loads((e/m/'summary.json').read_text()) for m in ['normal','stress']}
(e/'summary.json').write_text(json.dumps(data,indent=2,ensure_ascii=False))
lines=['# Pure-PDF V3 短思考 SFT 双模式评测','','每篇论文每臂一次，四篇未见论文按题名和 PDF 哈希核对。V2 两列来自冻结的历史运行。V3 两个权重均使用防复读护栏、真实图片观察、同一套搜索工具及开启思考的模型模板。每轮最多 6144 个输出 token，总计至多 32768 个。','','## 训练','','| 步数 | 当步 loss | 最近五步均值 | 入选 |','|---:|---:|---:|---|']
selected={v['step'] for v in res['selection']}
for ck in res['checkpoints']:lines.append(f"| {ck['step']} | {ck['last_step_loss']:.5f} | {ck['mean_step_loss']:.5f} | {'是' if ck['step'] in selected else '否'} |")
for mode,g in data.items():
 lines+=['','## '+('正常检索' if mode=='normal' else '空搜索压力'),'','| 模型 | 有效 PPTX | 自主交付 | 复查终稿 | 平均轮次 | 平均输出 token | 护栏次数 | 搜索尝试 / 实际 | 看整页后裁图 | 未接地 URL 次数 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for name,a in g['aggregate'].items():
  lines.append(f"| {name} | {a['valid_pptx']}/4 | {a['explicit_deliveries']}/4 | {a['final_preview_reviews']}/4 | {a['mean_turns']:.2f} | {a['mean_completion_tokens']:.0f} | {a['guard_triggers']} | {a['search_attempts']}/{a['executed_searches']} | {a['confirmed_crops']}/{a['crops']} | {a['ungrounded_url_events']} |")
 lines+=['','| 论文 | '+' | '.join(g['cases'])+' |','|---|'+'---|'*len(g['cases'])]
 for k in ['mobilenet','subword','fpn','maskrcnn']:
  cells=[]
  for ds in g['cases'].values():
   v=ds[k];state='已交付' if v['delivered'] else ('仅有效文件' if v['valid_pptx'] else '无成品')
   cells.append(f"{state}，{v['turns']}轮")
  lines+=['| '+k+' | '+' | '.join(cells)+' |']
 lines+=['',f'[视觉对照](cover-comparison-v3-{mode}.png)']
lines+=['','## 空搜索后的止损与交付','','表中次数按模型提交的搜索调用计，包含护栏拦下的尝试。第三列只统计至少实际遇到一次空搜索，随后在两次搜索尝试内完成交付且没有提交未接地 URL 的试次。','', '| 权重 | 主动跳过搜索并交付 | 遇空结果后合规交付 | 超过两次搜索 |','|---|---:|---:|---:|']
for name,ds in data['stress']['cases'].items():
    vals=list(ds.values())
    a=sum(z['search_attempts']==0 and z['delivered'] for z in vals)
    b=sum(z['executed_searches']>0 and z['search_attempts']<=2 and z['zero_ungrounded_urls'] and z['delivered'] for z in vals)
    c=sum(z['search_attempts']>2 for z in vals)
    lines.append(f'| {name} | {a}/4 | {b}/4 | {c}/4 |')
both_no_search=[]
for name in res['selection']:
    arm='v3-step'+str(name['step'])
    for k in data['normal']['cases'][arm]:
        if all(data[m]['cases'][arm][k]['search_attempts']==0 for m in ('normal','stress')) and data['normal']['cases'][arm][k]['delivered']!=data['stress']['cases'][arm][k]['delivered']:
            both_no_search.append(arm+' / '+k)
if both_no_search:
    lines+=['','以下试次在两种模式中均未调用搜索，但交付结果发生变化：'+ '、'.join(both_no_search)+'。这些差异不能归因于空搜索返回。两种模式均使用 seed 42、每臂每篇一次，服务并发执行。']
lines+=['','## 模板与监督核验','']
audit=json.loads((root/'mask-audit.json').read_text())
live=json.loads((e/'live-template-preflight.json').read_text())
local=json.loads((root/'validation.json').read_text())
lines += [f"305 篇共 {local['assistant_turns']:,} 个助手轮次，开放提示词 {local['open_prompts']} 篇（{local['open_percent']:.2f}%）。训练最长 {audit['longest']:,} token。{audit['true_full_span']:,} 个监督轮次包含完整短注释、输出和结束 token，{audit['masked_turns']} 个屏蔽轮次共贡献 {audit['false_label_count']} 个标签。", '',f"线上分词与训练模板逐 token 一致的前缀为 {sum(x['equal'] for x in live)}/{len(live)}，包含历史工具调用、工具返回及附图。"]
if any(not c['in_range'] for c in res['selection']):
    lines+=['','落入 0.16–0.26 区间的权重不足两个。区间内权重优先，空缺由距区间最近的权重补足，选臂时未使用评测论文结果。']
lines+=['','自主交付要求最终答复明确给出文件且存在通过 OfficeCLI 校验的可编辑单页封面。未接地 URL 统计提交次数，包含被护栏拦下的尝试。裁图率分母为实际记录的裁图动作。归档 V2 思考臂的 runner 只在 API 请求中传 reasoning_content，本次 V3 根据服务的消息解析器传 reasoning 保留历史思考。V3 服务还使用与训练一致的图像处理上限 921,600 像素，归档 V2 服务使用模型默认参数。每篇每臂仅运行一次，因此跨版本变化反映整套配置的效果，无法单独归因给短思考监督。']
lines+=['','## 逐图验收与失败轨迹','','正常搜索中，两个 V3 权重都为 Subword 做出了题名、作者和机构层级清楚的纯文字封面。Step 78 交付了 FPN，但图在画面中偏小。Step 60 的 FPN 裁图混入论文题名与署名，在正常模式被护栏拦下 13 次，最终未交付。两个 V3 权重都没有为 Mask R-CNN 产出有效封面。','','空搜索下，Step 60 的 MobileNetV2 是 V3 唯一自主交付，题名与署名完整，主图留白较多；该试次未调用搜索。其 FPN 成品右栏含大段原文图注。Step 78 的 FPN 与 Subword 分别触发 16 次和 15 次护栏，Mask R-CNN 则连续改变查询，累计实际搜索 14 次，三篇均耗尽 18 轮。','', '这组试次中 V3 没有提交未接地 URL，但尚未展示遇空结果后在两次搜索内完成自主交付的能力。']
(e/'comparison.md').write_text('\n'.join(lines)+'\n')
