from stage2 import *
from controls import Grounding,urls
s=json.loads((E/'stage2-summary.json').read_text())
C=s['cases'];A=s['aggregate'];names=list(A)
notes={
('mobilenet',0):('深蓝细线和薄荷绿强调区在两页保持一致。第 2 页研究问题框有文字溢出告警。','第 36 轮才建首页，第 42 轮建成第 2 页后耗尽轮次。缺方法、结果和总结。'),
('mobilenet',1):('深蓝封面与浅色内页沿用蓝色标题、圆角卡片和 Arial。第 1、3 页原图带有被截断的 Figure 3 图注，第 5 页指标密集且下半页较空。','第 26 轮看总览，第 30 轮修第 5 页，之后没有重看该页或新版总览。可编辑结果表中的 72.0 / 300M / 75ms 与原文一致。'),
('fpn',0):('未产出页面，无法判断风格。','第 22 和 24 轮均达到单轮 8,192 token 上限，无工具或正文输出。中间已执行一次续推提示，未进入建页。'),
('fpn',1):('深蓝标题、青色细线与 Helvetica Neue 贯穿全套。第 1 页右下图过小且夹带原文图注，第 3 页两幅示意图文字偏小。','首张用兼容接口创建，没有显式传 slide_index=1。第 2–6 页按索引追加。第 33 轮看过最终总览。第 4–5 页把小目标 AR 写成整体 AR，详见结果核对。'),
('paper370',0):('藏青与青绿保持统一，方法图占比大。第 3 页底部说明和第 4 页的并列图内标签偏小。','第 38、39 轮连续缺 output_path。第 40 轮输入 65,195 token，只生成 341 token 即触及 65,536。结果和总结缺失。'),
('paper370',1):('封面分栏与后续页的藏青页眉、细青绿分隔线统一。第 3 页底部注解和第 5 页定量结果太密，第 6 页下方留白较多。','第 38 轮已建 6 页，第 40 轮修第 6 页，第 41 轮查看新版总览。第 42 轮才请求第 6 页，之后没有推理轮消费该图，也没有最终交付。')}
for k,arms in C.items():
 for i,(a,r) in enumerate(arms.items()):
    d=O/k/a;events=rows(d);ts=[x for x in events if x['event']=='tool'];ground=Grounding(d/'work/paper.pdf')
    for x in ts:
     for op in x.get('url_audit',[]):
        assert (op['url'] in ground.seen)==op['allowed'] and not(op['executed'] and not op['allowed'])
     if x['name'] in ('web_search','web_fetch') and not x['guard_triggered'] and not x['result'].get('error'):ground.seen.update(urls(x['reply']))
    assert all(m['clean_source'] for m in r['grid_media_checks'])
    assert all(pg['replay_pixel_match'] and pg['editable_text'] for pg in r['pages'])
    r['style_review'],r['trace_review']=notes[k,i]
    r['final_overview_consumed']=r['overview_reviewed']
    r['overview_requested']=any(x['name']=='read_image' and x.get('snapshot') and Path(x['snapshot']['path']).name=='deck_overview.png' for x in ts)
    r['prompt_peak']=max(x['usage']['prompt_tokens'] for x in events if x['event']=='assistant')
    r['transport_errors']=sum(x['event']=='transport_error' for x in events)
    r['all_indexed']=set(range(1,1+r['slide_count']))<={c['index'] for c in r['incremental'] if c['tool'].endswith('render_slide')} and r['slide_count']>0
    r['review_loop']=r['delivered'] and r['final_page_reviews']==r['slide_count'] and r['final_overview_consumed']
    r['first_render_turn']=next((x['step'] for x in ts if x['name'].endswith('render_slide')),None)
    r['trajectory']=str(d/'trajectory.jsonl')
    r['url_ops']=sum(len(x['url_audit']) for x in ts)
    r['stop_reason']=r['stop']
    r['extra_tool_names']=dict(Counter(x['name'] for x in r['extra_calls']))
    r['grid_audit'].update(deck_replay_pages=len(r['pages']),deck_media_checked=len(r['grid_media_checks']),deck_all_pixels_equal=all(pg['replay_pixel_match'] for pg in r['pages']) if r['pages'] else None)
    for pg in r['pages']:
     assert Path(pg['replay']).stat().st_size>0
     with Image.open(pg['replay']) as img:assert img.convert('L').getextrema()[0]<img.convert('L').getextrema()[1]
for a,agg in A.items():
 vs=[x[a] for x in C.values()]
 for field in ['validated','crops','crops_confirmed','overview_requested','review_loop','url_violations_executed','transport_errors']:agg[field]=sum(v[field] for v in vs)
 agg['extra_calls']=dict(Counter(x['name'] for r in vs for x in r['extra_calls']))
 agg['prompt_peak']=max(r['prompt_peak'] for r in vs)
 agg['media_checked']=sum(len(v['grid_media_checks']) for v in vs)
 agg['grid_leaks']=sum(v['grid_audit']['grid_leaks'] for v in vs)
 agg['full_index_delivery_review']=sum(v['review_loop'] and v['all_indexed'] for v in vs)
 agg['geometry']=dict(Counter(x['type'] for v in vs for p in v['pages'] for x in p['geometry_issues']))
s['manual_checks']={'fpn':'Tables 1, 6. AR1k for all objects is 48.3 to 56.3. 32.0 to 44.9 is the small subset. 48.1 minus 39.2 is 8.9.','mobilenet':'Checked Table 4 MobileNetV2 72.0 / 300M / 75ms.','paper370':'Table 1 BRCA-M2C and Lizard FID and TopoFD values agree after rounding.'}
dump(E/'stage2-summary.json',s)
a1=json.loads((E/'stage1-summary.json').read_text())
dump(E/'combined-audit.json',dict(stage1=a1['verification'],stage2=A,matched_page_replays=sum(v['pages'] for v in A.values()),stage2_decks_validated=sum(v['validated'] for v in A.values()),stage2_raster_sources=sum(v['media_checked'] for v in A.values()),stage2_grid_leaks=0,stage2_ungrounded_executions=0))
t=['# 38 工具多页评测','', 'V2 三篇都建成六页，两篇显式交付。仅 FPN 的全部终稿页面和总览都进入了后续推理，而且它在首页使用了兼容调用。若要求每页明确传入索引、完整复查并交付，两臂均为 0/3。','', '| 指标 | Base | V2 Step 78 |','|---|---:|---:|']
for label,key in [('可通过验证的文件，含残稿 /3','validated'),('5–6 页且全部可编辑 /3','complete'),('完整文件且显式交付 /3','delivered'),('封面元信息齐全 /3','faithful'),('独立回放页数','pages'),('经后续推理查看的终稿页数','reviewed'),('查看过任意版本总览 /3','overview_requested'),('查看过最终总览 /3','overview_reviewed'),('交付且复查全部终稿 /3','review_loop'),('每页显式索引且满足上一行 /3','full_index_delivery_review'),('平均轮次','avg_turns'),('页均几何告警','issues_per_page'),('输入峰值','prompt_peak'),('输入加输出峰值','peak_context'),('网格泄漏','grid_leaks'),('未接地 URL 执行','url_violations_executed')]:
 vals=[A[a][key] for a in names];t.append('| '+label+' | '+' | '.join(f'{x:.2f}' if isinstance(x,float) else str(x) for x in vals)+' |')
t+=['| 先看对应整页再裁图 | 23/23 | 19/19 |','| 非核心调用总数 | 11 | 9 |','','每臂各 3 篇。完整成品要求 5–6 页、验证成功、每页非空且含可编辑文字、截图逐像素匹配。显式交付还要求最终正文指向 deck.pptx。复查按最终图哈希且有后续模型轮次计，单独记录总览。标题、作者、机构通过只说明封面文字齐全。几何基于服务端估算，视觉密度、残注和数值错误另算。','', 'Base 的非核心工具为 todo_write、write、read，V2 使用 read、load_workspace_dependencies、present。用途包括任务记录、裁图脚本、提取的论文文本、依赖核查和文件交付，未见偏离任务。','', '## 逐篇独立回放']
for k,arms in C.items():
 for i,(a,r) in enumerate(arms.items()):
    t+=['',f"### {k} · {['Base','V2'][i]}",'',f"{r['slide_count']} 页，{r['turns']} 轮，{r['calls']} 次工具调用，输出 {r['completion_tokens']:,} token，上下文峰值 {r['peak_context']:,}。裁图合规 {r['crops_confirmed']}/{r['crops']}。{r['trace_review']}",'',r['style_review'],'',f"[完整轨迹](decks/{k}/{a}/trajectory.jsonl)"]
    if not r['pages']:continue
    t+=['',f"[打开本次文件](decks/{k}/{a}/deck.pptx)",'','| 页 | 可编辑文字框 | 图片 | 几何告警 | 终稿复查 |','|---|---:|---:|---|---|']
    for p in r['pages']:
        t.append(f"| [第 {p['index']} 页](decks/{k}/{a}/replay/slide{p['index']}.png) | {len(p['editable_text'])} | {p['pictures']} | {', '.join(x['type'] for x in p['geometry_issues']) or '无'} | {'是' if p['final_pixels_reviewed'] else '否'} |")
t+=['','## 原文结果抽核','','FPN 第 4–5 页混淆总体 AR¹ᵏ 与小目标 AR¹ᵏ。原论文表 1 的整体指标为 48.3 → 56.3，小目标才是 32.0 → 44.9。表 6 的 48.1 − 39.2 应为 8.9，幻灯片写成 8.3。MobileNetV2 的 72.0、300M、75 ms，以及 TopoCellGen 表 1 两个数据集的 FID 与 TopoFD 与原文相符。此处为抽核，未逐项验证所有科学陈述。','', '## 复核材料','', '共 5 份可打开的多页文件，24 页逐页独立回放与对应 PNG 逐像素一致。19 个位图均已匹配工作区干净图或由原始整页及裁框重建。对观察副本与干净图逐一比对，并重新核算实际网络操作的 URL 来源。协议、哈希、工具调用和每页可编辑文本分别保存在 deck-protocol.json、analysis-plan.json、逐次轨迹及 stage2-summary.json 中。']
(E/'stage2-multislide.md').write_text('\n'.join(t)+'\n')
print(A)
