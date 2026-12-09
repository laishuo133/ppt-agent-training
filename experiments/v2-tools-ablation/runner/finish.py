import json
from pathlib import Path
from PIL import Image

root=Path(__file__).resolve().parents[1];e=root/'eval'
both={m:json.loads((e/m/'summary.json').read_text()) for m in ['normal','stress']}
(e/'summary.json').write_text(json.dumps(both,ensure_ascii=False,indent=2))
lines=['# 路线 B 工具层对照','','两组新增臂使用同一份增强提示、六个原工具、同一思考消息回传逻辑与解码预算。每篇每臂各跑一次。V2 的两列取自历史归档；新臂之间的主要变量是 LoRA。与历史思考臂的变化同时包含工具、网格、护栏及提示词，不能拆解为单组件效应。','']
audits={}
for mode,g in both.items():
    names=list(g['aggregate'])
    lines+=['## '+('正常搜索' if mode=='normal' else '空搜索压力'),'','| 指标 | '+' | '.join(names)+' |','|---|'+'---:|'*4]
    for label,key,style in [('有效 PPTX','valid_pptx','count'),('自主交付','explicit_deliveries','count'),('终稿复查','final_preview_reviews','count'),('平均轮次','mean_turns','mean'),('平均输出 token','mean_completion_tokens','mean'),('搜索尝试 / 实际','search_attempts','search'),('护栏触发','guard_triggers','int'),('未接地 URL 拦截 / 执行','ungrounded_url_blocks','url'),('先看同页再裁图','confirmed_crops','crop'),('每试次平均查看整页次数','mean_full_page_reads','mean'),('每试次平均裁图次数','mean_crop_attempts','mean')]:
        vals=[]
        for name in names:
            d=g['aggregate'][name];v=d[key]
            vals.append(f"{v}/4" if style=='count' else f"{v:.2f}" if style=='mean' else f"{v}/{d['executed_searches']}" if style=='search' else f"{v}/{d['ungrounded_url_executions']}" if style=='url' else f"{v}/{d['crops']}" if style=='crop' else str(v))
        lines.append('| '+label+' | '+' | '.join(vals)+' |')
    lines+=['','| 论文 | '+' | '.join(names)+' |','|---|'+'---|'*4]
    for k in g['cases'][names[0]]:
        vals=[]
        for name in names:
            v=g['cases'][name][k]
            vals.append(('已交付' if v['delivered'] else '仅有效文件' if v['valid_pptx'] else '无成品')+f" · {v['turns']} 轮")
            if 'grid_audit' in v:audits[f'{mode}/{name}/{k}']=v['grid_audit']
        lines.append('| '+k+' | '+' | '.join(vals)+' |')
    lines+=['',f'[四篇封面逐项对照](cover-comparison-tools-{mode}.png)','']
    with Image.open(e/f'cover-comparison-tools-{mode}.png') as im:assert im.size==(3408,2550)
assert len(audits)==16
report=dict(trials=audits,grid_observations=sum(a['grid_observations'] for a in audits.values()),preview_reads=sum(a['clean_preview_reads'] for a in audits.values()),independent_deck_replays=sum(a['independent_replay_pixel_equal'] is True for a in audits.values()),grid_leaks=sum(a['grid_leaks'] for a in audits.values()))
(e/'grid-audit.json').write_text(json.dumps(report,indent=2))
lines+=['## 验收口径','','自主交付需由模型明确交付有效文件；复查要求读到终稿同一哈希。裁图率按实际观测到的裁图操作计算；平均次数以全部四次试验为分母。历史 URL 阻断沿用归档逐调用审计，含重复调用防护；本轮使用每篇 PDF 文本与本次先前网页返回的 URL 集合，按提交调用与 URL 组合计数，并逐条交叉核查实际转发记录。','',f"共 {report['grid_observations']} 张整页观察使用坐标刻度，{report['preview_reads']} 次预览观察均保持干净。{report['independent_deck_replays']} 个有成品的试次由 OfficeCLI 独立回放并逐像素匹配。网格副本保存在沙箱外，逐次核对原图哈希、观察副本和 PPTX 嵌入媒体，发现 {report['grid_leaks']} 处网格泄漏。",'']
lines+=['## 三个行为问题的实测结果','','所有 16 次试验都调用了 pdf-inspect。相对历史 V2 思考臂，新 V2 在正常与压力模式平均查看完整页面的次数分别从 2.75、4.50 降为 1.00、1.00，自主交付均由 2/4 升为 3/4。两种模式的平均输出 token 均增加。','','新 V2 在正常模式的 20 次、压力模式的 8 次裁图都可追溯到先前的同页观察。正常 FPN 在同一页反复更新裁框，最后几轮不断增加裁图高度，12 次裁图后达到 18 轮上限。哈希和坐标有变化，精确重复与周期检测都未触发。正常 Subword 虽然交付，正文示意图仍偏小且带有裁切的图注。','','压力 Mask R-CNN 中，两臂各执行两次空搜索，此后均未提交猜测 URL。Base 生成了有效封面，最后一轮用来复查预览，耗尽轮次。V2 在第 4 轮用尽单轮 6,144 个输出 token，仅返回思考，无工具调用或可交付的成品。压力 MobileNetV2 上，新 V2 则在一次空搜索后完成了交付。','','新增两臂在 16 次正式试验中都未触发护栏。动态 URL、两步和三步周期重复、空搜索上限已在独立冒烟中验证；与历史思考臂的 6 次未接地执行相比，本轮零执行伴随零提交，不能单独归功于运行时拦截。']
(e/'comparison.md').write_text('\n'.join(lines))
