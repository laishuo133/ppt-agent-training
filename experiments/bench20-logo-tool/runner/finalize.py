import json,math,textwrap
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image,ImageOps,ImageDraw,ImageFont
from pairs import collect,names,keys,E,P
from compare import aggregate
from blind import combine,save

types={'open':'开放','figure':'原文图','logo':'原文图与标识','text':'纯文字几何'}
reason={'delivered':'已交付','reasoning_limit':'仅思考至上限','valid_no_handoff':'有文件未交付','render_or_validation':'渲染或校验失败','turn_limit_before_render':'渲染前轮次耗尽','total_budget':'预算耗尽','ended_without_cover':'提前结束'}
def exact(w,l):
    n=w+l
    return min(1.,2*sum(math.comb(n,i) for i in range(min(w,l)+1))/2**n)
def paired(ds,k):
    arr=np.array([[int(row['Base'][k]),int(row['V2'][k])] for row in ds.values()])
    delta=arr[:,1]-arr[:,0]
    win=int((delta>0).sum());loss=int((delta<0).sum())
    rng=np.random.default_rng(42)
    samples=rng.choice(delta,size=(50000,len(delta)),replace=True).mean(axis=1)
    return dict(n=len(delta),base=int(arr[:,0].sum()),v2=int(arr[:,1].sum()),both=int(arr.prod(axis=1).sum()),v2_only=win,base_only=loss,neither=int((arr.sum(axis=1)==0).sum()),difference_pp=round(100*float(delta.mean()),3),bootstrap95_pp=np.round(100*np.quantile(samples,[.025,.975]),3).tolist(),p_exact_two_sided=exact(win,loss))
def totals(ds):return {arm:aggregate({k:row[arm] for k,row in ds.items()}) for arm in names}
def board(part,group,ds):
    width=2830;row_height=766
    b=Image.new('RGB',(width,112+row_height*len(group)),'#e7ebf1');d=ImageDraw.Draw(b)
    def font(sz,bold=False):return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',sz)
    d.rectangle((0,0,width,90),fill='#14283e')
    d.text((24,45),('Phase 1' if part=='P1' else f'{part} / 2'),font=font(31,True),fill='white',anchor='lm')
    for col,title in enumerate(['Base','V2 · Step 78']):d.text((856+col*1300,45),title,font=font(39,True),fill='white',anchor='mm')
    for j,k in enumerate(group):
        info=P['cases'][k];y=106+j*row_height
        d.text((18,y+268),f"{keys.index(k)+1:02}",font=font(42,True),fill='#1a5162')
        d.text((18,y+335),k,font=font(24),fill='#1e324b')
        d.text((18,y+381),info['venue'],font=font(21,True),fill='#405265')
        d.text((18,y+417),str(info['year']),font=font(22),fill='#405265')
        for col,arm in enumerate(names):
            x=218+col*1300;v=ds[k][arm]
            if v['preview']:
                with Image.open(v['preview']) as im:b.paste(ImageOps.pad(im.convert('RGB'),(1280,720),color='white'),(x,y))
            else:
                d.rectangle((x,y,x+1279,y+719),fill='#f8fafb')
                d.text((x+640,y+360),'No preview produced',font=font(34),anchor='mm',fill='#52677c')
            label='Delivered' if v['delivered'] else ('Valid file only' if v['valid_pptx'] else 'No valid file')
            d.text((x+3,y+739),f"{label}   /   {v['turns']} turns",font=font(20,True),fill='#205d55' if v['delivered'] else '#804634',anchor='lm')
    b.save(E/('cover-comparison-phase1.png' if part=='P1' else f'cover-comparison-part{part}.png'))
def fmt(d):
    crop=d['crop_compliance']
    return [str(d[k])+'/'+str(d['trials']) for k in ['valid_pptx','explicit_deliveries','final_preview_reviews','faithful']]+[f"{100*crop:.1f}% ({d['confirmed_crops']}/{d['crops']})" if crop is not None else '无裁图',f"{d['mean_turns']:.2f}",f"{d['mean_completion_tokens']:,.1f}",str(d['guard_triggers']),f"{d['ungrounded_url_blocks']}/{d['ungrounded_url_executions']}",str(d['reasoning_retries']),str(d['crop_hints'])]
def main():
    records={k:collect(k) for k in keys}
    assert len(records)==20 and all(records.values())
    ds={k:r['metrics'] for k,r in records.items()}
    summary=totals(ds)
    strata={kind:totals({k:v for k,v in ds.items() if P['cases'][k]['kind']==kind}) for kind in types}
    audits={k:{a:v[a]['grid_audit'] for a in names} for k,v in ds.items()}
    all_audits=[x for row in audits.values() for x in row.values()]
    grid={f:sum(x[f] for x in all_audits) for f in ['image_reads','grid_observations','clean_preview_reads','grid_leaks','ppt_raster_media_checked']}
    grid.update(trials=audits,independent_pixel_matches=sum(x['independent_replay_pixel_equal'] is True for x in all_audits))
    save(E/'grid-audit.json',grid)
    blind=combine({k:r['judge'] for k,r in records.items() if r['judge']})
    assert blind['eligible_pairs']==sum(all(row[a]['valid_pptx'] for a in names) for row in ds.values())
    counts=blind['counts']['overall']
    blind['two_sided_sign_p']=exact(counts['V2'],counts['Base'])
    save(E/'blind-judge.json',blind)
    new={k:v for k,v in ds.items() if not P['cases'][k]['anchor']}
    stats={s:{k:paired(g,k) for k in ['delivered','valid_pptx','reviewed','faithful']} for s,g in [('all',ds),('new16',new)]}
    save(E/'summary.json',dict(aggregate=summary,by_instruction=strata,paired=stats,blind=blind['counts'],cases=ds,grid_leaks=grid['grid_leaks'],analysis_plan='analysis-plan.json'))
    board(1,keys[:10],ds);board(2,keys[10:],ds)
    s=stats['all']['delivered'];u=stats['new16']['delivered']
    lines=['# 纯 PDF 留出基准 · Base 与 V2 Step 78','',f"主指标是自主交付。20 对中，Base 交付 {s['base']} 篇，V2 交付 {s['v2']} 篇。V2 与 Base 的差为 {s['difference_pp']:+.1f} 个百分点，配对 bootstrap 95% 区间为 {s['bootstrap95_pp'][0]:+.1f} 至 {s['bootstrap95_pp'][1]:+.1f} 个百分点。",'',f"仅 V2 交付 {s['v2_only']} 篇，仅 Base 交付 {s['base_only']} 篇，双方均交付 {s['both']} 篇，均未交付 {s['neither']} 篇。双侧精确 McNemar 检验 p = {s['p_exact_two_sided']:.5g}，"+('达到' if s['p_exact_two_sided']<.05 else '未达到')+'预设 0.05 显著性阈值。', '',f"剔除 4 篇历史锚点后，新增 16 篇中 Base 交付 {u['base']}/16，V2 交付 {u['v2']}/16，差值 {u['difference_pp']:+.2f} 个百分点，双侧精确 p = {u['p_exact_two_sided']:.5g}。每篇每臂运行一次，分层和审美检验均作探索性分析。",'','## 总体指标','','| 指标 | Base | V2 Step 78 |','|---|---:|---:|']
    labels=['有效 PPTX','显式自主交付','终稿复查','内容忠实','先看同页再裁图','平均轮次','平均输出 token','硬护栏触发次数','未接地 URL 拦截 / 执行','思考截断续推次数','裁图提醒次数']
    for label,l,r in zip(labels,fmt(summary['Base']),fmt(summary['V2'])):lines.append(f'| {label} | {l} | {r} |')
    lines+=['','## 指令分层','','| 指令 | 模型 | '+' | '.join(labels)+' |','|---|---|'+'---:|'*len(labels)]
    for kind,title in types.items():
        for name in names:lines.append(f"| {title} | {name} | "+' | '.join(fmt(strata[kind][name]))+' |')
    lines+=['','## 逐篇结果','','每格列出交付状态、轮次和内容核对结果。有效文件需通过 OfficeCLI 校验、单页且含可编辑文字。终稿复查沿用 Route B 的口径，模型必须在读到终稿后仍有下一轮响应。','', '| 序号 | 论文 | 会议 | 指令 | Base | V2 Step 78 | 双盲审美 |','|---:|---|---|---|---|---|---|']
    def outcome(row):
        return f"{reason[row['failure']]} · {row['turns']} 轮 · "+('忠实' if row['faithful'] else '未达标')
    for i,k in enumerate(keys,1):
        x=P['cases'][k];ref=records[k]['judge']
        vote=ref['votes']['overall']['verdict'] if ref else '不适用'
        lines.append(f"| {i} | {x['title']} | {x['venue']} {x['year']} | {types[x['kind']]} | {outcome(ds[k]['Base'])} | {outcome(ds[k]['V2'])} | {vote} |")
    lines+=['','## 失败归类','','| 主要终止状态 | Base | V2 |','|---|---:|---:|']
    for code,caption in reason.items():
        if code!='delivered':lines.append(f"| {caption} | {summary['Base']['failures'].get(code,0)} | {summary['V2']['failures'].get(code,0)} |")
    lines+=['','## 双盲审美','','独立本地 Qwen3.5 35B-A3B 以温度 0，对双方均有效的 '+str(blind['eligible_pairs'])+' 篇各做两次匿名换位评审。每次三个维度各计 0–5 分，合计高者获胜，换位后方向不一致或有一轮打平时记平。以下结果仅覆盖共同有效的封面。','','| 维度 | V2 胜 | 平 | Base 胜 |','|---|---:|---:|---:|']
    for k,title in [('composition','构图与层次'),('figure','插图清晰度与裁切'),('information','信息完整与可读性'),('overall','综合')]:
        z=blind['counts'][k];lines.append(f"| {title} | {z['V2']} | {z['Tie']} | {z['Base']} |")
    lines+=['',f"去除综合平局后的双侧精确符号检验 p = {blind['two_sided_sign_p']:.5g}。",'','## 样本与边界','','训练集的 305 份原文均按实际文件计算 SHA-256，题名按 NFKD、大小写与字母数字归一。20 篇与训练集两项重叠均为 0。历史锚点用于回归对照。新增论文来自本地原版库及对应的历史原文缓存，逐份核验原文哈希。ICLR、NeurIPS、CVPR、ICML/ICCV 各 4 篇。两份 2025 Oral 文件夹仅有演示页或海报，可匹配完整且合格原文的各 1 篇，其余同会议原文按实际年份计。','','内容忠实以题名、全部作者及其顺序、完整机构组在可编辑文字中同时命中为准。允许预先登记的机构简称，按独立组织计，不强制科系与地址。图像内文字不参与匹配。裁图合规率按操作数计算。模型和工具预算在两臂相同；新增的两个提醒各自单列。','',f"观察中的 {grid['grid_observations']} 张整页图含刻度，{grid['clean_preview_reads']} 次预览读取保持原图。独立回放逐像素匹配 {grid['independent_pixel_matches']} 份成品，网格泄漏 {grid['grid_leaks']} 处。",'','[第 1–10 篇](cover-comparison-part1.png) · [第 11–20 篇](cover-comparison-part2.png) · [统计明细](summary.json) · [盲评原始记录](blind-judge.json)']
    (E/'comparison.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    main()
    from logo_report import complete_report
    complete_report()
