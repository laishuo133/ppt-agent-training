import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from PIL import Image
from compare import P,E,ARMS,summarize
from blind import save
from finalize import names,keys,totals,types,board,reason,paired
from verify_results import verify,read

baseline=json.loads((E.parents[1]/'qwen38-bench20-base-vs-v2/eval/summary.json').read_text())
phase=read('analysis-plan')['phase1']

def assets(row):
    f=Path(row['trajectory'])
    events=[json.loads(s) for s in f.read_text().splitlines()]
    tools=[t for t in events if t['event']=='tool']
    media={}
    if (f.parent/'cover.pptx').exists():
        with zipfile.ZipFile(f.parent/'cover.pptx') as deck:
            for entry in deck.namelist():
                if entry.startswith('ppt/media/'):
                    media[hashlib.sha256(deck.read(entry)).hexdigest()]=entry
    attempts=[]
    for t in tools:
        if t['name']!='bash':continue
        cmd=(t.get('args') or {}).get('command','')
        ops=[op for op in t['result'].get('image_ops',[]) if isinstance(op,dict) and op.get('kind')=='fetch-asset']
        if not ops and not re.search(r'(?<![\w-])fetch-asset\s',cmd):continue
        outputs=[]
        for op in ops:
            outputs.append(dict(**op,embedded_media=media.get(op['sha256'])))
        attempts.append(dict(step=t['step'],call=t['call'],command=cmd,reply=t['reply'][:1200],outputs=outputs,blocked=t['guard_triggered'],transfer=t['url_audit']))
    return dict(attempts=attempts,successes=sum(len(a['outputs']) for a in attempts),
                embedded=sum(bool(o['embedded_media']) for a in attempts for o in a['outputs']),
                first_render=next((t['step'] for t in tools if t['name'].endswith('render_slide')),None),
                last_tool=tools[-1]['name'].split('__')[-1] if tools else None,
                stop=row['stop'])

def contrasts(ds):
    selected={k:baseline['cases'][k] for k in ds}
    def stats(group):
        return {arm:dict(before=totals({k:selected[k] for k in group})[arm],after=totals(group)[arm],
                         delivery_change=paired({k:{'Base':selected[k][arm],'V2':group[k][arm]} for k in group},'delivered')) for arm in names}
    strata={'all':stats(ds)}
    for kind in types:
        group={k:v for k,v in ds.items() if P['cases'][k]['kind']==kind}
        if group:strata[kind]=stats(group)
    for group in strata.values():
        for arm in names:
            diff=group[arm]['delivery_change']
            diff['before']=diff.pop('base')
            diff['after']=diff.pop('v2')
            diff['gains']=diff.pop('v2_only')
            diff['losses']=diff.pop('base_only')
    return strata

def write_report(ds,summary,full):
    contrast=contrasts(ds)
    calls={k:{a:assets(v[a]) for a in names} for k,v in ds.items()}
    summary.update(benchmark_comparison=contrast,asset_usage=calls,phase1_passed=read('phase1')['advance'])
    save(E/'summary.json',summary)
    verify()
    verification=read('verification')
    grid=read('grid-audit')
    grid['source_verification']=verification
    save(E/'grid-audit.json',grid)
    summary['verification']=verification['counts']
    save(E/'summary.json',summary)
    report=E/'comparison.md'
    previous=report.read_text() if full else ''
    lines=['# 标识工具复测 · '+('20 篇正式基准' if full else '第一阶段 5 篇'),'',
           '基线与复测复用相同的 PDF、用户指令、六项工具定义和解码预算。复测增加 fetch-asset 和对应的一句系统提示，同页裁图提醒从第 4 次提前到第 3 次。正常搜索使用实时网页。下表的变化反映这组改动的合并效果。','',
           '| 范围 | 模型 | 版本 | 有效文件 | 明确交付 | 终稿复查 | 内容忠实 | 平均轮次 | 平均输出 token |',
           '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for kind,group in contrast.items():
        label=types.get(kind,'全部 '+str(len(ds))+' 篇')
        for a in names:
            for run,name in [('before','基线'),('after','复测')]:
                st=group[a][run]
                nums=' | '.join(str(st[k])+'/'+str(st['trials']) for k in ['valid_pptx','explicit_deliveries','final_preview_reviews','faithful'])
                lines.append(f"| {label} | {a} | {name} | {nums} | {st['mean_turns']:.2f} | {st['mean_completion_tokens']:,.1f} |")
    lines+=['','## 标识工具使用与终止位置','','“嵌入”要求转换后的 PNG 与最终 PPTX 媒体字节一致。模型也可能使用其他方式处理标识或直接用文字署名。自主交付沿用基线规则，需有效文件及最后一条正文明确提到 cover.pptx。','','| 论文 | 臂 | 基线交付 | 复测终态 | 轮次 | 工具调用轮 | 转换成功 | 嵌入 | 首次渲染轮 | 最后工具 |','|---|---|---|---|---:|---|---:|---:|---:|---|']
    for k in phase:
        for a in names:
            r=ds[k][a];u=calls[k][a]
            steps=', '.join(str(x['step']) for x in u['attempts']) or '—'
            old='是' if baseline['cases'][k][a]['delivered'] else '否'
            lines.append(f"| {k} | {a} | {old} | {reason[r['failure']]} | {r['turns']} | {steps} | {u['successes']} | {u['embedded']} | {u['first_render'] or '—'} | {u['last_tool']} |")
    lines+=['',f"第一阶段 V2 在四篇标识指令中交付 {read('phase1')['v2_logo_deliveries']}/4。"+('达到第二阶段门槛。' if summary['phase1_passed'] else '未达到第二阶段门槛，统计范围为 5 篇。'),'',
            f"独立回放像素一致 {grid['independent_pixel_matches']} 份。网格泄漏 {grid['grid_leaks']} 处，未接地 URL 执行 {verification['counts']['ungrounded_url_executions']} 次。",'',
            '[工具冒烟](asset-tool-smoke.json) · [逐条数据](summary.json) · [回放与来源核验](verification.json) · [第一阶段拼图](cover-comparison-phase1.png)','']
    report.write_text('\n'.join(lines)+'\n'+previous)
    if not full:(E/'phase1.md').write_text(report.read_text())

def phase_report():
    records={}
    for k in phase:
        info={a:summarize(k,arm) for a,arm in zip(names,ARMS)}
        hashes=[hashlib.sha256(Path(r['trajectory']).read_bytes()).hexdigest() for r in info.values()]
        records[k]=dict(metrics=info,trajectory_hashes=hashes)
    ds={k:r['metrics'] for k,r in records.items()}
    audits={k:{a:v[a]['grid_audit'] for a in names} for k,v in ds.items()}
    all_audits=[x for row in audits.values() for x in row.values()]
    grid={f:sum(x[f] for x in all_audits) for f in ['image_reads','grid_observations','clean_preview_reads','grid_leaks','ppt_raster_media_checked']}
    grid.update(trials=audits,independent_pixel_matches=sum(x['independent_replay_pixel_equal'] is True for x in all_audits))
    save(E/'grid-audit.json',grid)
    subsets={kind:totals({k:row for k,row in ds.items() if P['cases'][k]['kind']==kind}) for kind in ('logo','figure')}
    n=subsets['logo']['V2']['explicit_deliveries']
    violations=sum(x['ungrounded_url_executions'] for x in totals(ds).values())
    advance=n>=3 and not violations and not grid['grid_leaks']
    save(E/'phase1.json',dict(records=records,by_instruction=subsets,advance=advance,v2_logo_deliveries=n,ungrounded_url_executions=violations,grid_leaks=grid['grid_leaks']))
    board('P1',phase,ds)
    write_report(ds,dict(aggregate=totals(ds),by_instruction=subsets,cases=ds,grid_leaks=grid['grid_leaks']),False)
    print('Stage 1',n,'of 4',advance,flush=True)

def complete_report():
    summary=read('summary')
    write_report(summary['cases'],summary,True)
