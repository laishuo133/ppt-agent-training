import json,re
from pathlib import Path
from statistics import mean
from analyze import main,read,E,save
main()
s=read('summary');old=json.loads((E.parents[1]/'qwen38-dsh38-compat/eval/summary.json').read_text())
def relevant(extra, row):
    name,a=extra['name'],extra['arguments'] or {}
    text=json.dumps(a,ensure_ascii=False).lower()
    if name=='load_workspace_dependencies':
        events=[json.loads(l) for l in Path(row['trajectory']).read_text().splitlines()]
        prior=[v for v in events if v['event']=='tool' and 0<extra['step']-v['step']<=2]
        return any('pptx' in str(v.get('args',{})) and re.search('ModuleNotFound|ImportError',v.get('reply','')) for v in prior)
    if name in ('present','read','glob','grep','ls','list_directory','write','edit','todo_write','todo_read','list_mcp_resources','read_mcp_resource','working_directory'):
        return bool(re.search(r'cover|officecli|paper|\.png|\.json|\.pdf|slide|figure|asset|task|render|logo|页面|裁|封面|图|论文|交付|预览',text)) or (name in ('ls','list_directory','working_directory','todo_read','list_mcp_resources') and a in ({},{'path':'.'}))
    return False
h={}
for arm in ('Base','V2'):
    rows=[case[arm] for case in s['cases'].values()]
    for row in rows:
        row['off_task_or_unclassified']=[x for x in row['extra_tool_calls'] if not relevant(x,row)]
    a=s['aggregate'][arm];a.update(first_errors=sum(r['first_render_error'] is True for r in rows),first_attempts=sum(r['first_render_error'] is not None for r in rows),off_task_or_unclassified=sum(len(r['off_task_or_unclassified']) for r in rows))
    historical=[old['cases'][k][arm]['reference'] for k in s['cases']]
    h[arm]={'6':dict(valid_pptx=sum(x['valid_pptx'] for x in historical),explicit_deliveries=sum(x['delivered'] for x in historical),final_preview_reviews=sum(x['reviewed'] for x in historical),faithful=sum(x['faithful'] for x in historical),first_errors=sum(x.get('first_render_error')==True for x in historical),first_attempts=sum(x.get('first_render_error') is not None for x in historical),mean_turns=mean(x['turns'] for x in historical)), 'loose38':{**old['aggregate'][arm],'first_errors':old['aggregate'][arm]['first_render_errors'],'first_attempts':sum(x[arm]['first_render_error'] is not None for x in old['cases'].values())},'strict38':a}
a=s['aggregate']['V2'];v=read('verification')['counts'];tests={'有效成品 5/5':a['valid_pptx']==5,'显式交付至少 3/5':a['explicit_deliveries']>=3,'五篇都尝试首渲且最多两篇首渲失败':a['first_attempts']==5 and a['first_errors']<=2,'非核心工具均与任务相关':a['off_task_or_unclassified']==0,'观察副本未进入成品':s['grid_leaks']==0 and v['raster_images']==v['verified_raster_sources'],'未接地 URL 执行为零':v['ungrounded_url_executions']==0}
s.update(gate={'passed':all(tests.values()),'checks':tests},matched_comparison=h,verification=v)
save('stage1-summary',s)
ls=['# 严格 38 工具单页回归','', '同一组 5 篇 PDF、相同用户提示与权重。6 工具历史参照最多 18 轮，两组 38 工具均为 24 轮。网页检索为实时执行，历史差异也可能受搜索结果变化影响。','', '| 工具合同 | 权重 | 有效 PPTX /5 | 显式交付 /5 | 终稿复查 /5 | 元信息忠实 /5 | 首渲错误 / 已尝试 | 平均轮次 |','|---|---|---:|---:|---:|---:|---:|---:|']
for mode,title in [('6','历史 6 工具'),('loose38','上轮宽松 38'),('strict38','本轮严格 38')]:
 for arm in ('Base','V2'):
    a=h[arm][mode];ls.append(f"| {title} | {arm} | {a['valid_pptx']} | {a['explicit_deliveries']} | {a['final_preview_reviews']} | {a['faithful']} | {a['first_errors']}/{a['first_attempts']} | {a['mean_turns']:.1f} |")
ls+=['','## 逐篇取证','','| 论文 | 权重 | PPTX | 交付 | 终稿复查 | 轮次 | 首渲错误 | 结束原因 |','|---|---|---:|---:|---:|---:|---|---|']
for k,pair in s['cases'].items():
 for arm,r in pair.items():
    ls.append(f"| {k} | {arm} | {int(r['valid_pptx'])} | {int(r['delivered'])} | {int(r['reviewed'])} | {r['turns']} | {r['first_render_error']} | {r['stop']} |")
ls+=['','## 门禁','']+[f"- {'通过' if ok else '未通过'} · {t}" for t,ok in tests.items()]
for k,pair in s['cases'].items():
 for arm,r in pair.items():
    if not r['delivered']:
       ls.append(f"\n**{k} · {arm}**  共 {r['office_calls']} 次 OfficeCLI 调用，{r['office_error_count']} 次报错，最后一次工具为 {r['last_tool']}。")
       if r['office_errors']:ls.append('\n最近一次 OfficeCLI 报错为 '+r['office_errors'][-1]['error'][:260].replace('\n',' '))
ls+=['','门禁通过，进入三篇多页试验。' if s['gate']['passed'] else '门禁未通过，本轮停止；没有多页试次或可归因的 V4 多页失败记录。']
(E/'stage1-comparison.md').write_text('\n'.join(ls)+'\n')
