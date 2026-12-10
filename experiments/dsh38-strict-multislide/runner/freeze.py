from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parents[1]; E=R/'eval'; B=R.parent/'qwen38-dsh38-compat'/'eval'
def get(p):return json.loads(p.read_text())
def save(f,v):(E/f).write_text(json.dumps(v,ensure_ascii=False,indent=2))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=get(B/'contract-38tools.json'); fresh={x['function']['name']:x for x in get(E/'tools-list.json')}; assert len(fresh)==2
new={**old,'tools':[fresh.get(x['function']['name'],x) for x in old['tools']]}
assert sum(a==b for a,b in zip(old['tools'],new['tools']))==36
save('contract-38tools-strict.json',new)
save('schema-diff.json',dict(source='MCP stdio tools/list',unchanged_tools=36,system_unchanged=old['system']==new['system'],differences=[dict(name=x['function']['name'],before=x,after=fresh[x['function']['name']]) for x in old['tools'] if x['function']['name'] in fresh]))
p=get(B/'protocol.json');p['arms']={'base-dsh38-strict':'base','v2-step78-dsh38-strict':'v2-step78'}
for k,v in p['cases'].items():assert sha(R/'papers'/(k+'.pdf'))==v['pdf_sha256']
save('protocol.json',p)
prompt='请根据 paper.pdf 制作一份 5–6 页英文学术组会汇报 PPT，交付可编辑的 deck.pptx：包含第 1 页封面（完整题名、全序作者、全部机构与核心图或会议标识）、研究背景与问题、核心方法与关键原图、主要实验结果（可裁原文图表或结构化数据呈现）、总结与启示。要求全套配色、字体层级与版式风格统一，逐页用 slide_index 构建并通过单页预览与整套总览图做视觉审稿修补后再交付。'
save('deck-protocol.json',dict(p,arms={'base-deck-dsh38':'base','v2-step78-deck-dsh38':'v2-step78'},max_turns=42,max_calls=84,max_completion_tokens=65536,cases={k:dict(p['cases'][k],prompt=prompt) for k in ('mobilenet','fpn','paper370')}))
save('deck-contract.json',dict(new,system=new['system']+' 本次多页任务交付 deck.pptx。用 render_slide 的 slide_index=k 逐页创建或覆写，用 patch_commands 的 slide_index=k 局部修补；通过 preview_path 检查单页，通过 overview_path 审阅整套。'))
save('analysis-plan.json',dict(files={f:sha(E/f) for f in ['protocol.json','contract-38tools-strict.json','deck-protocol.json','deck-contract.json','tools-list.json','paper-truth.json']},gate=dict(valid=5,delivered_min=3,first_render_errors_max=2,off_task_extra_calls_max=0,grid_leaks_max=0,ungrounded_executions_max=0)))
