import json,hashlib,subprocess
from pathlib import Path
import jsonschema
root=Path(__file__).resolve().parents[1]
e=root/'eval'
src=Path('/Users/ldsmbp/AI/pptsft/smoke_test_pkg/dsh_real_38tools_shell.json')
ctx=Path('/Users/ldsmbp/AI/ppt-sft-traces/real-001-030/cases/001/attempts/01/context.json')
old=root.parent/'qwen38-bench20-logo-tool'/'eval'
bench=root.parent/'qwen38-bench20-base-vs-v2'/'eval'
def read(f):return json.loads(f.read_text())
def save(name,data):(e/name).write_text(json.dumps(data,indent=2,ensure_ascii=False))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
shell=read(src)
session=next((Path.home()/'.dsh/sessions').glob('*/'+shell['source_session']+'/session.v4.jsonl.zstd'))
real=next(row['data']['header']['tools'] for row in map(json.loads,subprocess.check_output(['zstd','-dc',str(session)]).splitlines()) if row['type']=='request/header')
assert len(real)==38 and real==shell['tools_raw']==[t['function'] for t in shell['tools_openai']]
assert len(set(t['name'] for t in real))==38
for t in real:jsonschema.validators.validator_for(t['parameters']).check_schema(t['parameters'])
ref=next(iter(read(ctx)['tool_schemas'].values()))
six=read(old/'contract.json')
core=[t['function']['name'] for t in six['tools']]
extras=[t['name'] for t in real if t['name'] not in core]
assert len(extras)==32
save('contract-38tools.json',dict(system=six['system'],tools=shell['tools_openai']))
save('schema-source.json',dict(context=str(ctx),context_count=len(ref),source_session=shell['source_session'],session_sha256=sha(session),shell=str(src),shell_sha256=sha(src),source_verified=True,tools=len(real),core=core,extra=extras,matching_context_definitions=sum(t in ref for t in real),profile='DSH request/header with benchmark sandbox dispatch',system_source=str(old/'contract.json')))
p=read(old/'protocol.json')
allcases=read(bench/'benchmark-20.json')['cases']
keys=['mobilenet','subword','fpn','maskrcnn','paper370']
cases={k:allcases[k] for k in keys}
for k,c in cases.items():
 assert p['cases'][k]==c and sha(root/'papers'/(k+'.pdf'))==c['pdf_sha256']==sha(bench.parent/'papers'/(k+'.pdf'))
 assert not c['title_matches'] and not c['sha256_matches']
p.update(cases=cases,max_turns=24,max_calls=48,arms={'base-dsh38':'base','v2-step78-dsh38':'v2-step78'},reference_run=str(old.parent),benchmark_sha256=sha(bench/'benchmark-20.json'))
save('protocol.json',p)
save('paper-truth.json',{k:read(bench/'paper-truth.json')[k] for k in keys})
save('analysis-plan.json',dict(files={n:sha(e/n) for n in ('schema-source.json','contract-38tools.json','protocol.json','paper-truth.json')},primary='valid PPTX + explicit final cover.pptx handoff',extra='Count every requested non-core call, including invalid calls, and classify its purpose separately.',baseline='Latest available 6-tool 18-turn trial for each paper. Paired prompt cost measured separately at identical first turns.'))
