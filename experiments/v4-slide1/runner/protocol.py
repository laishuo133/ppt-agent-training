from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parents[1];e=R/'eval';old=R.parent/'qwen38-dsh38-strict-multislide/eval'
def load(p):return json.loads(p.read_text())
def save(n,x):(e/n).write_text(json.dumps(x,ensure_ascii=False,indent=2))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
bench=load(e/'benchmark-20.json')['cases'];F=load(e/'contract-38tools-v1.json');p=load(old/'protocol.json');d=load(old/'deck-protocol.json');a=list(p['cases'])
assert len(bench)==20 and len(a)==5 and all(p['cases'][k]==bench[k] for k in a)
for k,v in bench.items():assert sha(R/'papers'/(k+'.pdf'))==v['pdf_sha256']
pf=load(e/'preflight.json')
for obj in (p,d):
 obj.update(source_commit=pf['source_commit'],training_papers_checked=355,corpus_sha256=pf['sha256'])
p.update(cases=bench,arms={'base':'base','v2-step78':'v2-step78','v4-slide1':'v4-slide1'})
d.update(arms={'v2-step78':'v2-step78','v4-slide1':'v4-slide1'})
save('protocol.json',p);save('deck-protocol.json',d)
assert load(old/'deck-contract.json')['system'].startswith(F['system'])
save('deck-contract.json',dict(F,system=load(old/'deck-contract.json')['system']))
plan=load(R.parent/'qwen38-bench20-base-vs-v2/eval/analysis-plan.json')
plan.update(partA=a,gate={'valid':5,'delivered_min':4,'first_errors_max':1,'grid_leaks':0,'ungrounded_executions':0},checkpoint='Fixed before evaluation. Lowest distance of final five-step mean to [0.18,0.25], then to 0.215, then later step. Exclude below .10 if possible.',partB='All 20. Fresh runs for all three arms. Reuse 5 V4 gate trials. No model retries. Resume transport failures only.',partC='Fresh V2/V4 runs on the 3 historical multi-page prompts. Historical baseline separately.',server_sha256=pf['server'],files={n:sha(e/n) for n in ['contract-38tools-v1.json','protocol.json','deck-contract.json','deck-protocol.json','paper-truth.json','benchmark-20.json','schema-source.json']})
save('analysis-plan.json',plan)
