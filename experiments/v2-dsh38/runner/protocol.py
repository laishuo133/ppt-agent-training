from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parents[1];E=R/'eval';H=R.parent/'qwen38-v4-slide1/eval'
def read(p):return json.loads(p.read_text())
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
pf=read(E/'preflight.json');plan=read(E/'analysis-plan.json')
for k,h in plan['baseline_sha256'].items():assert sha(H/k)==h
for name in ['protocol.json','deck-protocol.json']:
 src=read(H/name);new=dict(src,arms={'v2-dsh38':'v2-dsh38'},training_papers_checked=305,corpus_sha256=pf['sha256'])
 assert new['cases']==src['cases'] and all(sha(R/'papers'/(k+'.pdf'))==v['pdf_sha256'] for k,v in src['cases'].items())
 dump(E/name,new)
for name in ('protocol.json','deck-protocol.json','benchmark-20.json','schema-source.json'):plan['files'][name]=sha(E/name)
dump(E/'analysis-plan.json',plan)
