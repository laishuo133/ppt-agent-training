from pathlib import Path
import json,random,hashlib,shutil,unicodedata,subprocess,sys,collections,jsonschema
from PIL import Image
from pydantic import TypeAdapter
R=Path(__file__).resolve().parents[1];A=Path('/Users/ldsmbp/AI');repo=A/'ppt-sft-traces';m=A/'pptsft/officecli_ppt_mcp';f=m/'frozen_v1';b=R.parent/'qwen38-bench20-base-vs-v2/eval'
sys.path.insert(0,str(m.parent))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def norm(s):return ''.join(c for c in unicodedata.normalize('NFKD',s).casefold() if c.isalnum())
manifest=read(f/'manifest.json');contract=f/'contract-38tools-v1.json'
assert sha(contract)==manifest['contract_38tools_v1_sha256'] and sha(m/'server.py')==manifest['server_py_sha256']
from officecli_ppt_mcp import server
tools=read(contract)['tools'];assert len(tools)==38
val={t['function']['name']:jsonschema.Draft202012Validator(t['function']['parameters']) for t in tools}
ad={'render_slide':('commands',TypeAdapter(server.Commands)),'patch_commands':('updates',TypeAdapter(server.Updates))}
src=repo/'dataset/train-pure-pdf-dsh38-355.jsonl'
rows=src.read_text().splitlines();assert len(rows)==355
train=read(b/'training-index.json');fresh=read(repo/'pure-pdf-slide1-50-dsh38/audit/slide1-50-audit.json')['cases'];bench=read(b/'protocol.json')['cases'];assert len(train)==305 and len(fresh)==50 and len(bench)==20
assert sha(b/'training-index.json')==read(b/'overlap-audit.json')['sha256']
v2=(repo/'dataset/train-pure-pdf-v2.jsonl').read_text().splitlines();assert len(v2)==305
assert sha(repo/'dataset/train-pure-pdf-v2.jsonl')==read(b/'protocol.json')['corpus_sha256']
pdfs=[];images={};cnt=collections.Counter()
for i,line in enumerate(rows):
 r=json.loads(line);assert set(r)=={'tools','messages','images'} and r['tools']==tools
 assert not any(w in line for w in ('source.json','candidates.jpg','<think>','reasoning_content'))
 assert sum(x['content'].count('<image>') for x in r['messages'])==len(r['images'])
 if i<305:
  origin=json.loads(v2[i]);assert all(r[u]==origin[u] for u in ['messages','images'])
  x=train[i];k=x['id'];p=repo/x['pdf'];h=x['sha256'];assert r['images'][0].split('/')[2]==k
 else:
  x=fresh[i-305];k=x['id'];p=R.parent/'ppt-v4-traces-slide1/cases'/k/'work/paper.pdf';h=x['pdf_sha256'];assert r['images'][0].split('/')[3]==k
 assert sha(p)==h,k
 pdfs.append(dict(id=k,sha256=h,title=x['title'],cohort='base' if i<305 else 'slide1'))
 for path in r['images']:
  q=repo/path;assert q.resolve().is_relative_to(repo) and q.stat().st_size>0
  with Image.open(q) as im:im.verify()
  images[path]=sha(q);cnt['references']+=1
 for msg in r['messages']:
  for call in msg.get('tool_calls',[]):
   t=call['function'];a=json.loads(t['arguments']);n=t['name'];val[n].validate(a);cnt['calls']+=1
   n=n.split('__')[-1]
   if n in ad:
    field,adapter=ad[n];adapter.validate_python(a[field]);cnt[n]+=1
assert cnt['references']==754 and len(images)==754
assert len({x['id'] for x in pdfs})==len({x['sha256'] for x in pdfs})==len({norm(x['title']) for x in pdfs})==355
(R/'papers').mkdir(exist_ok=True)
for k,x in bench.items():
 p=Path(x['path']);assert sha(p)==x['pdf_sha256']
 assert not any(x['pdf_sha256']==v['sha256'] or norm(x['title'])==norm(v['title']) for v in pdfs)
 shutil.copyfile(p,R/'papers'/(k+'.pdf'))
order=list(range(355))+list(range(305,355));random.Random(42).shuffle(order)
trainfile=R/'data/train-seed42.jsonl';trainfile.write_text(''.join(rows[i]+'\n' for i in order))
info=dict(source_commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),sha256=sha(src),contract=sha(contract),server=sha(m/'server.py'),tools=38,passed=355,bench=20,title_overlap=0,hash_overlap=0,counts=cnt,seed=42,mix={'base':305,'slide1':100},rows=len(order),references=sum(len(json.loads(rows[i])['images']) for i in order),shuffled_sha256=sha(trainfile),ordered_ids=[pdfs[i]['id'] for i in order])
save(R/'eval/preflight.json',info);save(R/'eval/training-papers.json',pdfs);save(R/'data/hashes.json',images)
(R/'data/files.txt').write_text(''.join(x+'\n' for x in images))
shutil.copyfile(contract,R/'eval/contract-38tools-v1.json')
print({k:v for k,v in info.items() if k!='ordered_ids'})
