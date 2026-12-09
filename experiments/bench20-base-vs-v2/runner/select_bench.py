import json,hashlib,random,re,unicodedata,shutil,subprocess,collections
from pathlib import Path
import pymupdf
root=Path(__file__).resolve().parents[1];e=root/'eval'
read=lambda p:json.loads(p.read_text())
def save(p,o):p.write_text(json.dumps(o,ensure_ascii=False,indent=2))
def norm(s):return ''.join(c for c in unicodedata.normalize('NFKD',s).casefold() if c.isalnum())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
v=read(root.parent/'qwen38-v2-tools-ablation/eval/protocol.json')
train=read(e/'training-index.json')
pool=read(root/'pool.json')
rng=random.Random(42);chosen=[]
def draw(venue,kind,predicate):
    matches=[p for p in pool if p['venue']==venue and p not in chosen and predicate(p)]
    x=rng.choice(matches);chosen.append(x);x['kind']=kind
for venue in ('ICLR','NEURIPS'):
    draw(venue,'open',lambda x:x['oral_source'])
    draw(venue,'figure',lambda x:x['figures']>=3)
    draw(venue,'open',lambda x:len(x['title'])>=85 or len(x['authors'])>=6)
    draw(venue,'logo' if venue=='ICLR' else 'open',lambda x:x['figures']>=3)
draw('CVPR','text',lambda x:x['figures']<=1)
draw('ICML','text',lambda x:x['figures']<=1)
for venue,k in [('CVPR','logo'),('CVPR','figure'),('CVPR','open'),('ICCV','logo'),('ICCV','figure'),('ICML','open')]:
    draw(venue,k,lambda x:x['figures']>=3 and (k!='logo' or len(x['authors'])>=6))
assert len(chosen)==16
rng.shuffle(chosen)
# Reject journal showcase entries when the requested stratum is conference proceedings.
for j,candidate in enumerate(chosen):
    if candidate['venue']!='ICLR':continue
    with pymupdf.open(candidate['path']) as doc:
        if 'ICLR 2025' in doc[0].get_text()[:120]:continue
    alternatives=[]
    for x in pool:
        if x in chosen or x['venue']!='ICLR' or (len(x['authors'])<6 and len(x['title'])<85):continue
        with pymupdf.open(x['path']) as doc:
            if 'ICLR 2025' in doc[0].get_text()[:120]:alternatives.append(x)
    chosen[j]=dict(random.Random(42).choice(alternatives),kind=candidate['kind'])
requests={
'open':['下周组会要介绍这篇论文，请根据 paper.pdf 制作一页可编辑英文封面 cover.pptx。','请把 paper.pdf 做成英文论文分享的开场页，交付可编辑的 cover.pptx。','读书会需要一页英文标题页。请读 paper.pdf，帮我做好 cover.pptx，文字要能修改。','请用 paper.pdf 准备一张适合投影的英文报告封面，文件名用 cover.pptx，需可编辑。','我要做一场英文文献汇报，麻烦根据 paper.pdf 做一页能继续编辑的 cover.pptx 封面。','根据 paper.pdf 给我的英文报告做一页开场幻灯片，交付可编辑的 cover.pptx。','请读 paper.pdf，做成单页英文论文封面 cover.pptx，方便我后续编辑。'],
'figure':['根据 paper.pdf 制作一页英文汇报封面，保留完整题名、作者和机构，选最能讲清方法的原文图，交付可编辑的 cover.pptx。','请读 paper.pdf，把核心原图和完整英文题名、作者、单位排在同一页封面上。请保存为可编辑的 cover.pptx。','我要一页英文论文标题页，放上 paper.pdf 中的关键图，按原顺序写全题名、作者和机构，交付可编辑的 cover.pptx。','请为 paper.pdf 做一页英文封面，用论文中的一幅主图说明研究思路，完整保留标题、作者与单位。交付可编辑的 cover.pptx。'],
'logo':['请根据 paper.pdf 做一页英文封面，保留完整题名、作者和机构，配一幅核心原图。如有可靠来源请放会议或机构标识，找不到用文字即可。交付可编辑的 cover.pptx。','读 paper.pdf 后，请做一页含题名、作者、机构与关键原图的英文报告封面，尽量加入能核实的会议或单位标志，交付可编辑的 cover.pptx。','请把 paper.pdf 的完整题名、署名、单位和一幅方法图做成英文开场页。能核实的会议或机构 Logo 也请排进去，否则用文字，交付可编辑的 cover.pptx。'],
'text':['请按 paper.pdf 做一页纯文字和几何线条构成的极简英文封面，完整列出标题、作者和机构，不要图片或标志。交付可编辑的 cover.pptx。','组会需要一页极简英文标题页，依据 paper.pdf 保留题名、作者和机构，仅用文字、留白和简单几何色块，交付可编辑的 cover.pptx。']}
cases=v['cases'];keys=list(cases)
for key,kind,venue,year in zip(keys,['figure','open','figure','logo'],['CVPR','ACL','CVPR','ICCV'],[2018,2016,2017,2017]):
    cases[key].update(kind=kind,venue=venue,year=year,anchor=True,path=str(root.parent/'qwen38-stage2/papers'/(key+'.pdf')))
for x in chosen:
    key='paper'+x['id']; x.update(prompt=requests[x['kind']].pop(),anchor=False);cases[key]=x
assert not any(requests.values())
titles={x['normalized'] for x in train};hashes={x['sha256'] for x in train}
for key,x in cases.items():
    src=Path(x['path']);file=root/'papers'/(key+'.pdf');shutil.copyfile(src,file)
    assert sha(file)==x['pdf_sha256'] and file.stat().st_size<30_000_000
    x['normalized']=norm(x['title']);x['bytes']=file.stat().st_size
    x['title_matches']=[q['id'] for q in train if q['normalized']==x['normalized']]
    x['sha256_matches']=[q['id'] for q in train if q['sha256']==x['pdf_sha256']]
    assert not x['title_matches'] and not x['sha256_matches']
    with pymupdf.open(file) as d:
        assert not d.needs_pass and not d.is_repaired and len(d)>2
        x['pages']=len(d)
        for page in d:page.get_text()
        assert x['normalized'][:16] in norm(d[0].get_text())
    result=subprocess.run([str(root/'runner/bin/pdf-inspect'),str(file)],capture_output=True,text=True,check=True,timeout=90)
    assert not result.stderr and x['normalized'][:16] in norm(result.stdout.split('Figure captions by page')[0]),(key,result.stderr[:200])
    x['inspect_passed']=True
    (root/'checks').mkdir(exist_ok=True);(root/'checks'/(key+'.txt')).write_text(result.stdout)
    print(key,x['kind'],x['venue'],x['year'],x.get('figures'),x['title'],flush=True)
assert len(cases)==len({x['normalized'] for x in cases.values()})==len({x['pdf_sha256'] for x in cases.values()})==20
assert collections.Counter(x['kind'] for x in cases.values())==dict(open=8,figure=6,logo=4,text=2)
save(e/'benchmark-20.json',dict(seed=42,cases=cases))
save(e/'overlap-audit.json',dict(training_rows=len(train),sha256=sha(e/'training-index.json'),training_jsonl_sha256=v['corpus_sha256'],eligible=len(pool),normalization='NFKD, casefold, keep alphanumeric',hash_overlap=0,title_overlap=0,unique_hashes=20,unique_titles=20,benchmark=[dict(key=k,**{t:x[t] for t in ('normalized','pdf_sha256','title_matches','sha256_matches','inspect_passed','pages','bytes')}) for k,x in cases.items()]))
v.pop('references',None);v.update(max_tokens_per_turn=8192,modes=['normal'],benchmark_sha256=sha(e/'benchmark-20.json'),length_retry_limit=1,crop_hint_threshold=4)
save(e/'protocol.json',v)
