import collections,csv,hashlib,json,re,unicodedata,random
from pathlib import Path
import pymupdf
root=Path(__file__).resolve().parents[1]
ai=Path('/Users/ldsmbp/AI')
repo=ai/'ppt-sft-traces'
cache=Path('/private/tmp/trace362')
first=ai/'192篇会议论文原版PDF'
more=ai/'新增300份会议论文演示封面_193-492'
def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKD',s).casefold() if c.isalnum())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_text())
def save(p,data):
    p.write_text(json.dumps(data,indent=2,ensure_ascii=False))
file=repo/'dataset/train-pure-pdf-v2.jsonl'
train=read(repo/'real-001-030/papers.json')+read(repo/'pure-pdf-abc/reports/case-index.json')+read(repo/'pure-pdf-resilience-40/reports/overlap.json')['selected']
ids=[json.loads(s)['images'][0].split('/')[2] for s in file.open()]
assert len(ids)==len(set(ids))==len(train)==305 and set(ids)=={x['id'] for x in train}
assert sha(file)==read(root.parent/'qwen38-v2-tools-ablation/eval/protocol.json')['corpus_sha256']
training=[]
for i,v in enumerate(train):
    k=v['id']
    p=repo/'real-001-030/papers'/f'{k}.pdf' if i<30 else repo/('pure-pdf-abc' if i<265 else 'pure-pdf-resilience-40')/'cases'/k/'paper.pdf'
    h=sha(p)
    if v.get('sha256'):assert h==v['sha256']
    training.append(dict(id=k,title=v['title'],normalized=norm(v['title']),sha256=h,pdf=str(p.relative_to(repo))))
assert len({x['normalized'] for x in training})==len({x['sha256'] for x in training})==305
save(root/'eval/training-index.json',training)
byname={x['normalized'] for x in training}
hashes={x['sha256'] for x in training}
oral={norm(re.sub(r' \[\d+\]$','',p.stem)):str(p) for p in ai.glob('*2025 Oral/*.pdf')}
catalog={row['编号']:row for row in csv.DictReader((more/'编号与来源.csv').open(encoding='utf-8-sig'))}
pool=[];skip=collections.Counter()
for n in range(1,493):
    k=f'{n:03}'
    if k in ids:continue
    meta=read(cache/'release'/('spliced-031-130' if n<=130 else 'spliced-131-492')/'cases'/k/'inputs/source.json')
    title=meta['title']
    if n>192:
        assert norm(catalog[k]['论文题名'])==norm(title),(k,catalog[k]['论文题名'],title)
    p=next(first.glob(k+' *.pdf')) if n<=192 else cache/'papers'/f'{k}.pdf'
    if not p.is_file() or p.stat().st_size>=30000000:skip['missing_or_large']+=1;continue
    h=sha(p)
    if h!=meta.get('pdf_sha256'):skip['hash_verification_failed']+=1;continue
    if h in hashes or norm(title) in byname:skip['overlap']+=1;continue
    conf=meta['venue'].upper();year=int(meta['year'])
    if conf=='ICLR' and year!=2025:continue
    if conf not in ('ICLR','NEURIPS','ICML','CVPR','ICCV'):continue
    with pymupdf.open(p) as d:
        t=d[0].get_text()
        if d.needs_pass or d.is_repaired or len(d)<4 or len(t)<300:skip['invalid']+=1;continue
        fig=set()
        for page in d:
            s=page.get_text()
            fig.update(re.findall(r'(?im)^\s*(?:figure|fig\.?)\s*([a-z]?\d+[a-z]?)\s*[:.—-]',s))
        if norm(title)[:26] not in norm(t) or norm(title)[-15:] not in norm(t):skip['uncertain_title']+=1;continue
        pool.append(dict(id=k,title=title,normalized=norm(title),pdf_sha256=h,path=str(p),source_index=str(more/'编号与来源.csv') if n>192 else str(first/'编号与来源.csv'),venue=conf,year=year,oral_source=oral.get(norm(title)),figures=len(fig),pages=len(d),authors=meta.get('authors',[]),bytes=p.stat().st_size))
save(root/'pool.json',pool)
print('training',len(training),'eligible',collections.Counter(x['venue'] for x in pool),skip)
print('oral',[(x['id'],x['venue']) for x in pool if x['oral_source']])
print('few',[(x['id'],x['figures'],x['venue'],x['title'][:28]) for x in pool if x['figures']<2])
