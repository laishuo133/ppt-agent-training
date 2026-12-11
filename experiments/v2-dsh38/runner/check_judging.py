import json,random,hashlib,collections
from judge_v4 import folder,board,e,model,sign,save,dims
N='v2-dsh38'
def sha(b):return hashlib.sha256(b).hexdigest()
def audit(j,rows):
 assert j['temperature']==0 and j['model']==model and j['seed']==42
 ct=collections.Counter();calls=set();rng=random.Random(42)
 for a in ('base','v2-step78'):
  r=j['comparisons'][a];ps=r['pairs']
  expected={k for k,v in rows.items() if v[a]['valid_pptx'] and v[N]['valid_pptx']}
  assert set(ps)==expected and set(r['excluded'])==set(rows)-expected
  for k in rows:
   flip=rng.randrange(2)
   if k not in ps:continue
   obs=ps[k]['assessments'];assert len(obs)==2 and obs[1]['order']==obs[0]['order'][::-1]
   assert obs[0]['order']==([a,N] if flip else [N,a])
   for i,d in enumerate(obs):
    raw=e/'judge-raw'/a/(k+f'-{i}.json')
    assert json.loads(raw.read_text())=={k:v for k,v in d.items() if k!='order'}
    assert d['model']==model and sha(board([folder(m)/'normal'/k/m/'cover_preview.png' for m in d['order']]))==sha(raw.with_suffix('.png').read_bytes())==d['image_sha256']
    calls.add(d['request_sha256'])
    for dim in dims+['overall']:
     diff=sum(d['scores']['A'][n]-d['scores']['B'][n] for n in (dims if dim=='overall' else [dim]))
     assert ps[k]['votes'][dim]['decisions'][i]==(d['order'][0 if diff>0 else 1] if diff else 'Tie')
     if dim=='overall':ct['left' if diff>0 else 'right' if diff<0 else 'tie']+=1
   for dim,z in ps[k]['votes'].items():
    u,t=z['decisions'];assert z['verdict']==(u if u==t else 'Tie') and z['disagreement']==(u!=t)
  for dim,z in r['counts'].items():
   cnt=collections.Counter(x['votes'][dim]['verdict'] for x in ps.values())
   assert all(cnt[name]==z[name] for name in (a,N,'Tie')) and sign(cnt[N],cnt[a])==z['sign_p']
 assert sum(ct.values())==sum(x['calls'] for x in j['comparisons'].values())==len(calls)
 out=dict(model=model,positions=ct,unique_requests=len(calls),reversed_pairs=len(calls)//2,raw_png_sha256_checked=len(calls),scores_verified=True)
 save(e/'pair-audit.json',out);return out
def pair(rows,p,a,anchor):
 ks=[k for k in rows if anchor or not p[k]['anchor']];n=len(ks)
 ds=[int(rows[k][N]['delivered'])-int(rows[k][a]['delivered']) for k in ks]
 wins=ds.count(1);losses=ds.count(-1)
 rng=random.Random(42);boot=sorted(sum(rng.choices(ds,k=n))/n for _ in range(20000))
 return dict(n=n,new=sum(rows[k][N]['delivered'] for k in ks),other=sum(rows[k][a]['delivered'] for k in ks),new_only=wins,other_only=losses,delta=sum(ds)/n,bootstrap_95=[boot[499],boot[19499]],p=sign(wins,losses))
