import json, hashlib, random, math, collections, statistics
from pathlib import Path
from urllib.parse import urlsplit
from blind import board,e,save
from judge_v4 import sign
def read(f):return json.loads((e/(f+'.json')).read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
j=read('blind-judge'); s=read('summary'); p=read('protocol')['cases']; b=read('partB')['cases']; v='v4-slide1'
assert j['temperature']==0 and len(p)==20
out={'model':j['model'],'inputs_checked':0,'pairs_checked':0,'reversed_verified':True,'sides':collections.Counter(),'unique_requests':0,'totals':{},'logos':{},'paired_delivery':{}}
requests=set()
for a,x in j['comparisons'].items():
 assert set(x['pairs'])==set(p)
 for k,q in x['pairs'].items():
  r=q['assessments']
  assert len(r)==2 and set(r[0]['order'])=={v,a} and r[1]['order']==r[0]['order'][::-1]
  out['pairs_checked']+=1
  for i,d in enumerate(r):
   f=e/'judge-raw'/a/(k+f'-{i}.json')
   h=sha(board([e/'normal'/k/m/'cover_preview.png' for m in d['order']]))
   assert h==sha(f.with_suffix('.png').read_bytes())==d['image_sha256']
   assert json.loads(f.read_text())=={kk:vv for kk,vv in d.items() if kk!='order'}
   requests.add(d['request_sha256'])
   out['inputs_checked']+=1
   diff=sum(d['scores']['A'][z]-d['scores']['B'][z] for z in ('composition','figure','information'))
   out['sides']['A' if diff>0 else 'B' if diff<0 else 'tie']+=1
   assert q['votes']['overall']['decisions'][i]==(d['order'][0 if diff>0 else 1] if diff else 'Tie')
 out['totals'][a]=x['counts']['overall']
 out['paired_delivery'][a]={}
 for mode,ks in [('all',list(p)),('non_anchor',[k for k,r in p.items() if not r['anchor']])]:
  assert len(ks)==(20 if mode=='all' else 16)
  ds=[int(b[k][v]['delivered'])-int(b[k][a]['delivered']) for k in ks]
  rng=random.Random(42); n=len(ks)
  bs=sorted(sum(rng.choices(ds,k=n))/n for _ in range(20000))
  wins=ds.count(1);losses=ds.count(-1)
  out['paired_delivery'][a][mode]=dict(n=n,v4=sum(b[k][v]['delivered'] for k in ks),other=sum(b[k][a]['delivered'] for k in ks),v4_only=wins,other_only=losses,delta=sum(ds)/n,bootstrap_95=[bs[499],bs[19499]],p=sign(wins,losses))
for a in ['base','v2-step78',v]:
 logos=[]
 for k,rr in b.items():
  r=rr[a]
  assert sha(Path(r['trajectory']).read_bytes())==r['trajectory_sha256']
  for z in r['embedded_transparent_assets']:
   host=urlsplit(z['source']).hostname
   assert host in ['openaccess.thecvf.com','iccv.thecvf.com','iclr.cc','icml.cc'] and z['alpha'] and z['sha256'] in [media['sha256'] for media in r['media']]
   logos.append(dict(paper=k,requested=p[k]['kind']=='logo',url=z['source'],embedded_sha256=z['sha256']))
 out['logos'][a]=logos
out['unique_requests']=len(requests)
assert len(requests)==out['inputs_checked']==80
save(e/'pair-audit.json',out)
print({k:z for k,z in out.items() if k!='logos'})
