from pathlib import Path
import json,hashlib
from PIL import Image
E=Path(__file__).resolve().parents[1]/'eval';H=E.parents[1]/'qwen38-v4-slide1/eval'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pixels(p):
 with Image.open(p) as img:return (img.size,hashlib.sha256(img.convert('RGB').tobytes()).hexdigest())
def review():
 a=read(E/'analysis-plan.json')
 assert all(sha(E/n)==h for n,h in a['files'].items())
 assert all(sha(H/n)==h for n,h in a['baseline_sha256'].items())
 data={}
 for typ,proto,contract,part in [('normal','protocol','contract-38tools-v1','partB'),('decks','deck-protocol','deck-contract','partC')]:
  ref=read(H/(proto+'.json'));now=read(E/(proto+'.json'))
  assert set(now)==set(ref) and {k for k in ref if ref[k]!=now[k]}=={'training_papers_checked','corpus_sha256','arms'}
  assert now['arms']=={'v2-dsh38':'v2-dsh38'}
  t=read(E/(contract+'.json'));assert t==read(H/(contract+'.json'))
  cases=read(H/(part+'.json'))['cases']
  assert set(cases)==set(now['cases'])
  for k,arms in cases.items():
   for arm,x in arms.items():
    d=H/typ/k/arm; f=d/'trajectory.jsonl';lines=f.read_text().splitlines()
    first=json.loads(lines[0]);last=json.loads(lines[-1]);meta=now['cases'][k]
    assert first['tools']==t['tools'] and len(t['tools'])==38 and first['messages'][0]['content']==t['system']
    assert first['messages'][1]['content']==meta['prompt'] and first['initial_files']==['paper.pdf'] and last['event']=='end'
    assert first['pdf_sha256']==meta['pdf_sha256']==sha(d/'work/paper.pdf')==sha(E.parent/'papers'/(k+'.pdf'))
    assert first['model']==arm
    row=data[f'{typ}/{k}/{arm}']=dict(trajectory=sha(f),pdf=first['pdf_sha256'],replays=[])
    if typ=='normal':
     assert x['trajectory_sha256']==sha(f) and x['valid_pptx']
     im=d/'cover_preview.png';assert pixels(im)==pixels(d/'observations/audit-independent-preview.png')
     row['replays'].append(sha(im))
    else:
     for z in x['pages']:
      im=d/'work'/("deck_slide%d.png"%z['index'])
      assert pixels(im)==pixels(Path(z['replay']))
      row['replays'].append(sha(im))
 assert len(data)==66 and sum(len(x['replays']) for x in data.values())==80
 f=E/'archive-audit.json'
 if f.exists():assert read(f)['artifacts']==data
 else:f.write_text(json.dumps(dict(archive=str(H),inference_repeated=0,paired_inputs_match=True,archived_trials=66,checked_replays=80,artifacts=data),indent=2))
 print('Archived checks passed',len(data))
if __name__=='__main__':review()
