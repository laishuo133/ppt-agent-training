from evaluate import E,O,P,contract,server,core
from compare import summarize
from metrics import rows
from grid_audit import visual_hash
from controls import Grounding,urls
from pathlib import Path
from collections import Counter
from statistics import mean
from PIL import Image
import os,io,zipfile,sys,hashlib,subprocess,json
def read(p):return json.loads(p.read_text())
def dump(p,x):tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False));tmp.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def urls_audit(folder,events):
 ground=Grounding(folder/'work/paper.pdf');bad=[];denied=set();sent=[]
 for t in events:
  if t['event']!='tool':continue
  for op in t.get('url_audit',[]):
   assert (op['url'] in ground.seen)==op['allowed']
   if not op['allowed']:denied.add((t['call'],op['url']))
   if op['executed']:
    sent.append(op['url'])
    if not op['allowed']:bad.append(op)
  if t['name'] in ('web_search','web_fetch') and not t['guard_triggered'] and not (t['result'] or {}).get('error'):ground.seen.update(urls(t['reply']))
 return dict(denied=len(denied),executed=sent,violations=bad)
def media(folder,events,stem='cover'):
 w=folder/'work';file=folder/(stem+'.pptx')
 if not file.exists():file=w/(stem+'.pptx')
 if not file.is_file() or not zipfile.is_zipfile(file):return []
 work={};grids=set()
 for p in w.rglob('*'):
  if not p.is_file() or p.suffix.lower() not in {'.png','.jpg','.jpeg','.webp','.bmp','.gif','.tiff','.tif'} or 'media' in p.parts or not p.resolve().is_relative_to(w):continue
  try:
   with Image.open(p) as im:work[visual_hash(im)]=str(p.relative_to(w))
  except OSError:pass
 for e in events:
  if e['event']!='tool':continue
  snap=e.get('snapshot')
  if snap and snap.get('grid'):
   with Image.open(folder/snap['observation']) as im:grids.add(visual_hash(im))
  if snap and snap.get('clean_observation') and not snap.get('grid'):
   with Image.open(folder/snap['clean_observation']) as im:work.setdefault(visual_hash(im),'read '+snap['path'])
  for op in (e.get('result') or {}).get('image_ops',[]):
   if not isinstance(op,dict) or op.get('kind')!='PIL.crop' or not op.get('box'):continue
   if not op.get('file'):
    # PIL.convert may discard .filename. Match the exact rectangle against observed clean page bytes.
    for earlier in events:
     if earlier is e:break
     a=earlier.get('snapshot')
     if not (a and a.get('grid') and a['path'] in (e.get('args') or {}).get('command','')):continue
     origin=folder/a['clean_observation']
     assert sha(origin)==a['file_sha256']
     with Image.open(origin) as im:
      if list(im.size)==op['size']:work.setdefault(visual_hash(im.convert('RGB').crop(op['box'])),f"call {e['call']} clean {a['path']} {op['box']}")
    continue
   p=(Path(op['cwd'])/op['file']).resolve()
   if p.is_relative_to(w) and p.is_file():
    with Image.open(p) as im:
     if list(im.size)==op['size']:work.setdefault(visual_hash(im.crop(op['box'])),'call '+str(e['call']))
 output=[]
 with zipfile.ZipFile(file) as z:
  for n in z.namelist():
   if not n.startswith('ppt/media/'):continue
   by=z.read(n)
   try:
    with Image.open(io.BytesIO(by)) as im:
     key=visual_hash(im);alpha=im.convert('RGBA').getchannel('A').getextrema()
   except OSError:
    output.append(dict(name=n,non_raster=True));continue
   output.append(dict(name=n,sha256=hashlib.sha256(by).hexdigest(),source=work.get(key),grid_leak=key in grids,alpha=alpha))
 return output
def check(k,a):
 d=O/k/a;tr=rows(d);t=[x for x in tr if x['event']=='tool'];s=[x for x in tr if x['event']=='assistant']
 assert sha(d/'work/paper.pdf')==P['cases'][k]['pdf_sha256']
 r=summarize(k,a);r['url_audit']=urls_audit(d,tr);r['media']=media(d,tr)
 r['extra_tools']=dict(Counter(x['name'] for x in t if x['name'] not in core))
 r['trajectory_sha256']=sha(d/'trajectory.jsonl')
 r['peak_context']=max([x['usage']['prompt_tokens']+x['usage']['completion_tokens'] for x in s] or [0])
 r['office_errors']=[dict(step=x['step'],error=x['result']['error'][:500]) for x in t if x['name'].startswith('mcp__officecli') and x['result'].get('error')]
 r['first_render_error']=next((bool(x['result'].get('error')) for x in t if x['name'].endswith('render_slide')),None)
 r['attempted_figure_or_logo']=sum('fetch-asset ' in (x.get('args') or {}).get('command','') for x in t)
 r['asset_events']=[op for x in t for op in x['result'].get('image_ops',[]) if isinstance(op,dict) and op.get('kind')=='fetch-asset']
 r['embedded_transparent_assets']=[op for op in r['asset_events'] if any(m.get('sha256')==op.get('sha256') and m.get('alpha',[255])[0]==0 and m.get('alpha',[0,0])[1]>0 for m in r['media'])]
 r['background']=None;r['geometry_issues']=None;r['dark']=None
 j=d/'work/cover.deck.json'
 if j.exists():
  deck=read(j);can=deck['canvas']['props'];size=tuple(server._pt(can[z]) for z in ['slideWidth','slideHeight'])
  page=deck['pages'][0];r['geometry_issues']=server.geometry_report(page,size)['issues']
  bg=r['background']=page[0]['props'].get('background')
  if bg and len(bg.strip('#'))==6:
   try:r['dark']=sum(bytes.fromhex(bg.strip('#')))<370
   except ValueError:pass
 if r['valid_pptx']:assert r['grid_audit']['independent_replay_pixel_equal']
 return r
def agg(items):
 def n(key):return sum(bool(v[key]) for v in items)
 return dict(n=len(items),valid=n('valid_pptx'),delivered=n('delivered'),reviewed=n('reviewed'),faithful=n('faithful'),first_errors=n('first_render_error'),first_attempts=sum(v['first_render_error'] is not None for v in items),mean_turns=mean(v['turns'] for v in items),mean_tokens=mean(v['completion_tokens'] for v in items),dark=sum(v['dark'] is True and v['valid_pptx'] for v in items),light=sum(v['dark'] is False and v['valid_pptx'] for v in items),transparent_assets=n('embedded_transparent_assets'),grid_leaks=sum(v['grid_audit']['grid_leaks']+sum(m.get('grid_leak',False) for m in v['media']) for v in items),ungrounded_executions=sum(len(v['url_audit']['violations']) for v in items),blocked=sum(v['url_audit']['denied'] for v in items),unmatched_media=sum(not m.get('source') and not m.get('non_raster') for v in items for m in v['media']),issues=sum(len(v['geometry_issues'] or []) for v in items))
if __name__=='__main__':
 phase=sys.argv[1];ks=read(E/'analysis-plan.json')['partA'] if phase=='A' else list(P['cases']);arms=['v4-slide1'] if phase=='A' else list(P['arms'])
 cases={k:{a:check(k,a) for a in arms} for k in ks}
 out=dict(cases=cases,aggregate={a:agg([v[a] for v in cases.values()]) for a in arms})
 for a in arms:print(phase,a,out['aggregate'][a])
 if phase=='A':
  a=out['aggregate']['v4-slide1']
  tests=dict(valid=a['valid']==5,explicit=a['delivered']>=4,first=a['first_errors']<=1,grid=a['grid_leaks']==0,urls=a['ungrounded_executions']==0)
  out['gate']=dict(passed=all(tests.values()),checks=tests)
  hist=read(E.parents[1]/'qwen38-dsh38-strict-multislide/eval/stage1-summary.json')
  out['historical']=hist['aggregate']
 else:
  out['strata']={kind:{a:agg([v[a] for k,v in cases.items() if P['cases'][k]['kind']==kind]) for a in arms} for kind in sorted({p['kind'] for p in P['cases'].values()})}
 dump(E/('part'+phase+'.json'),out)
