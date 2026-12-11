"""Independently replay every produced page, retaining incomplete attempts for diagnosis."""
import os
os.environ['DECK_EVAL']='1'
import io,json,re,hashlib,subprocess,zipfile
from collections import Counter
from statistics import mean
from pathlib import Path
from xml.etree import ElementTree as ET
from PIL import Image,ImageDraw,ImageFont,ImageOps
from evaluate import E,P,O,contract,core,server
from metrics import rows,ns,score
from fidelity import content_audit
from grid_audit import verify,visual_hash
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def pix(p):
 with Image.open(p) as im:return visual_hash(im)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def trial(k,a):
 d=O/k/a;w=d/'work'; tr=rows(d);assert tr[0]['initial_files']==['paper.pdf'] and tr[0]['messages'][1]['content']==P['cases'][k]['prompt'] and tr[0]['tools']==contract['tools'] and tr[-1]['event']=='end';assert sha(w/'paper.pdf')==tr[0]['pdf_sha256']==P['cases'][k]['pdf_sha256']
 steps=[v for v in tr if v['event']=='assistant'];ts=[v for v in tr if v['event']=='tool'];views=[v for v in ts if v['name']=='read_image' and v.get('snapshot') and any(b['step']>v['step'] for b in steps)]
 seen={v['snapshot']['file_sha256'] for v in views}; bad=[u for v in ts for u in v.get('url_audit',[]) if u.get('executed') and not u.get('allowed')];assert not bad
 grid=verify(d,tr)
 crop=score(k,d)['crop_events']; mx=max([s['usage']['prompt_tokens']+s['usage']['completion_tokens'] for s in steps] or [0])
 last=steps[-1]['message'] if steps else {};handoff=not last.get('tool_calls') and 'deck.pptx' in (last.get('content') or '')
 extra=[{'step':x['step'],'name':x['name'],'args':x['args']} for x in ts if x['name'] not in core]
 r=dict(turns=len(steps),calls=len(ts),completion_tokens=tr[-1]['completion_tokens'],stop=tr[-1]['stop'],extra_calls=extra,peak_context=mx,context_errors=[x.get('status') for x in tr if x['event']=='api_error'],url_violations_executed=len(bad),grid_audit=grid,crops=len(crop),crops_confirmed=sum(bool(x['confirmed_before_crop']) for x in crop),overview_reviewed=False,slide_count=0,validated=False,editable_nonempty_pages=0,pages=[],handoff=handoff,complete=False,delivered=False,faithful=False,incremental=[],office_errors=[],grid_media_checks=[],final_page_reviews=0)
 for x in ts:
    if x['name'].startswith('mcp__officecli_ppt__'):
      if x.get('snapshot'):r['incremental'].append({'call':x['call'],'index':(x['args'] or {}).get('slide_index'),'tool':x['name']})
      if x['result'].get('error'):r['office_errors'].append({'call':x['call'],'error':x['result']['error'][:400]})
 f=d/'deck.pptx';r['artifact_attested']=f.is_file()
 if not f.exists():f=w/'deck.pptx'
 if not f.is_file() or not zipfile.is_zipfile(f):return r
 target=d/'replay';target.mkdir(exist_ok=True)
 val=subprocess.run([server.OFFICECLI,'validate',str(f),'--json'],capture_output=True,text=True)
 r['validated']=bool(val.returncode==0 and json.loads(val.stdout)['success'])
 deck=json.loads((w/'deck.deck.json').read_text()) if (w/'deck.deck.json').exists() else {}
 colors=[];fonts=[]
 if deck:cv=deck['canvas']['props'];sz=(server._pt(cv['slideWidth']),server._pt(cv['slideHeight']))
 with zipfile.ZipFile(f) as z:
    slidefiles=sorted((n for n in z.namelist() if re.fullmatch(r'ppt/slides/slide\d+\.xml',n)),key=lambda n:int(re.search(r'(\d+)\.xml',n)[1]))
    r['slide_count']=len(slidefiles)
    forbidden={pix(d/x['snapshot']['observation']) for x in views if x['snapshot']['grid']}
    sources={}
    for src in w.rglob('*'):
      if src.is_file() and src.suffix.lower() in {'.jpg','.jpeg','.png','.webp','.gif','.bmp','.tif','.tiff'} and 'media' not in src.parts:
        try:sources[pix(src)]=str(src.relative_to(w))
        except OSError:pass
    for x in ts:
      for op in x['result'].get('image_ops',[]):
       if isinstance(op,dict) and op.get('kind')=='PIL.crop' and op.get('box') and op.get('file'):
        src=(Path(op['cwd'])/op['file']).resolve()
        if src.is_relative_to(w) and src.is_file():
         with Image.open(src) as im:
          if list(im.size)==op['size']:sources[visual_hash(im.crop(op['box']))]=f"{src.name} crop at call {x['call']}"
    for n in z.namelist():
     if n.startswith('ppt/media/'):
      try:
       with Image.open(io.BytesIO(z.read(n))) as im:key=visual_hash(im)
      except OSError:continue
      assert key not in forbidden
      r['grid_media_checks'].append(dict(name=n,clean_source=sources.get(key)))
    for i,n in enumerate(slidefiles,1):
     page=ET.fromstring(z.read(n));sh=[dict(paragraphs=[''.join(p.itertext()).strip() for p in sp.findall('.//a:p',ns)]) for sp in page.findall('.//p:sp',ns)];pics=page.findall('.//p:pic',ns);art=dict(editable_shapes=sh,pictures=pics)
     text=[' '.join(y['paragraphs']).strip() for y in sh if any(y['paragraphs'])];r['editable_nonempty_pages']+=bool(text)
     if i==1:r['content_audit']=content_audit(k,art);r['faithful']=r['content_audit']['faithful']
     out=target/f'slide{i}.png'
     subprocess.run([server.OFFICECLI,'view',str(f),'screenshot','--page',str(i),'-o',str(out)],check=True,capture_output=True,timeout=120)
     original=w/f'deck_slide{i}.png'
     match=pix(original)==pix(out) if original.is_file() else None
     reviewed=original.is_file() and sha(original) in seen
     r['final_page_reviews']+=reviewed
     props=deck.get('pages',[[]]*len(slidefiles))[i-1]
     issues=server.geometry_report(props,sz)['issues'] if props else None
     colors.append(props[0].get('props',{}).get('background') if props else None)
     fonts.append(sorted({str(c.get('props',{}).get('font','default')) for c in props if c.get('props',{}).get('text') or c.get('props',{}).get('runs')}))
     r['pages'].append(dict(index=i,editable_text=text,pictures=len(pics),geometry_issues=issues,replay_pixel_match=match,final_pixels_reviewed=reviewed,replay=str(out)))
 ov=w/'deck_overview.png';r['overview_reviewed']=ov.is_file() and sha(ov) in seen
 r['backgrounds']=colors;r['font_families']=fonts
 r['complete']=r['artifact_attested'] and r['validated'] and 5<=r['slide_count']<=6 and r['editable_nonempty_pages']==r['slide_count'] and all(p['replay_pixel_match'] for p in r['pages'])
 r['delivered']=r['complete'] and handoff
 return r
def main():
 ds={k:{a:trial(k,a) for a in P['arms']} for k in P['cases']}
 agg={}
 for a in P['arms']:
    vs=[v[a] for v in ds.values()];flat=[pg for v in vs for pg in v['pages']]
    agg[a]=dict(complete=sum(x['complete'] for x in vs),delivered=sum(x['delivered'] for x in vs),faithful=sum(x['faithful'] for x in vs),overview_reviewed=sum(x['overview_reviewed'] for x in vs),pages=sum(x['slide_count'] for x in vs),editable=sum(x['editable_nonempty_pages'] for x in vs),reviewed=sum(x['final_page_reviews'] for x in vs),avg_turns=mean(x['turns'] for x in vs),peak_context=max(x['peak_context'] for x in vs),issues_per_page=mean(len(pg['geometry_issues']) for pg in flat if pg['geometry_issues'] is not None) if any(pg['geometry_issues'] is not None for pg in flat) else None)
 from score_v4 import urls_audit,media
 for k,v in ds.items():
  for a,r in v.items():
   folder=O/k/a;ev=rows(folder)
   r['url_audit']=urls_audit(folder,ev);r['media']=media(folder,ev,'deck')
   assert not r['url_audit']['violations'] and not any(m.get('grid_leak') for m in r['media'])
   assert ev[0]['messages'][0]['content']==contract['system']
 dump(E/'partC.json',dict(cases=ds,aggregate=agg,historical=json.loads((E.parents[1]/'qwen38-dsh38-strict-multislide/eval/stage2-summary.json').read_text())['aggregate']))
 font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',24)
 bands=[]
 for k,entries in ds.items():
    cap=max(6,*[ent['slide_count'] for ent in entries.values()]);rowsn=(cap+1)//2
    band=Image.new('RGB',(2050,90+rowsn*303),'#edf0f3');draw=ImageDraw.Draw(band)
    for col,(a,r) in enumerate(entries.items()):
     x=col*1025
     draw.text((x+12,15),f"{k}    {a}    {r['slide_count']} pages",font=font,fill='#14283e')
     for i in range(cap):
      xx=x+(i%2)*506;yy=70+(i//2)*303
      if i<len(r['pages']):
       with Image.open(r['pages'][i]['replay']) as im:band.paste(ImageOps.contain(im.convert('RGB'),(500,275)),(xx,yy))
      else:draw.rectangle((xx,yy,xx+499,yy+274),fill='#f7f8fa')
      draw.text((xx+8,yy+276),str(i+1),font=font,fill='#14283e')
    bands.append(band)
 board=Image.new('RGB',(2050,sum(b.height for b in bands)));y=0
 for b in bands:board.paste(b,(0,y));y+=b.height
 board.save(E/'deck-comparison-v4.png')
if __name__=='__main__':main()
