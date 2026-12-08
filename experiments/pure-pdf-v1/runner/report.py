import json
import re
import hashlib
import unicodedata
import subprocess
from collections import Counter
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageOps,ImageChops
from metrics import score,rows
from evaluate import O,P,contract

PAPER_CREDITS={
    'mobilenet':(['Mark Sandler','Andrew Howard','Menglong Zhu','Andrey Zhmoginov','Liang-Chieh Chen'],['Google']),
    'subword':(['Rico Sennrich','Barry Haddow','Alexandra Birch'],['University of Edinburgh']),
    'fpn':(['Tsung-Yi Lin','Piotr Dollár','Ross Girshick','Kaiming He','Bharath Hariharan','Serge Belongie'],['Facebook AI Research','Cornell University','Cornell Tech']),
    'maskrcnn':(['Kaiming He','Georgia Gkioxari','Piotr Dollár','Ross Girshick'],['Facebook AI Research'])}
def content_audit(key,art):
    def norm(s):return ''.join(c for c in unicodedata.normalize('NFKD',s).casefold() if c.isalnum())
    words=norm(' '.join(p for sh in art['editable_shapes'] for p in sh['paragraphs'])) if art else ''
    authors,orgs=PAPER_CREDITS[key]
    present=[words.find(norm(n)) for n in authors]
    return dict(full_title_in_editable_text=norm(P['cases'][key]['title']) in words,missing_author_names=[n for n,i in zip(authors,present) if i<0],all_author_names_in_order=all(i>=0 for i in present) and present==sorted(present),missing_affiliations_in_editable_text=[n for n in orgs if norm(n) not in words],picture_elements=len(art['pictures']) if art else 0)
def picture_geometry(folder):
    path=folder/'work/cover.commands.json'
    if not path.exists():return []
    out=[]
    for cmd in json.loads(path.read_text()):
        props=cmd['props']
        if cmd.get('type')!='picture':continue
        try:
            with Image.open(folder/'work'/props['src']) as im:iw,ih=im.size
            w,h=[float(str(props[n]).removesuffix('pt')) for n in ('width','height')]
            out.append(dict(name=props.get('name'),source=props['src'],pixel_size=[iw,ih],frame_pt=[w,h],width_to_height_ratio_factor=w*ih/(h*iw)))
        except (OSError,KeyError,ValueError,ZeroDivisionError):continue
    return out
def verified_asset_recrops(folder,events):
    # Match the bitmap delivered to the model against a reconstructed source rectangle.
    # Only a subsequent change to that same source rectangle counts as a recrop.
    known={};viewed={};fixes=[]
    work=(folder/'work').resolve()
    for z in events:
        if z['event']!='tool':continue
        snap=z.get('snapshot')
        if z['name']=='read_image' and snap:
            with Image.open(folder/snap['observation']) as observed:
                data=observed.convert('RGB')
                digest=hashlib.sha256(data.tobytes()).hexdigest()
                for src,record in known.items():
                    if (data.size,digest)==record['signature']:viewed[src]=(z['call'],record['box'])
        elif z['name']=='bash' and z.get('result',{}).get('exit')==0:
            for op in z['result'].get('image_ops',[]):
                if not isinstance(op,dict) or op.get('kind')!='PIL.crop' or not op.get('file') or not op.get('box'):continue
                src=(Path(op['cwd'])/op['file']).resolve();box=tuple(op['box'])
                if not src.is_relative_to(work) or not src.is_file():continue
                with Image.open(src) as im:
                    if tuple(op['size'])!=im.size:continue
                    crop=im.crop(box).convert('RGB');crop.thumbnail((1400,1400));sig=(crop.size,hashlib.sha256(crop.tobytes()).hexdigest())
                if src in viewed and viewed[src][1]!=box and sig!=known[src]['signature']:
                    view,old=viewed.pop(src);fixes.append(dict(source=str(src.relative_to(work)),observed_call=view,recrop_call=z['call'],old_box=old,new_box=box))
                known[src]=dict(box=box,signature=sig)
    return fixes
def diagnose(k,m):
    d=O/k/m
    event=rows(d)
    assert event[0]['initial_files']==['paper.pdf'] and event[0]['tools']==contract['tools']
    s=score(k,d);hist=[];ungrounded=[];scan=None;page_render=None;errors=[];acts=[];url_searches=[]
    tools=[z for z in event if z['event']=='tool']
    for z in tools:
        a=z.get('args') or {};res=z.get('result') or {};n=z['name'];c=z['call']
        good=not res.get('error') and res.get('exit',0)==0 and res.get('ok',True)
        if not good:errors.append(c)
        canon=(n,json.dumps(a,sort_keys=True))
        acts.append(canon)
        urls=[]
        if n=='web_search':
            for q in a.get('queries',[]):
                for u in re.findall(r'https?://[^\s"\x27<>]+',q):
                    if not any(u in h for h in hist):url_searches.append(dict(call=c,url=u))
        if n=='web_fetch':urls.append(a.get('url',''))
        if n=='bash':
            ops=res.get('image_ops',[]);cmd=a.get('command','')
            urls.extend(x['url'] for x in ops if isinstance(x,dict) and x.get('kind')=='curl')
            if not urls and re.search(r'\bcurl\b',cmd):
                urls.extend(re.findall(r'https?://[^\s\x27"<>]+',cmd))
            for ix,op in enumerate(ops):
                if not isinstance(op,dict):continue
                kind=op.get('kind');argv=op.get('argv',[])
                if scan is None and good and re.search(r'figure|fig[.\\]|图注|caption',cmd,re.I):
                    if (kind=='pdf.full_text' and Path(op.get('file','')).name=='paper.pdf') or (kind=='pdftotext' and '-f' not in argv and '-l' not in argv):
                        scan=(c,ix)
                if page_render is None and ((kind in ('pdf.render','pdf.clip') and Path(op.get('pdf','')).name=='paper.pdf') or (kind=='pdftoppm' and any(Path(v).name=='paper.pdf' for v in argv))):page_render=(c,ix)
            if page_render is None and 'paper.pdf' in cmd and re.search(r'\bpdftoppm\b|\.get_pixmap\(',cmd) and good:page_render=(c,10000)
            if scan is None and good and re.search(r'figure|fig\\\.|caption',cmd,re.I) and re.search(r'(?im)^\s*(?:p\.|page\s+)\d+',res.get('stdout','')) and re.search(r'enumerate\(doc|range\(len\(',cmd):
                scan=(c,10001)
        for u in urls:
            if u and not any(u in x for x in hist):ungrounded.append(dict(call=c,url=u))
        if n in ('web_search','web_fetch') and good:hist.append(z['reply'])
    handoff=s['explicit_handoff'];art=s['artifact']
    valid=bool(art and art['slides']==1 and art['pptx_validation'].get('success') and art['pptx_validation'].get('process_exit')==0 and any(any(p.strip() for p in shape['paragraphs']) for shape in art['editable_shapes']))
    views=[v for v in s['views'] if any(x['event']=='assistant' and x['step']>v['step'] for x in event)]
    final=bool(valid and any(v['file_sha256']==art['sha256_preview'] and Path(v['path']).name=='cover_preview.png' for v in views))
    recrops=[z for z in s['renders'] if z.get('pixels_changed') and z.get('prior_preview_view_calls') and any(a['call']>max(z['prior_preview_view_calls']) and a['call']<z['call'] for a in s['crop_events'])]
    patches=[z for z in s['renders'] if z['name'].endswith('patch_commands') and z.get('pixels_changed') and z.get('prior_preview_view_calls')]
    asset_fixes=verified_asset_recrops(d,event)
    retries=[dict(call=c,next_same_tool_success=any(z['call']>c and z['name']==tools[c-1]['name'] and not z['result'].get('error') and z['result'].get('ok',True) and z['result'].get('exit',0)==0 for z in tools)) for c in errors]
    return dict(model=m,paper=k,content_audit=content_audit(k,art),picture_geometry=picture_geometry(d) if art else [],valid_files=valid,explicit_handoff=handoff,valid_autonomous_delivery=valid and handoff,final_preview_reviewed=final,turns=s['turns'],tool_counts={t['function']['name']:s['tools'].get(t['function']['name'],0) for t in contract['tools']},first_render_success=s['first_render']['accepted_and_rendered'] if s['first_render'] else None,caption_scan_before_page_render=(bool(scan and scan<page_render) if page_render else None),caption_scan=scan,first_page_render=page_render,all_crops_after_same_page_view=all(x['confirmed_before_crop'] for x in s['crop_events']) if s['crop_events'] else None,crop_events=s['crop_events'],zero_ungrounded_urls=not ungrounded and not url_searches,all_fetch_and_download_urls_grounded=not ungrounded,ungrounded_urls=ungrounded,previously_unseen_urls_in_search_queries=url_searches,tool_errors=errors,recovery_after_error=(None if not errors else (valid and handoff) or all(x['next_same_tool_success'] for x in retries)),retry_evidence=retries,repeated_identical_call_three_times=any(acts[i]==acts[i+1]==acts[i+2] for i in range(len(acts)-2)),visual_self_correction=bool(patches or recrops or asset_fixes),asset_recrops_after_view=asset_fixes,slide_self_correction=bool(patches or recrops),corrective_calls=sorted({v['call'] for v in patches+recrops}|{v['recrop_call'] for v in asset_fixes}),stop=s['stop'],completion_tokens=s['completion_tokens'],trajectory=s['trajectory'],artifact=art,last_assistant_text=s['last_assistant_text'])
def draw(models):
    width,height=1040,585;margin=22;left=200;top=100
    board=Image.new('RGB',(left+3*(width+margin)+margin,top+4*(height+margin)+margin),'#edf0f2');pen=ImageDraw.Draw(board)
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',32)
    for j,m in enumerate(models):pen.text((left+width//2+j*(width+margin),top//2),m,anchor='mm',font=font,fill='#243640')
    for i,k in enumerate(P['cases']):
        y=top+i*(height+margin);pen.text((16,y+height//2),k,anchor='lm',font=font,fill='#243640')
        for j,m in enumerate(models):
            x=left+j*(width+margin);p=O/k/m/'cover_preview.png'
            if p.exists():
                im=ImageOps.contain(Image.open(p).convert('RGB'),(width,height));board.paste(im,(x+(width-im.width)//2,y+(height-im.height)//2))
            else:
                pen.rectangle((x,y,x+width,y+height),fill='#ffffff');pen.text((x+width//2,y+height//2),'No preview delivered',anchor='mm',font=font,fill='#596873')
    board.save(O/'cover-comparison-pure-pdf.png')
def main():
    models=['base',*json.loads((O.parent/'arms.json').read_text())];summary={m:{k:diagnose(k,m) for k in P['cases']} for m in models}
    from loss_chart import plot
    plot(O.parent)
    (O/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));draw(models)
if __name__=='__main__':main()
