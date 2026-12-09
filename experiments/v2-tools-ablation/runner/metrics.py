from pathlib import Path
from collections import Counter
from functools import lru_cache
import base64, hashlib, json, re, subprocess, zipfile, zlib
from xml.etree import ElementTree as E
import numpy as np
import pymupdf
from PIL import Image,ImageChops
from evaluate import O,P,digest

def rows(d):
    return [json.loads(line) for line in (d/'trajectory.jsonl').read_text().splitlines()]
def fp(im):
    return np.array(im.convert('L').resize((64,80),Image.Resampling.LANCZOS),dtype=float)
@lru_cache(None)
def reference(key):
    with pymupdf.open(O.parents[2]/'qwen38-stage2'/'papers'/(key+'.pdf')) as d:
        return [(fp(p.get_pixmap(matrix=pymupdf.Matrix(1.5,1.5)).pil_image()),p.rect.width/p.rect.height) for p in d]
def page_match(key,arr,sz):
    errors=[]
    for i,(r,ratio) in enumerate(reference(key),1):
        if abs(sz[0]/sz[1]/ratio-1)>.055:continue
        denom=np.maximum(255-r,255-arr).sum()
        error=np.abs(r-arr).sum()/max(1,denom); errors.append((error,i))
    errors.sort()
    if not errors:return None
    err,i=errors[0]
    return i if err<.27 and (len(errors)<2 or errors[1][0]-err>.035) else None

ns={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
def content_file(d):
    deck=d/'cover.pptx';png=d/'cover_preview.png'
    if not deck.is_file() or not png.is_file():return None
    val=subprocess.run([str(Path.home()/'.dsh/bin/officecli'),'validate',str(deck),'--json'],capture_output=True,text=True)
    try:valid=json.loads(val.stdout)
    except ValueError:valid={'exit':val.returncode,'output':val.stdout[-600:]}
    valid['process_exit']=val.returncode
    if not zipfile.is_zipfile(deck):return None
    with zipfile.ZipFile(deck) as z:
        slides=sorted(n for n in z.namelist() if re.fullmatch('ppt/slides/slide[0-9]+.xml',n))
        shapes=[];pics=[]
        for s in slides:
            tree=E.fromstring(z.read(s))
            for sp in tree.findall('.//p:sp',ns):
                name=sp.find('./p:nvSpPr/p:cNvPr',ns).get('name')
                paras=[''.join(n.text or '' for n in p.findall('.//a:t',ns)) for p in sp.findall('./p:txBody/a:p',ns)]
                shapes.append(dict(shape=name,paragraphs=paras))
            for pic in tree.findall('.//p:pic',ns):
                pics.append(pic.find('p:nvPicPr/p:cNvPr',ns).get('name'))
    with Image.open(png) as im:size=im.size;im.verify()
    return dict(pptx=str(deck.relative_to(O)),preview=str(png.relative_to(O)),sha256_pptx=digest(deck.read_bytes()),sha256_preview=digest(png.read_bytes()),image_size=size,slides=len(slides),pictures=pics,editable_shapes=shapes,pptx_validation=valid)
def score(key,d):
    r=rows(d);tools=[x for x in r if x['event']=='tool'];end=r[-1];assert end['event']=='end',d
    views=[];ops=[];renders=[];prev_by_target={};seen_full={};known_inputs={}
    for x in tools:
        call=x['call'];step=x['step'];a=x['args'] or {};n=x['name'];sn=x.get('snapshot');res=x.get('result') or {}
        if n=='read_image' and sn:
            with Image.open(d/(sn.get('clean_observation') or sn['observation'])) as im:pg=sn.get('page') or page_match(key,fp(im),im.size)
            if pg:seen_full.setdefault(pg,[]).append((step,call))
            views.append(dict(step=step,call=call,full_page_match=pg,**sn))
        if n=='bash':
            # A successful command can suppress the probe on stderr. Recover a clip
            # only from an unambiguous single-page operation with its printed dimensions.
            command=a.get('command','')
            if not res.get('image_ops') and res.get('exit')==0 and '2>/dev/null' in command:
                page_index=re.search(r'page = doc\[(\d+)\]',command)
                rect=re.search(r'clip = pymupdf.Rect\(([\d., ]+)\)',command)
                saved=re.fullmatch(r'saved fig\d+ (\d+) (\d+)',res.get('stdout','').strip())
                if page_index and rect and saved and 'get_pixmap(dpi=300, clip=clip)' in command:
                    pg=int(page_index[1])+1
                    prior=[cid for viewed,cid in seen_full.get(pg,[]) if viewed<step]
                    ops.append(dict(step=step,call=call,kind='pdf.clip',source_page=pg,identification='single-page command, successful save and logged raster dimensions; stderr suppressed by command',source=None,box=[float(n) for n in rect[1].split(',')],prior_same_page_read_calls=prior,confirmed_before_crop=bool(prior)))
            for op in res.get('image_ops',[]):
                if not isinstance(op,dict):continue
                kind=op['kind'];cwd=Path(op.get('cwd',d/'work'))
                if kind=='pdf.save':
                    known_inputs[str((cwd/op['file']).resolve())]=op['page'];continue
                if kind not in ('pdf.clip','PIL.crop'):continue
                if kind=='pdf.clip':
                    pg=op['page'];method='instrumented PDF page'
                else:
                    fp_blob=op.get('source_fingerprint_64x80')
                    pg=page_match(key,np.frombuffer(zlib.decompress(base64.b64decode(fp_blob)),dtype=np.uint8).reshape(80,64).astype(float),op['size']) if fp_blob else None
                    method='full-page pixel comparison' if pg else None
                    if pg is None and op.get('file'):
                        pg=known_inputs.get(str((cwd/op['file']).resolve()));method='instrumented raster source' if pg else None
                prior=[call_id for viewed_step,call_id in seen_full.get(pg,[]) if viewed_step<step]
                ops.append(dict(step=step,call=call,kind=kind,source_page=pg,identification=method,source=op.get('file'),box=op.get('box',op.get('clip')),prior_same_page_read_calls=prior,confirmed_before_crop=bool(prior)))
        if n.endswith(('render_slide','patch_commands')):
            target=(a.get('workspace_dir','.'),a.get('output_path',''));prev=prev_by_target.get(target)
            failure=res.get('error')
            cf=res.get('commands_failed')
            if cf is None and failure:
                mat=re.search(r'(\d+) failed(?:[,\s]|$)',failure);cf=int(mat[1]) if mat else None
            checks=dict(step=step,call=call,name=n,schema_valid=x['schema_valid'],text_runs_conflict=bool(failure and ('text or runs' in failure)),commands_failed=cf,issues_count=len(res['issues']) if 'issues' in res else None,issues=res.get('issues'),error=failure,preview=sn)
            checks['accepted_and_rendered']=bool(sn and res.get('ok') and x['schema_valid'] and cf==0)
            if prev and sn:
                prior=[v['call'] for v in views if v['step']<step and v['file_sha256']==prev['file_sha256']]
                with Image.open(d/prev['observation']) as a0, Image.open(d/sn['observation']) as a1:
                    changed=a0.size!=a1.size or ImageChops.difference(a0.convert('RGB'),a1.convert('RGB')).getbbox() is not None
                checks.update(prior_preview_view_calls=prior,previous_sha256=prev['file_sha256'],png_hash_changed=prev['file_sha256']!=sn['file_sha256'],pixels_changed=changed)
            if sn:prev_by_target[target]=sn
            renders.append(checks)
    first=next((x for x in renders if x['name'].endswith('render_slide')),None)
    final=next((x['message'] for x in reversed(r) if x['event']=='assistant'),{})
    handoff=not bool(final.get('tool_calls')) and bool(re.search(r'cover\.pptx',final.get('content') or '',re.I))
    origin_diag=(d/'artifact-origin.json').exists()
    art=content_file(d) if not origin_diag else None
    summary={}
    if art:
        s=art['sha256_preview']
        summary['final_preview_read']=any(v['file_sha256']==s and any(rr['preview'] and rr['preview']['file_sha256']==s and rr['step']<v['step'] for rr in renders) for v in views)
    return dict(explicit_handoff=bool(art and handoff),last_assistant_text=final.get('content'),trajectory=str((d/'trajectory.jsonl').relative_to(O)),turns=sum(x['event']=='assistant' for x in r),stop=end.get('stop'),completion_tokens=end.get('completion_tokens'),tools=dict(Counter(x['name'] for x in tools)),first_three=[dict(step=x['step'],name=x['name'],args=x['args']) for x in tools if x['step']<=3],end_reported_cover=end.get('has_cover'),first_render=first,renders=renders,views=views,crop_events=ops,artifact=art,**summary)
