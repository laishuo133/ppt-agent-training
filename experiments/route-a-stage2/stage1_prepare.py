"""Prepare one paper for Stage 2 using PyMuPDF, Pillow and NumPy.

Run: python stage1_prepare.py paper.pdf workspace [--asset-pack pack] [--fetch-web]
Optional pack/manifest.json is a JSON list with records like
{"path": "institution.png", "kind": "logo", "caption": "Supplied university mark"}.
Use kind "portrait" for faces. Supply provenance-checked captions.
An empty venue means the first page gave no explicit publication venue and year.
The extractor returns fewer than three figures if the source has fewer usable
captioned figures. Duplicate crops and tables are never used to fill a quota.
Image-only papers require Tesseract English data accessible to PyMuPDF.
"""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

CAPTION = re.compile(r"^\s*(?:Figure|Fig\.)\s*(\d+[a-z]?)\s*[:.｜|–—]\s*", re.I)
TABLE = re.compile(r"^\s*(?:Table|Tab\.)\s*[\dIVX]+\s*[:.]", re.I)
VENUES = r"ICLR|ICML|NeurIPS|NIPS|CVPR|ICCV|ECCV|AAAI|ACL|EMNLP|NAACL|SIGGRAPH|KDD|IJCAI|AISTATS|COLT|SIGIR|MICCAI|ICRA|IROS|SIGMOD|ICSE"
VENUE_TAG = re.compile(rf"\b(?:({VENUES})\s*['’ -]?\s*(20\d\d)|(20\d\d)\s+({VENUES}))\b", re.I)


def get_venue(text):
    for line in text.splitlines():
        m = VENUE_TAG.search(line)
        if m and (re.search(r'published|proceedings|conference|symposium|annual meeting|copyright',line,re.I) or line.strip('() .:;')==m[0]) and not re.search(r'workshop|challenge|competition|dataset|benchmark|pretrain|winner|project|supplementary',line,re.I):
            return m[0]
    for paragraph in text.split('\n\n'):
        flat=' '.join(paragraph.split())
        m=re.search(r"(?:Proceedings of (?:the )?|Proceedings of Machine Learning Research.*?)(.{0,125}?(?:Conference|Meeting|Symposium).{0,120}?\b20\d\d\b)",flat,re.I)
        if m:return m[0]
    # ACL proceedings often place the venue and the dated copyright line in
    # separate PDF text blocks. Only bind a year within the bibliographic footer.
    flat=' '.join(text.split())
    acl=re.search(r'Proceedings of the [^.;]{0,80}?Annual Meeting of the Association for Computational Linguistics[^.;]{0,160}?\b(20\d\d)\b',flat,re.I)
    if acl:return 'ACL '+acl[1]
    return ""


def text_blocks(page,textpage=None):
    blocks=[]
    for b in page.get_text('dict',textpage=textpage,flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)['blocks']:
        if b['type']!=0:continue
        lines=[(''.join(s['text'] for s in l['spans']).strip(),pymupdf.Rect(l['bbox'])) for l in b['lines']]
        group=[]
        for txt,rect in lines:
            if group and (CAPTION.match(txt) or TABLE.match(txt)):
                blocks.append(group);group=[]
            if txt:group.append((txt,rect))
        if group:blocks.append(group)
    output=[]
    for lines in blocks:
        r=pymupdf.Rect(lines[0][1])
        for _,lr in lines[1:]:r |= lr
        output.append((r,' '.join(t for t,_ in lines),len(lines)))
    return output


def extract(page, blocks, graphic_boxes, cap, dpi):
    pos,text,_=cap
    w,h=page.rect.width,page.rect.height
    mid=w/2
    if pos.x1<mid+5:left,right=0,mid
    elif pos.x0>mid-5:left,right=mid,w
    else:left,right=0,w
    top=0
    for b,t,lines in blocks:
        if min(b.x1,right)-max(b.x0,left)<min(b.width*.5,55) or b.y1>pos.y0+1:continue
        prose=(lines>=2 and len(t)>105 and len(re.findall(r'\b[a-zA-Z]{3,}\b',t))>=15)
        if CAPTION.match(t) or TABLE.match(t) or prose:
            top=max(top,b.y1+0.8)
    bottom=pos.y0-1.5
    if bottom-top<43:return
    region=pymupdf.Rect(left+2,top,right-2,bottom)
    if region.is_empty:return
    # Plot primitives give vector graphs the same standing as embedded bitmaps.
    marks=[r for r in graphic_boxes if region.contains(r) and r.get_area()<region.get_area()*.99]
    clip=page.get_pixmap(matrix=pymupdf.Matrix(dpi/72,dpi/72),clip=region,colorspace=pymupdf.csRGB,alpha=False).pil_image()
    arr=np.asarray(clip.convert('L'))
    ink=arr<228
    # Retain the contiguous illustration above its caption; isolated running
    # heads or text before a substantial vertical gap must not enter the crop.
    active=np.flatnonzero(ink.sum(axis=1)>2)
    if not len(active):return
    gaps=np.where(np.diff(active)>max(52,dpi*.26))[0]
    if len(gaps):
        for j in gaps[::-1]:
            if active[-1]-active[j+1]>=150:
                ink[:active[j+1]]=False
                break
    ys,xs=np.where(ink)
    if not len(xs):return
    pad=max(3,round(dpi/55))
    box=(max(0,min(xs)-pad),max(0,min(ys)-pad),min(clip.width,max(xs)+1+pad),min(clip.height,max(ys)+1+pad))
    img=clip.crop(box)
    if min(img.size)<150:return
    if not marks and len(re.findall(r'\b\d+(?:\.\d+)?\b',' '.join(t for b,t,_ in blocks if region.contains(b))))>45:return
    return img


def sheet(entries, root):
    cw,ch=530,345
    cols=min(4,max(1,math.ceil(math.sqrt(len(entries)*ch/cw)))) if len(entries)>8 else min(2,max(1,len(entries)))
    out=Image.new('RGB',(cw*cols,ch*max(1,math.ceil(len(entries)/cols))),'#e9edf0')
    draw=ImageDraw.Draw(out)
    try:font=ImageFont.truetype('DejaVuSans.ttf',19)
    except OSError:font=ImageFont.load_default(size=19)
    for i,c in enumerate(entries):
        x,y=i%cols*cw,i//cols*ch
        draw.text((x+10,y+6),f"{Path(c['path']).name} | {c['width']}x{c['height']} | {c['aspect_ratio']:.2f}",fill='#14202a',font=font)
        with Image.open(root/c['path']) as src:
            rgba=src.convert('RGBA');thumb=Image.new('RGB',rgba.size,'white');thumb.paste(rgba,mask=rgba.getchannel('A'));thumb.thumbnail((cw-16,ch-42),Image.Resampling.LANCZOS)
            out.paste(thumb,(x+(cw-thumb.width)//2,y+34+(ch-40-thumb.height)//2))
    if not entries:draw.text((15,40),'No eligible figure candidates',fill='black',font=font)
    out.thumbnail((1400,1400),Image.Resampling.LANCZOS)
    out.save(root/'inputs/candidates.jpg',quality=93,subsampling=0)


def add_pack(pack, root):
    pack=Path(pack).resolve()
    records=json.loads((pack/'manifest.json').read_text())
    entries=[]
    for i,record in enumerate(records,1):
        if record['kind'] not in ('logo','portrait'):raise ValueError('Expected a logo or portrait')
        path=(pack/record['path']).resolve()
        if not path.is_relative_to(pack) or not path.is_file():raise ValueError('Invalid asset path')
        with Image.open(path) as src:
            im=src.convert('RGBA')
            dest=f"assets/ext-{i:02d}-{record['kind']}.png"
            im.save(root/dest)
            entries.append(dict(path=dest,page=None,width=im.width,height=im.height,aspect_ratio=round(im.width/im.height,4),caption=record.get('caption',''),kind=record['kind']))
    return entries


def prepare(pdf,root,dpi=225,pack=None,fetch_web=False):
    if not 200<=dpi<=250:raise ValueError('Use 200–250 DPI')
    root=Path(root);assets=root/'assets';inputs=root/'inputs'
    if assets.exists() and any(assets.iterdir()):raise FileExistsError(f'Output assets directory must be empty: {assets}')
    assets.mkdir(parents=True,exist_ok=True);inputs.mkdir(parents=True,exist_ok=True)
    found={}
    with pymupdf.open(pdf) as doc:
        first_page=doc[0]
        scanned=not first_page.get_text().strip()
        def read_page_text(page):
            if scanned and not page.get_text().strip():
                try:return page.get_textpage_ocr(dpi=230,language='eng',full=True)
                except RuntimeError as exc:raise RuntimeError('Image-only PDF: install Tesseract English language data or provide a searchable PDF.') from exc
            return None
        first_text=read_page_text(first_page)
        # Preserve every text block on page one, including low and multi-column footnotes.
        header='\n\n'.join(b[4].strip() for b in first_page.get_text('blocks',sort=True,textpage=first_text) if b[6]==0)
        (inputs/'paper_header.txt').write_text(header+'\n',encoding='utf8')
        for i in range(len(doc)):
            page=first_page if i==0 else doc[i]
            blocks=text_blocks(page,first_text if i==0 else read_page_text(page))
            captions=[b for b in blocks if CAPTION.match(b[1])]
            if not captions:continue
            graphic_boxes=[pymupdf.Rect(r) for kind,r in page.get_bboxlog() if kind in ('fill-image','fill-path','stroke-path','fill-shade')]
            for cap in captions:
                m=CAPTION.match(cap[1]);num=m[1]
                if num in found:continue
                image=extract(page,blocks,graphic_boxes,cap,dpi)
                if image is None:continue
                file=f'fig-{num}-p{i+1}.png'
                entry=dict(path='assets/'+file,page=i+1,width=image.width,height=image.height,aspect_ratio=round(image.width/image.height,4),caption=cap[1][:450],figure=num)
                found[num]=(entry,image)
    def priority(pair):
        c=pair[0]
        return (c['page']>3, not re.search(r'teaser|architectur|framework|overview|illustrat|pipeline|method|block',c['caption'],re.I),c['page'],int(re.match(r'\d+',c['figure'])[0]))
    selection=sorted(sorted(found.values(),key=priority)[:6],key=lambda x:(x[0]['page'],int(re.match(r'\d+',x[0]['figure'])[0])))
    entries=[]
    for c,im in selection:
        im.save(root/c['path']);entries.append(c)
    if pack:entries.extend(add_pack(pack,root))
    venue=get_venue(header)
    if fetch_web:
        from web_marks import add_web_marks
        entries.extend(add_web_marks(header,venue,root))
    manifest=dict(venue=venue,candidates=entries)
    (inputs/'candidates.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    sheet(entries,root)
    return manifest

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdf',type=Path);parser.add_argument('workspace',type=Path);parser.add_argument('--dpi',type=int,default=225)
    parser.add_argument('--asset-pack',type=Path,help='Directory with manifest.json, a list of path, kind (logo or portrait), and caption records')
    parser.add_argument('--fetch-web',action='store_true',help='Optionally retrieve evidence-backed conference and institution marks')
    args=parser.parse_args();print(json.dumps(prepare(args.pdf,args.workspace,args.dpi,args.asset_pack,args.fetch_web),ensure_ascii=False))
