import hashlib
import io
import re
import secrets
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

BLOCK = "Ungrounded URL blocked: this URL never appeared in paper.pdf or prior web_search results. Do not guess URLs; stop searching, rely on paper.pdf (or text-only venue/affiliation), and proceed directly to figure extraction or render_slide."
URL_RE = re.compile(r"""https?://[^\s<>"'`\[\]{}]+""", re.I)

def urls(text):
    result = set()
    for raw in URL_RE.findall(text):
        u = raw.rstrip('.,;:!?，。；')
        while u.endswith(')') and u.count(')') > u.count('('):
            u = u[:-1]
        if urlsplit(u).hostname:
            result.add(u)
    return result

class Ungrounded(ValueError):
    pass

class Grounding:
    def __init__(self, pdf):
        self.seen = set()
        self.cap = secrets.token_urlsafe(32)
        self.audit = []
        with pymupdf.open(pdf) as doc:
            for page in doc:
                self.seen.update(urls(page.get_text()))
        self.pdf_urls = sorted(self.seen)

    def check(self, url, source):
        allowed = url in self.seen
        self.audit.append(dict(url=url, source=source, allowed=allowed, executed=False))
        if not allowed:
            raise Ungrounded(BLOCK)

    def outgoing(self, url, source):
        self.check(url, source)
        self.audit[-1]['executed'] = True

    def submitted(self, name, args):
        if name == 'web_fetch':
            self.check(args['url'],name)
        if name == 'bash' and re.search(r'\bfetch-asset\b|\bcurl\b|\brequests\b|\burllib\b', args['command']):
            for url in sorted(urls(args['command'])):
                self.check(url, 'bash-literal')

def sha(data):
    return hashlib.sha256(data).hexdigest()

def fingerprint(im):
    return np.asarray(im.convert('L').resize((80,100),Image.Resampling.LANCZOS), dtype=float)

class Pages:
    def __init__(self, pdf):
        self.pdf = pdf
        self.known = {}
        self.excluded = set()
        self.references = None

    def track(self, ops):
        for op in ops:
            if not isinstance(op,dict) or op.get('kind') not in ('pdf.save','crop.save','poppler.save'):
                continue
            p = (Path(op['cwd'])/op['file']).resolve()
            if not p.is_relative_to(self.pdf.parent) or not p.is_file():
                continue
            key = sha(p.read_bytes())
            if op['kind']=='crop.save' or op.get('clip') is not None:
                self.excluded.add(key)
            elif (Path(op['cwd'])/op['pdf']).resolve() == self.pdf:
                self.known[key] = op['page']

    def identify(self, path, im, key):
        if (path.name.endswith('_preview.png') or re.fullmatch(r'(?:deck|cover)_(?:slide[1-9]\d*|overview)\.png',path.name)) or key in self.excluded:
            return None
        if key in self.known:
            return self.known[key]
        if min(im.size)<800:
            return None
        if self.references is None:
            with pymupdf.open(self.pdf) as doc:
                self.references = [(p.rect.width/p.rect.height, fingerprint(p.get_pixmap(matrix=pymupdf.Matrix(.6,.6)).pil_image())) for p in doc]
        actual = fingerprint(im)
        for page,(aspect,ref) in enumerate(self.references,1):
            if abs(im.width/im.height-aspect)>0.002:
                continue
            err=np.abs(actual-ref).sum()/max(1,np.maximum(255-ref,255-actual).sum())
            if err<.095:
                return page
        return None

def observation(path, directory, pages):
    raw=path.read_bytes()
    file_hash=sha(raw)
    with Image.open(io.BytesIO(raw)) as original:
        im=original.convert('RGB')
    size=im.size
    number=pages.identify(path,im,file_hash)
    clean=directory/('source-'+file_hash+path.suffix.lower())
    clean.write_bytes(raw)
    if number is not None:
        w,h=size
        d=ImageDraw.Draw(im,'RGBA')
        font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', max(13,round(max(w,h)/85)))
        def label(x,y,value,anchor):
            bounds=d.textbbox((x,y),str(value),font=font,anchor=anchor)
            d.rectangle(bounds,fill=(255,255,255,218))
            d.text((x,y),str(value),font=font,anchor=anchor,fill=(14,70,110,255))
        for x in range(0,w,100):
            d.line((x,0,x,h-1),fill=(32,97,160,105 if x%200==0 else 50),width=2 if x%200==0 else 1)
        for y in range(0,h,100):
            d.line((0,y,w-1,y),fill=(32,97,160,105 if y%200==0 else 50),width=2 if y%200==0 else 1)
        for x in range(0,w,200):
            px=min(x+3,max(3,w-d.textlength(str(x),font=font)-2))
            label(px,2,x,'lt'); label(px,h-2,x,'lb')
        for y in range(0,h,200):
            py=min(y+2,h-font.size-2)
            if y>0:label(2,py,y,'lt')
            label(w-2,py,y,'rt')
    im.thumbnail((1400,1400))
    buf=io.BytesIO();im.save(buf,format='PNG')
    blob=buf.getvalue()
    out=directory/(sha(blob)+'.png');out.write_bytes(blob)
    assert sha(path.read_bytes())==file_hash
    snap=dict(path=str(path.relative_to(pages.pdf.parent)),size=size,observation='observations/'+out.name,file_sha256=file_hash,grid=number is not None,page=number,clean_observation='observations/'+clean.name)
    return blob,snap
