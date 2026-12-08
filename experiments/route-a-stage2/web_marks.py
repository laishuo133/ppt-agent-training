"""Retrieve optional marks grounded in first-page affiliations and an explicit venue."""
import hashlib
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlencode, urljoin, urlparse

import numpy as np
import requests
from PIL import Image

# Official raster marks with unambiguous institutional identity.
INSTITUTIONS = {
    "Google": ("https://www.google.com/images/branding/googlelogo/2x/googlelogo_color_272x92dp.png",),
    "University of Edinburgh": ("https://www.ed.ac.uk/themes/upstream/wpp_theme/images/logo.png",),
    "Cornell University": ("https://www.classe.cornell.edu/rsrc/Home/Internal/DesignDraftingServices/CommonLogos/Cornell_Seal_Black.png",),
    "Cornell Tech": (),
    "Facebook AI Research": (),
    "Microsoft Research": (),
    "Stanford University": (),
    "Massachusetts Institute of Technology": (),
}
MEETINGS = {
    "ACL": "https://{y}.aclweb.org/", "ICLR": "https://iclr.cc/Conferences/{y}",
    "CVPR": "https://cvpr.thecvf.com/Conferences/{y}", "ICCV": "https://iccv.thecvf.com/Conferences/{y}",
    "ICML": "https://icml.cc/Conferences/{y}", "NeurIPS": "https://neurips.cc/Conferences/{y}",
}
FULL_NAMES = {"ACL":"Association for Computational Linguistics", "ICLR":"International Conference on Learning Representations",
    "CVPR":"Computer Vision and Pattern Recognition", "ICCV":"International Conference on Computer Vision",
    "ICML":"International Conference on Machine Learning", "NeurIPS":"Neural Information Processing Systems"}
MAX_BYTES = 5_000_000

def entities(header, venue):
    # Keep narrative mentions of companies in the abstract out of the affiliations.
    front=re.split(r'(?im)^\s*(?:abstract\b|1\.?\s+introduction\b)',header)[0]
    affiliation_notes=[]
    for line in header[len(front):].splitlines():
        if (len(line)<220 and re.match(r'^\s*[\d*†‡]+\s*[A-Z]',line)
                and re.search(r'University|Institute|Research|Laborator|School|Department',line)):
            affiliation_notes.append(line)
    front='\n'.join([front,*affiliation_notes]).replace('ﬁ','fi').replace('ﬃ','ffi')
    names=[]
    for name in INSTITUTIONS:
        if re.search(r'(?<![a-z])'+re.escape(name)+r'\b',front,re.I):names.append(name)
    for line in front.splitlines():
        for piece in re.split(r'[,;|]|\s+and\s+',line.strip()):
            name=re.sub(r'^[\s\d*†‡]+|[\s\d*†‡.]+$','',piece)
            if re.fullmatch(r"(?:University of [A-Z][\w .’'-]+|[A-Z][\w .’'-]+ (?:University|Institute of Technology))",name) and 6<len(name)<85 and name not in names:
                names.append(name)
    result=[(n,'logo') for n in names[:5]]
    year=re.search(r'\b20\d{2}\b',venue)
    for abbr,long in FULL_NAMES.items():
        if year and (re.search(r'\b'+abbr+r'\b',venue,re.I) or long.lower() in venue.lower()):
            result.insert(0,(abbr+' '+year[0],'venue_logo'));break
    return result

def fetch(url):
    with requests.get(url,stream=True,timeout=(3.5,5),headers={'User-Agent':'PaperCover/1.0 (academic presentation preparation)'}) as res:
        res.raise_for_status()
        data=bytearray()
        for chunk in res.iter_content(65536):
            data.extend(chunk)
            if len(data)>MAX_BYTES:raise ValueError('response exceeds size limit')
        return bytes(data),res.url

class PageImages(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images=[]
    def handle_starttag(self,tag,attrs):
        d=dict(attrs)
        if tag=='img' and d.get('src'):self.images.append((d['src'],d.get('alt') or ''))

def sources(name,kind):
    if kind=='venue_logo':
        abbr,year=name.split()
        site=MEETINGS[abbr].format(y=year)
        data,landing=fetch(site)
        # Redirects to another year or a generic home page do not establish the edition.
        if year not in landing:return
        images=PageImages();images.feed(data.decode(errors='replace'))
        for path,alt in images.images:
            description=Path(urlparse(path).path).name+' '+alt
            if (re.search(r'logo|wordmark',description,re.I) and re.search(r'(?<![a-z])'+abbr+r'(?![a-z])',description,re.I) and
                not re.search(r'sponsor|partner',description,re.I)):
                yield urljoin(landing,path),landing
        return
    direct=INSTITUTIONS.get(name,())
    for url in direct:yield url,url
    if direct:return
    # Only exact entity labels with their own P154 logo. A successor or parent
    # organization's mark is not evidence for a historically named research lab.
    api='https://www.wikidata.org/w/api.php?'
    query=dict(action='wbsearchentities',search=name,language='en',format='json',limit=5)
    rows=json.loads(fetch(api+urlencode(query))[0]).get('search',[])
    exact=[row for row in rows if row.get('label','').casefold()==name.casefold()]
    if len(exact)!=1:return
    qid=exact[0]['id']
    item=json.loads(fetch('https://www.wikidata.org/wiki/Special:EntityData/'+qid+'.json')[0])['entities'][qid]
    for claim in item.get('claims',{}).get('P154',[]):
        if claim['rank']=='deprecated':continue
        filename=claim['mainsnak'].get('datavalue',{}).get('value')
        if not isinstance(filename,str):continue
        # Reject mismatched sub-brands even when an entity was renamed in Wikidata.
        words=re.findall('[a-z0-9]+', name.casefold())
        normalized=re.sub('[^a-z0-9]+',' ',filename.casefold())
        if not all(word in normalized.split() for word in words if word not in ('of','the','and')):continue
        from urllib.parse import quote
        page='https://commons.wikimedia.org/wiki/File:'+quote(filename)
        yield 'https://commons.wikimedia.org/wiki/Special:FilePath/'+quote(filename)+'?width=640',page

def quality(data):
    with Image.open(io.BytesIO(data)) as src:
        if src.format not in ('PNG','JPEG') or max(src.size)>8000 or src.width*src.height>12_000_000:
            raise ValueError('unsupported raster or dimensions')
        im=src.convert('RGBA')
    white=Image.new('RGBA',im.size,'white')
    white.alpha_composite(im)
    luminance=np.asarray(white.convert('L'))
    ink=luminance<197
    ys,xs=np.where(ink)
    if len(xs)<128:raise ValueError('insufficient contrast on white')
    left,right=int(xs.min()),int(xs.max())+1
    top,bottom=int(ys.min()),int(ys.max())+1
    if min(right-left,bottom-top)<32 or max(right-left,bottom-top)<120:
        raise ValueError('visible mark too small')
    contrast=float(ink[top:bottom,left:right].mean())
    if contrast<.018 or np.ptp(luminance)<55:raise ValueError('insufficient mark detail')
    return im,round(contrast,4)

def lookup(item):
    name,kind=item
    errors=[]
    try:
        for url,source_page in sources(name,kind):
            try:
                data,final=fetch(url)
                im,contrast=quality(data)
                return im,dict(entity=name,kind=kind,source_page=source_page,source_url=final,
                    download_sha256=hashlib.sha256(data).hexdigest(),contrast_fraction=contrast)
            except (ValueError,OSError,requests.RequestException) as exc:errors.append(str(exc)[:260])
    except (ValueError,OSError,KeyError,requests.RequestException) as exc:errors.append(str(exc)[:260])
    return None,dict(entity=name,kind=kind,reason=errors or ['no matching raster mark'])

def add_web_marks(header,venue,root):
    items=entities(header,venue);entries=[];attempts=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for im,record in pool.map(lookup,items):
            attempts.append(record)
            if im is None:continue
            slug=re.sub('[^a-z0-9]+','-',record['entity'].lower()).strip('-')
            path='assets/web-'+slug+'.png'
            im.save(root/path)
            record['path']=path
            entries.append(dict(kind=record['kind'],path=path,page=None,width=im.width,height=im.height,
                aspect_ratio=round(im.width/im.height,4),caption=record['entity']+' — '+record['kind'].replace('_',' ')))
    (root/'inputs/web-provenance.json').write_text(json.dumps(attempts,ensure_ascii=False,indent=2)+'\n')
    return entries
