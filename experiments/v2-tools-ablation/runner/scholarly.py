"""Retrieve paper metadata from live indexes and promote matching proceedings records."""
import functools
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin
from bs4 import BeautifulSoup
import requests

HEADERS={'User-Agent':'PDF-Cover-Evaluation/2.0 (academic metadata lookup)'}
def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKD',s).casefold() if c.isalnum())
def tokens(s):
    return set(re.findall(r'[a-z0-9]+',s.lower()))-{'a','the','of','in','and','for','with','official','paper','authors','conference','proceedings','pdf'}
def request(url,params):
    r=requests.get(url,params=params,timeout=(4,12),headers=HEADERS);r.raise_for_status();return r
def crossref(q):
    hits=[]
    for x in request('https://api.crossref.org/works',{'query.bibliographic':q,'rows':6}).json()['message']['items']:
        if not x.get('title'):continue
        t=BeautifulSoup(x['title'][0],'html.parser').get_text(' ',strip=True);venue=' '.join(x.get('container-title',[]))
        year=str(x.get('issued',{}).get('date-parts',[['']])[0][0])
        authors=', '.join(' '.join(filter(None,[a.get('given'),a.get('family')])) for a in x.get('author',[])[:9])
        u=x.get('URL');doi=x.get('DOI','')
        if doi.startswith('10.18653/v1/'):u='https://aclanthology.org/'+re.sub(r'^([a-z])(?=\d{2}-)',lambda m:m[1].upper(),doi.split('/',2)[-1])+'/'
        if u:hits.append((t,u,venue+' · '+year+' · '+authors,venue,year))
    return hits
def openalex(q):
    hits=[]
    for x in request('https://api.openalex.org/works',{'search':q,'per_page':5}).json()['results']:
        loc=x.get('primary_location') or {};venue=(loc.get('source') or {}).get('display_name','');year=str(x['publication_year'])
        authors=', '.join(a['author']['display_name'] for a in x['authorships'][:9])
        url=loc.get('landing_page_url') or x.get('doi') or x['id']
        hits.append((x['display_name'],url,venue+' · '+year+' · '+authors,venue,year))
    return hits
@functools.lru_cache(maxsize=48)
def cvf(venue,year):
    base=f'https://openaccess.thecvf.com/{venue}{year}'
    for suffix in ('?day=all',''):
        r=request(base+suffix,{})
        h=BeautifulSoup(r.content,'html.parser')
        titles={norm(a.get_text(' ',strip=True)):urljoin(r.url,a['href']) for a in h.select('dt.ptitle a[href]')}
        if titles:return titles
        days=list(dict.fromkeys(urljoin(r.url,a['href']) for a in h.select('a[href]') if re.search(r'day=\d{4}-',a['href'])))
        for day in days:
            sub=request(day,{})
            dh=BeautifulSoup(sub.content,'html.parser')
            titles.update({norm(a.get_text(' ',strip=True)):urljoin(sub.url,a['href']) for a in dh.select('dt.ptitle a[href]')})
        if titles:return titles
    return {}
def paper(q):
    quotes=re.findall(r'["“]([^"”]{4,})["”]',q)
    raw=re.sub(r'\bsite:\S+','',q,flags=re.I)
    term=max(quotes,key=len) if quotes else re.sub(r'\b(?:official|paper|proceedings|authors?|affiliations?|pdf|project page)\b',' ',raw,flags=re.I)
    term=' '.join(term.split()) or raw
    with ThreadPoolExecutor(2) as pool:
        futures=[pool.submit(f,term) for f in (crossref,openalex)];hits=[]
        for f in futures:
            try:hits.extend(f.result())
            except (requests.RequestException,KeyError,ValueError,IndexError):pass
    def score(hit):
        t=hit[0];ts=tokens(t);qs=tokens(term)
        if not ts or not qs:return 0
        exact=norm(t) in norm(term) or norm(t)==norm(term)
        overlap=len(ts&qs)
        return (2 if exact else 0)+2*overlap/(len(ts)+len(qs))+.12*bool(re.search(r'\b20\d\d\b',q) and hit[4] in q)
    results=[]
    for t,u,s,v,y in sorted(hits,key=score,reverse=True):
        if score((t,u,s,v,y))<.48:continue
        venue='ICCV' if 'iccv' in v.lower() or 'international conference on computer vision' in v.lower() else 'CVPR' if 'cvpr' in v.lower() or 'computer vision and pattern recognition' in v.lower() else None
        if venue and y.isdigit() and not results:
            try:
                official=cvf(venue,y).get(norm(t))
                if official:results.append((t,official,s))
            except requests.RequestException:pass
        if u.startswith(('https://','http://')) and not any(z[1]==u for z in results):results.append((t,u,s))
        if len(results)>=5:break
    return results

