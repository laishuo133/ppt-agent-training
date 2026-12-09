import json
from pathlib import Path
from public_web import search,get
from scholarly import norm
from bs4 import BeautifulSoup
import re
checks=[]
for q,t in [('"MobileNetV2: Inverted Residuals and Linear Bottlenecks"','MobileNetV2: Inverted Residuals and Linear Bottlenecks'),('"Mask R-CNN" ICCV 2017','Mask R-CNN'),('"Neural Machine Translation of Rare Words with Subword Units"','Neural Machine Translation of Rare Words with Subword Units')]:
    out=search([q]);matches=[]
    for title,url in re.findall(r'^- \[(.*?)\]\((https?://.*?)\) — ',out,re.M):
        if norm(title)!=norm(t):continue
        try:
            status,final,typ,raw=get(url)
            page=BeautifulSoup(raw,'html.parser');page_title=page.title.get_text(' ',strip=True) if page.title else ''
            citation=[n.get('content','') for n in page.select('meta[name=citation_title],meta[property="og:title"]')]
            match=status==200 and any(norm(t) in norm(v) for v in [page_title,*citation,page.get_text(' ',strip=True)[:6000]])
            matches.append(dict(url=url,status=status,final_url=final,page_title=page_title,citation=citation,match=match))
        except Exception as exc:matches.append(dict(url=url,error=str(exc),match=False))
        if matches[-1]['match']:break
    checks.append(dict(query=q,reply=out,verification=matches,passed=any(x['match'] for x in matches)))
    print(t,checks[-1]['passed'],flush=True)
path=Path(__file__).resolve().parents[1]/'eval/search-smoke.json'
path.write_text(json.dumps(checks,ensure_ascii=False,indent=2))
assert all(x['passed'] for x in checks)
