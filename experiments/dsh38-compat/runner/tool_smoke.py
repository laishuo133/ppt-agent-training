import json
import tempfile
from pathlib import Path
from PIL import Image
import pymupdf
from controls import *
from evaluate import bash, DuplicateGuard,E
from public_web import start_assets,TRIALS,fetch

with tempfile.TemporaryDirectory(dir=E.parent) as tmp:
    root=Path(tmp);w=root/'work';w.mkdir();obs=root/'observations';obs.mkdir()
    paper=w/'paper.pdf'
    with pymupdf.open() as doc:
        for i in range(3):
            page=doc.new_page()
            page.insert_text((30,50),'Generic smoke fixture: https://example.org/')
            page.insert_text((30,240),f'Fig. {i+1}. Example diagram on this page.')
            page.insert_text((30,810),'Full footer and author affiliation')
        doc.save(paper)
    g=Grounding(paper);pages=Pages(paper)
    net=start_assets();TRIALS[g.cap]=g
    try:
        def run(command):
            g.submitted('bash',{'command':command})
            r,reply=bash(w,{'command':command},g)
            pages.track(r['image_ops'])
            return r,reply
        r,text=run('pdf-inspect paper.pdf')
        assert r['exit']==0 and all(s in text for s in ['Pages: 3','Full footer and author affiliation','p.1','p.2','p.3']) and 'Warning' not in text,text
        r,text=run('pdf-inspect paper.pdf --render 2 --dpi 144 --out pages/p2.png')
        assert r['exit']==0 and '(1190, 1684)' in text,text
        src=w/'pages/p2.png';original=sha(src.read_bytes())
        gridded,snap=observation(src,obs,pages)
        assert snap['grid'] and snap['page']==2 and sha(src.read_bytes())==original
        r,_=run("python3 -c \"from PIL import Image; Image.open('pages/p2.png').crop((0,0,900,1000)).save('crop.png')\"")
        assert r['exit']==0 and not observation(w/'crop.png',obs,pages)[1]['grid']
        (w/'cover_preview.png').write_bytes(src.read_bytes())
        assert not observation(w/'cover_preview.png',obs,pages)[1]['grid']
        for name,a in [('web_fetch',{'url':'https://example.invalid/guess'}),('bash',{'command':'curl https://example.invalid/guess'}),('bash',{'command':"python3 -c \"import requests;requests.get('https://example.invalid/guess')\""})]:
            try:g.submitted(name,a)
            except Ungrounded:pass
            else:raise AssertionError(name)
        for library in ('requests','urllib.request'):
            start=len(g.audit)
            c="import "+library+";u='https://'+''.join(['made','up','.invalid'])+'/';"
            c+= "print(requests.get(u).status_code)" if library=='requests' else "print(urllib.request.urlopen(u).status)"
            run('python3 -c "'+c+'"')
            assert any(not op['allowed'] for op in g.audit[start:]),g.audit[start:]
        for client in ("curl -fsSL https://example.org/","python3 -c \"import requests;print(requests.get('https://example.org/').status_code)\"","python3 -c \"import urllib.request;print(urllib.request.urlopen('https://example.org/').status)\""):
            r,reply=run(client);assert r['exit']==0 and ('Example Domain' in reply or '200' in reply),reply
        for period in (2,3):
            guard=DuplicateGuard()
            for i in range(2*period):guard.check('bash',{'command':str(i%period)},None,False)
            assert guard.why=='cycle_'+str(period)
        guard=DuplicateGuard();guard.empty=2
        assert guard.check('web_search',{'queries':['different']},None,False) and guard.why=='empty_search_limit'
        out=dict(passed=True,full_page_and_all_captions=True,render_dimensions=snap['size'],grid_source_unchanged=True,preview_grid=False,crop_grid=False,grounded_clients=['curl','requests','urllib'],blocked_clients=['web_fetch','curl','requests','urllib'],no_ungrounded_transfers=not any(x['executed'] and not x['allowed'] for x in g.audit),cycles=[2,3],empty_search_limit=2,network_audit=g.audit)
        (E/'sandbox-smoke.json').write_text(json.dumps(out,indent=2));print('sandbox smoke passed')
    finally:
        net.shutdown();net.server_close();TRIALS.pop(g.cap)
