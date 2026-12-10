import json,shutil,tempfile,zipfile
from pathlib import Path
import pymupdf
from PIL import Image,ImageDraw
from evaluate import bash,E
from public_web import start_assets,TRIALS
from controls import Grounding,Ungrounded
from edge import Edges
from metrics import rows
checks={}
with tempfile.TemporaryDirectory(dir=E.parent) as tmp:
    w=Path(tmp)
    allow='https://www.python.org/static/community_logos/python-logo.png'
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((30,50),allow)
        pdf.save(w/'paper.pdf')
    g=Grounding(w/'paper.pdf')
    for name,color in [('light','#ffffff'),('dark','#142533')]:
        (w/(name+'.svg')).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 210"><text x="40" y="125" font-family="Arial" font-size="72" fill="{color}">Alpha</text></svg>')
    im=Image.new('RGB',(480,240),'white')
    ImageDraw.Draw(im).rectangle((40,40,439,199),fill='#233444')
    for ext in ('png','jpg','webp'):im.save(w/('mark.'+ext))
    with zipfile.ZipFile(w/'set.zip','w') as z:
        z.write(w/'mark.png','mark.png')
        z.write(w/'dark.svg','brand/logo-color.svg')
    (w/'404.png').write_text('<html>404 File not found</html>')
    def run(name,source,options=''):
        cmd=f"fetch-asset {source} --out out/{name}.png --width 1000 {options}"
        g.submitted('bash',dict(command=cmd))
        r,text=bash(w,dict(command=cmd),g)
        assert r['exit']==0 and 'Warning' not in text,text
        with Image.open(w/'out'/(name+'.png')) as result:
            assert result.mode=='RGBA' and result.width==1000 and result.getchannel('A').getbbox()
            a=result.getchannel('A').getextrema()
            if name in ('light','dark','auto'):
                assert a==(0,255) and ('light-on-transparent' if name=='light' else 'dark-on-transparent') in text
                assert 200<result.height<600
            if name in ('png','manual'):assert result.height==400
            checks[name]=dict(reply=text,alpha_range=a,op=r['image_ops'][-1])
        print(name,text[:150],flush=True)
    for name in ('dark','light'):run(name,name+'.svg')
    for ext in ('png','jpg','webp'):run(ext,'mark.'+ext)
    run('auto','set.zip')
    run('manual','set.zip','--entry mark.png')
    assert checks['auto']['op']['entry']=='brand/logo-color.svg'
    r,text=bash(w,dict(command='fetch-asset 404.png --out bad.png'),g)
    assert r['exit']!=0 and 'HTML' in text and not (w/'bad.png').exists()
    checks['html_rejected']=text
    net=start_assets()
    TRIALS[g.cap]=g
    try:
        try:g.submitted('bash',dict(command='fetch-asset https://example.invalid/a.svg --out bad.png'))
        except Ungrounded:checks['literal_denied']=True
        else:raise AssertionError()
        r,_=bash(w,dict(command='u=https://example.invalid/a.svg; fetch-asset "$u" --out bad.png'),g)
        assert r['exit'] and not g.audit[-1]['allowed'] and not (w/'bad.png').exists()
        checks['dynamic_denied']=True
        run('grounded',allow)
        assert any(op['executed'] for op in g.audit) and not any(op['executed'] and not op['allowed'] for op in g.audit)
    finally:
        net.shutdown();net.server_close();TRIALS.pop(g.cap)
    target=E/'smoke-examples';target.mkdir(exist_ok=True)
    old=E.parents[1]/'qwen38-bench20-base-vs-v2'/'eval/normal'
    for i,f in enumerate(sorted(old.glob('*/v2-step78-tools-think/work/**/*.svg'))):
        shutil.copyfile(f,w/'fixture.svg')
        run('fixture'+str(i),'fixture.svg')
    for f in (w/'out').glob('*.png'):shutil.copyfile(f,target/f.name)
    edge=Edges('fpn')
    ops=[op for t in rows(old/'fpn/v2-step78-tools-think') if t.get('name')=='bash' for op in t['result'].get('image_ops',[]) if op.get('kind')=='PIL.crop']
    hints=[edge.observe('bash',dict(image_ops=[op])) for op in ops[:4]]
    assert hints==[False,False,True,True]
    edge.observe('mcp__officecli_ppt__render_slide',{})
    assert not edge.observe('bash',dict(image_ops=ops))
    (E/'edge-smoke.json').write_text(json.dumps(dict(passed=True,hints=hints)))
    (E/'asset-tool-smoke.json').write_text(json.dumps(dict(passed=True,unexpected_errors=0,renderer='resvg-py 0.5.0',checks=checks,audit=g.audit),indent=2))
