"""Offline V3 authoring. Historical inputs are read-only; note generation is resumable."""
import collections, concurrent.futures, hashlib, json, random, re, shlex, sys
from pathlib import Path
from urllib.parse import urlsplit
import requests
from PIL import Image
root=Path(__file__).resolve().parents[1]
repo=Path('/Users/ldsmbp/AI/ppt-sft-traces')
original=repo/'dataset/train-pure-pdf-v2.jsonl'
rows=[json.loads(x) for x in original.open()]
meta={v['id']:v for v in json.loads((repo/'pure-pdf-abc/reports/case-index.json').read_text())}
degraded=json.loads((repo/'pure-pdf-abc/reports/degradations.json').read_text())
titles={k:v['title'] for k,v in meta.items()}
titles.update({v['id']:v['title'] for v in json.loads((repo/'pure-pdf-resilience-40/reports/overlap.json').read_text())['selected']})
def key(r):return r['images'][0].split('/')[2]
def calls(m):
    return [(t['function']['name'],json.loads(t['function']['arguments'])) for t in m.get('tool_calls',[])]
def dark(r):
    for m in r['messages']:
        for n,a in calls(m):
            if n.endswith('render_slide'):
                for c in a['commands']:
                    if c.get('type')=='slide':
                        h=c['props'].get('background','').lstrip('#')
                        return bool(re.fullmatch('[0-9a-fA-F]{6}',h) and sum(int(h[i:i+2],16) for i in (0,2,4))<280)
rng=random.Random(42)
eligible=lambda cat:[key(r) for r in rows if key(r) in meta and meta[key(r)]['category']==cat and meta[key(r)]['mode']=='single']
figure=rng.sample(eligible('B'),26)+rng.sample(eligible('C2'),9)
dark_ids=[key(r) for r in rows if key(r) in meta and meta[key(r)]['category']=='A' and dark(r)]
dark_selected=rng.sample(dark_ids,min(10,len(dark_ids)))
open_ids=set(figure+dark_selected)
scope=['下周组会','这次读书会','论文分享','课题组讨论','下次组会','组内报告','这周的文献讨论','学术交流']
opening=['我想用一张英文封面开场','请准备一页投影用的英文首页','想用单页英文标题页介绍这篇工作','需要一页可编辑的英文封面','麻烦准备英文开场页','请帮我做一张英文论文封面','开场要用一页英文幻灯片','帮我准备单页英文封面']
ending=['根据 paper.pdf 制作，交付 cover.pptx。','请读 paper.pdf，最后给我可编辑的 cover.pptx。','材料是 paper.pdf，文件请存成 cover.pptx。','请以 paper.pdf 为依据，做成 cover.pptx。','用 paper.pdf 就好，成品请命名为 cover.pptx。']
prefs={'A':['用字号和留白拉开层次，封面只排文字与几何线条','让完整题名成为视觉重点，配合简单几何形状排版','想要纯排版的开场，题名突出一些','不放图片，用字级和色块安排标题与署名'],'B':['请从正文挑一幅能解释研究思路的图','把论文里最能说明方法的示意图放在封面上','希望观众能从一张原文图看懂工作的大意','搭配论文自己的核心图，图内标签请留完整'],'C1':['能核实来源的会议或机构标识请配在署名附近','有可靠出处的话，请给会议或机构标识留个位置','封面上希望能看到与这篇论文对应的官方标识','可以用正式的会议或单位标识帮助听众辨认出处'],'C2':['核心图请从论文里选，再搭配来源可靠的标识','希望同时看到论文原图和能查到出处的官方标识','把原文示意图作为主图，再放一个经核实的会议或机构标识','请保留一幅原文图，也给有明确出处的标识留出空间']}
used=set()
open_set=set()
def user_prompt(i,r):
    k=key(r);old=r['messages'][1]['content'];rr=random.Random('user'+k)
    # The first eight resilience prompts are already open. Relax four adjacent paper-search tasks as well.
    if k in open_ids or 265<=i<277:
        open_set.add(k)
        if 265<=i<273 and old not in used:return old
        while True:
            s=rr.choice(scope)+'，'+rr.choice(opening)+'。'+rr.choice(ending)
            if s not in used:return s
    if k in meta:
        src=old.split('。'); cat=meta[k]['category']
        if len(src)>=3 and any(src[-2].startswith(t) for t in ['完成后给我','请保存为','交付 cover']):
            first='。'.join(src[:-3]).rstrip('。')
            p=prefs[cat]; deliver=['交付可编辑的 cover.pptx','文件名用 cover.pptx，我还要修改文字','请存成可以接着编辑的 cover.pptx','最后给我一份 cover.pptx','请以可编辑的 cover.pptx 收尾']
            for _ in range(24):
                s=first+'。'+rr.choice(p)+'。'+rr.choice(deliver)+'。'
                if s not in used:return s
            return '我准备分享《'+titles[k]+'》。'+s
    if old in used:return '这次要介绍《'+titles[k]+'》。'+old
    return old

def squash(s):return re.sub(r'\s+',' ',s).strip()
def compact(a,n):
    if n=='bash':return dict(description=a.get('description',''),command=a['command'][:2100],crop_boxes=re.findall(r'\.crop\(\s*(\([^)]{1,100}\))',a['command']))
    if n.endswith('render_slide'):
        brief=[]
        for c in a['commands']:
            p=c['props']
            if c.get('type')=='slide' or 'src' in p or p.get('name') in ('title','paper_title','venue','authors','affiliation'):
                brief.append({t:p[t] for t in ('name','background','src','x','y','width','height','size','align','text') if t in p})
        return brief[:12]
    return a
def instruction(n,a,content,prior,k):
    if not n:return '依据本轮原有验收描述和真实预览，指出具体视觉结果并结束交付 cover.pptx。'
    if n=='web_search':return '用本次自然查询里的论文或机构关键词说明要核实什么，不用网址当搜索词。'
    if n=='web_fetch':return '说明为何选前序结果已出现的这个链接、要核实什么，不能猜链接，也不要抄长网址。'
    if n=='read_image':return '说明本次打开的是哪幅图以及需要检查的具体区域，有上一步报告的尺寸时结合使用；看图前不要预判结果。'
    if n.endswith('render_slide'):
        if k in degraded:return '说明未核实的机构标识如何用文字署名止损，不猜链接，并结合真实命令描述具体版式。'
        return '结合这次画布、题名和主图位置说明构图；有实际搜索失败证据时先明确停止联网并用PDF或文字署名。'
    if n.endswith('patch_commands'):return '结合上一张预览的实际问题和本次更新的字段，指出具体微调而非重新规划。'
    cmd=a.get('command','')
    if 'pdftotext' in cmd and '-f 1' in cmd:return '依据当前用户要求说明先读完整首页的题名、作者、机构，检查页脚是否注明会议；不能提前透露未看到的信息。'
    if '.crop(' in cmd:return '根据已查看的整页与命令的实际裁框给出具体边界和去除图注的意图。原有描述指出重裁时写清边界如何调整。'
    if 'pdftoppm' in cmd:return '根据已知图注和实际页码说明为何整页渲染并先看图，避免盲裁。'
    if 'get_text(' in cmd and ('Figure' in cmd or 'fig' in cmd.lower()):return '用 fitz 一次扫描全篇 Figure/Fig. 图注及页码来选择主图，不逐页渲染。若上一轮官网检索无果或超时，明确停止检索，不猜 URL，以首页为准。'
    if 'curl' in cmd:return '说明只下载前面实际出现的素材链接，结合命令所获取的资源说明如何验图。'
    return '针对命令的实际操作和上一轮结果，说明具体判断或检查内容。'

model='qwen3.5:35b-a3b-q4_K_M'
def make_jobs():
    jobs=[]
    for i,r in enumerate(rows):
        k=key(r);u=user_prompt(i,r);assert u not in used;used.add(u); r['messages'][1]['content']=u
        hist='';imageinfo='';pageinfo='';first='';obs=iter(r['images']);rendered='';prev_decision=''
        for j,m in enumerate(r['messages']):
            if m['role']=='tool':
                hist=m['content']
                if not first:first=squash(hist)[:380]
            if m['role']=='user' and '<image>' in m['content']:
                p=next(obs)
                with Image.open(repo/p) as im:imageinfo=f'{im.width}×{im.height}'
                if 'cover_preview' not in hist and 'draft_preview' not in hist: pageinfo=imageinfo
            if m['role']!='assistant':continue
            cs=calls(m);n,a=cs[0] if cs else ('',{})
            excerpt=hist[:900]
            if n=='web_fetch':
                line=next((l for l in hist.splitlines() if a['url'] in l),None)
                if line:excerpt=line[:500]
            if n=='bash' and 'pdftoppm' in a.get('command',''):
                pg=re.search(r'-f\s+(\d+)',a['command'])
                if pg:
                    lines=[l for l in hist.splitlines() if re.match(r'(?:p\.|page\s*)'+pg[1]+r'\b',l,re.I)]
                    if lines:excerpt=lines[0][:500]
            evidence={'用户需求':u,'此前首页摘录':first,'最近工具返回':excerpt,'已看观察图像素':imageinfo,'已看素材页像素':pageinfo,'本轮原话':m.get('content','')[:620],'本轮实际动作':[(name,compact(args,name)) for name,args in cs],'上一轮行动说明':prev_decision[:200],'刚才的排版':rendered[:240]}
            rule=instruction(n,a,m.get('content',''),hist,k)
            if re.search('止损|未能|不再|不.*(?:网址|猜)|没有.*(?:结果|标识|官网)|直接以|放弃|无关|超时',m.get('content','')): rule+=' 说明实际失败以及立刻止损的替代动作，不猜网址。'
            if n.endswith('render_slide'):rendered=m.get('content','')
            if m.get('content'):prev_decision=m['content']
            jobs.append((k,j,evidence,rule))
    return jobs

def author(job):
    k,j,ev,rule=job
    save=root/'data-work'/k/f'{j:03}.json';save.parent.mkdir(exist_ok=True)
    if save.exists():return
    system='你撰写论文封面工具轨迹中的简短决策注释，供监督学习。只写本步开始前可以从证据知道的内容，第一人称自然中文，直接输出一到两句话，共25至70个Unicode字符，尽量40至55字。用真实动作、论文简称或可辨识的视觉特征体现上下文。英文全题过长则用短关键词。不要输出标签、编号、长网址、宿主机路径或套话。切勿提前引用本步将返回的结果；缺少证据不要声称确认成功。'
    prompt=json.dumps(ev,ensure_ascii=False)+'\n本步要求：'+rule
    for attempt in range(8):
        res=requests.post('http://127.0.0.1:11434/api/chat',json=dict(model=model,think=False,stream=False,messages=[dict(role='system',content=system),dict(role='user',content=prompt)],options=dict(temperature=.48,seed=100+j+attempt*39,num_predict=175,num_ctx=8192)),timeout=300)
        res.raise_for_status()
        t=res.json()['message']['content'].strip().strip('"“”')
        if 25<=len(t)<=70 and not re.search(r'\n|/Users/|https?://|source\.json|<think>|candidates\.jpg|reference\.png',t):
            save.write_text(json.dumps({'reasoning_content':t},ensure_ascii=False));return
        prompt=json.dumps(ev,ensure_ascii=False)+'\n'+rule+f' 上次有{len(t)}字符，请重写成40至55字的完整中文句子，英文长词组改用简称。'
    raise ValueError((k,j,t))
if __name__=='__main__':
    jobs=make_jobs()
    (root/'data-work/prompt-map.json').write_text(json.dumps({key(r):r['messages'][1]['content'] for r in rows},ensure_ascii=False,indent=2))
    (root/'data-work/open.json').write_text(json.dumps(dict(open=sorted(open_set),figure=figure,dark=dark_selected)))
    print('turns',len(jobs),'open',len(open_set),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        fs=[pool.submit(author,j) for j in jobs]
        for i,f in enumerate(concurrent.futures.as_completed(fs)):
            try:f.result()
            except Exception as e:print('retry needed',str(e)[:130],flush=True)
            if i%100==0:print('finished',i,flush=True)
