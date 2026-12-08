"""Ground numeric, tool and image claims in the unchanged V2 trace before release."""
import ast, collections, copy, hashlib, json, random, re, shlex
from pathlib import Path
from urllib.parse import urlsplit
from PIL import Image
import build
from build import repo,root,original,key,calls,meta,degraded
rows=list(map(json.loads,original.open()))
prompts=json.loads((root/'data-work/prompt-map.json').read_text())
build.titles.update({v['id']:v['title'] for v in json.loads((repo/'real-001-030/papers.json').read_text())})
samples={};received=set();errors=[];seen_notes=set();stats=collections.Counter()
def compact_cue(s,n=22):
    words=re.findall(r'[A-Za-z0-9]+(?:[-.][A-Za-z0-9]+)*',s)
    while words and words[0].lower() in ('the','a','an','official','site','https','www','com','on','of'):words.pop(0)
    out=''
    for w in words:
        if len(out)+len(w)+1>n:break
        out=(out+' '+w).strip()
    return out or '论文'
def note_fit(options):
    available=[s for s in options if 25<=len(s)<=70 and s not in seen_notes]
    if available:return available[0]
    return next(s for s in options if 25<=len(s)<=70)
def mark(k,msg):errors.append([k,msg])
def propscheck(obj,k):
    if isinstance(obj,dict):
        if 'text' in obj and 'runs' in obj:mark(k,'text+runs')
        for child in obj.values():propscheck(child,k)
    elif isinstance(obj,list):
        for child in obj:propscheck(child,k)
def package():
    out=[];base_ref=rows[0]; allids=[]
    for r in rows:
        k=key(r); allids.append(k);v=copy.deepcopy(r);v['messages'][1]['content']=prompts[k]
        hist=[];last='';prevsize='';seen_pages={};boxes=[];notes=[];image_idx=0;prevread=None;orig_plan=''
        rng=random.Random('grounded'+k)
        for j,m in enumerate(v['messages']):
            typ=m['role'];content=m['content'];cs=calls(m)
            if typ=='tool':
                last=content
                if previous in ('web_search','web_fetch'):hist.append(content)
            if typ=='user' and '<image>' in content:
                assert content.count('<image>')==1 and prevread is not None
                p=repo/r['images'][image_idx]
                assert p.is_file() and not Path(r['images'][image_idx]).is_absolute()
                with Image.open(p) as im:
                    size=im.size;im.verify()
                prevsize=f'{size[0]}×{size[1]}';seen_pages[prevread]=prevsize
                image_idx+=1;prevread=None
            if typ!='assistant':continue
            assert type(m['loss']) is bool
            draft=json.loads((root/'data-work'/k/f'{j:03}.json').read_text())['reasoning_content']
            draft=re.sub(r'我(?:刚刚|刚才|已)?读取了','我先读取',draft)
            draft=draft.replace('我已将','我准备将').replace('我已在','我准备在').replace('我已把','我准备把')
            n,a=cs[0] if cs else ('',{});previous=n
            cue=compact_cue(build.titles.get(k,'') or ' '.join(x for x in hist[:1]) or prompts[k])
            cmd=a.get('command',''); opts=[]
            def add(t):opts.append(t)
            if j==2 and n=='bash' and re.search('pdftotext|fitz',cmd):
                lead=next((w for w in ['投影','开场','组会','读书会','报告','分享'] if w in prompts[k]),'封面')
                draft=draft.replace('标题','题名')
                # A first-page read cannot yet establish a name, count, or venue.
                if re.search(r'[一二三四五六七八九十0-9]+[位名家]|[A-Z][A-Za-z0-9-]+|已|提取了|确认了',draft) or not re.search('机构|单位',draft) or not re.search('会[议场]|出处',draft):
                    draft=f'我先从首页题名读到作者单位和脚注，核对{lead}需要的完整署名，看看论文是否注明会议。'
            if n=='read_image':
                file=a['file_path'];prevread=file
                if 'preview' in file:
                    choices=['核对题名的换行和署名留白，再决定是否交付','查看画面四边是否完整，核对题名与作者之间的间距','确认投影时题名字级清楚，逐项检查署名有没有被图框遮挡']
                    rng.shuffle(choices);add(f'打开刚渲染的预览，对照{cue}的封面{choices[0]}。')
                elif 'page' in file or re.search(r'/p\d',file):
                    dims=re.search(r'(\d{3,4})\s*[,x×]\s*(\d{3,4})',last)
                    sz='（'+'×'.join(dims.groups())+'像素）' if dims else ''
                    add(f'先看{Path(file).name}{sz}的完整布局，对照{cue}图注找到图与正文的分界。')
                    add(f'先打开{Path(file).name}检查整页，结合图注和相邻栏定位边界，避免裁掉面板标签。')
            if n=='web_fetch':
                url=a['url'];assert any(url in s for s in hist),(k,j,url)
                host=urlsplit(url).hostname.removeprefix('www.')
                who=compact_cue(next((s for h in reversed(hist) for s in h.splitlines() if url in s),cue))
                check='查找官方图像链接及使用线索' if re.search(r'logo|brand|identity|标识',url,re.I) else '核对页面内容与论文或标识的对应关系'
                phrases=[f'前序结果已列出{host}的链接，我沿这条记录{check}。',f'从已有结果打开{host}的{who}页面，核实来源，避免猜测地址。',f'{cue}的检索结果中已出现目标链接，我按返回地址打开，核对出处与署名。']
                rng.shuffle(phrases);opts+=phrases
            if n=='web_search':
                q=a['queries'][0];assert not any(re.search('https?://',x,re.I) for x in a['queries'])
                subject=compact_cue(re.sub(r'site:\S+','',q),29)
                logo=bool(re.search(r'logo|brand|visual identity|标识|校徽',q,re.I))
                goal='找能核实身份的官方标识来源' if logo else '找与首页题名和署名相符的论文页'
                opts+=[f'以「{subject}」为检索词，{goal}，后续从返回结果选择出处。',f'我把{subject}作为关键词，{goal}，无需预设网页地址。',f'先查{subject}，用自然词组{goal}；若有匹配项再打开对应链接。',f'用{subject}等自然关键词{goal}，只跟进搜索实际返回的链接。',f'把{subject}作为检索线索，{goal}，不猜测网页地址。'];rng.shuffle(opts)
            if n=='bash' and '.crop(' in cmd:
                matches=re.findall(r'\.crop\(\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)',cmd)
                if matches:
                    b=tuple(map(int,matches[0]));box='['+','.join(map(str,b))+']'
                    srcsize=next((sz for path,sz in reversed(list(seen_pages.items())) if path.lstrip('./') in cmd),prevsize)
                    if boxes and boxes[-1]!=b:
                        dif=[(i,y-x) for i,(x,y) in enumerate(zip(boxes[-1],b)) if x!=y];i,delta=max(dif,key=lambda item:abs(item[1]))
                        if re.search('图注|残行',content) and b[3]<boxes[-1][3]:i,delta=3,b[3]-boxes[-1][3]
                        edge=['左边','上边','右边','下边'][i];direction=('右' if delta>0 else '左') if i%2==0 else ('下' if delta>0 else '上')
                        defect='裁框还带图注' if re.search('图注|残行|说明文字',content) else '上次边界需要调整'
                        add(f'{defect}，把{edge}向{direction}移{abs(delta)}像素，重裁为{box}以保留完整图面。')
                    else:
                        add(f'按已查看的{srcsize}页图把{cue}主图框定在{box}，保留面板并避开图注。')
                        add(f'在看过的{srcsize}页图上取{box}，让主图的标签与连线完整，图注留在框外。')
                        add(f'整页为{srcsize}像素，我按{box}截取方法图，留下图内标记并切净下方图注。')
                        rng.shuffle(opts)
                    boxes.append(b)
            if n=='bash' and 'pdftoppm' in cmd and '.crop(' not in cmd:
                pg=re.search(r'-f\s+(\d+)',cmd);dpi=re.search(r'-r\s+(\d+)',cmd)
                if pg and dpi:
                    add(f'按现有定位将第{pg[1]}页以{dpi[1]} DPI渲为整页图，先看清{cue}的图文边界再裁。')
                    add(f'图注指向第{pg[1]}页，先按{dpi[1]} DPI输出完整页，保留上下文以便判断图注和面板的分界。')
                    add(f'我会先渲染{cue}的第{pg[1]}页，用{dpi[1]} DPI保留细小标记，待看清布局再确定裁框。')
                    rng.shuffle(opts)
            if n=='bash' and 'get_text(' in cmd and re.search('Figure|Fig\\.',cmd,re.I):
                if k in build.titles and 'pure-pdf-resilience' in r['images'][0] and content:
                    evidence=re.split('[。；，]',content)[0].rstrip('。')[:33]
                    add(f'{evidence}。我以首页为准，停止检索，不猜网址，一次扫全篇图注定位原图。')
                    add(f'官网核验无果，我以首页署名为准，不再试网址；用fitz一次扫全篇图注，定位{cue}的候选图。')
                scan=[f'用fitz一次扫完各页的Figure/Fig.图注和页码，再从中选择最能说明{cue}的原图。',f'先取{cue}全篇的Figure/Fig.图注和页码，按图注选页，避免逐页渲染。',f'为定位{cue}的核心图，我让fitz遍历全文，只汇集图注与对应页码再作取舍。',f'我先让fitz按页汇总Figure和Fig.图注，依据文字找出{cue}的方法图位置。']
                rng.shuffle(scan);opts.extend(scan)
            if n.endswith('render_slide'):
                if k in degraded:
                    names='、'.join(compact_cue(d['name'],22) for d in degraded[k])
                    add(f'{names}的标识缺少充分依据，保留可编辑文字署名，直接排入题名和已核实的素材。')
                if 'pure-pdf-resilience' in r['images'][0] and boxes and content and any(t in content for t in ['检索','结果','候选','返回','词典','官网','搜','网页','链接','主页','大学','学校','医疗服务']):
                    evidence=re.split('[。；，]',content)[0][:33]
                    add(f'{evidence}。我结束标识检索，改用可编辑署名，直接将裁好的主图放入封面。')
                    add(f'没有核实可用的官方标识，我停止搜索，用可编辑署名配上已裁好的{cue}主图，直接排版。')
                pics=[c['props'] for c in a['commands'] if c.get('type')=='picture']
                has_logo=any(re.search('logo|mark|venue|conference|徽|标识',q.get('name','')+' '+q.get('src',''),re.I) for q in pics)
                if not opts and not has_logo and re.search('标识|徽标|Logo|logo|校徽|会徽',draft):
                    plan=re.split('[。]',content)[0].strip('，')
                    if plan:add(f'{plan}。排入{cue}时用可编辑文字记录出处。')
                    add(f'排入{cue}的题名与署名，出处用可编辑文字呈现，按画布尺寸安排图文间距。')
                if not opts and re.search('未遇搜索失败|无需.*(?:切换|止损)|架构师图|已.*(?:生成|渲染成功)',draft):
                    add(f'根据{cue}的题名和作者行确定字级，再按实际尺寸放置已有素材，完成单页排版。')
            if not n:
                source=re.sub(r'\[.*','',content).strip()
                phrases=[t for t in re.split('[。；！]',source) if 8<=len(t)<=43 and not re.search('下载|交付|cover.pptx',t)]
                if phrases:add(phrases[0].rstrip('，')+'，复查完毕，交付 cover.pptx。')
                add(f'终稿预览中已核对{cue}题名与署名，布局完整；到此结束修改，交付 cover.pptx。')
            if n=='bash' and 'pdftotext' in cmd and '-f 1' in cmd and not hist:
                # Do not reveal titles absent from the question before the PDF is opened.
                intent='核对题名、作者和所属机构，再检查页脚是否注明会议'
                if not re.search('机构|单位',draft) or re.search('已|确认了|提取了|读取了|检索结果',draft):
                    context=next((a for a in ['投影','开场','组会','读书会','标题页','英文封面','报告','论文分享'] if a in prompts[k]),'封面')
                    add(f'为{context}取材，先读取论文完整首页并{intent}。')
            for name,args in cs:
                propscheck(args,k)
                if name=='bash':
                    for line in args['command'].splitlines():
                        if re.search(r'\bcurl\s',line):
                            for atom in shlex.split(line):
                                if atom.startswith(('http://','https://')):assert any(atom in x for x in hist),(k,atom)
            # Prefer the authored wording if it expresses the same verifiable decision.
            if n=='bash' and 'curl' in cmd:
                hosts=[urlsplit(q).hostname for q in re.findall(r'https?://[^\s\x22\x27]+',cmd)]
                if hosts:
                    add(f'沿已返回的{hosts[0]}链接取回这份素材，检查实际文件格式与像素后再决定如何排版。')
            if n=='bash' and not any(w in cmd for w in ['curl','pdftoppm','.crop(','pdftotext','get_text(']) and re.search('已|确认提取了|拿到了|验证确认',draft):
                draft=draft.replace('已下载','准备下载').replace('已提取','准备提取').replace('确认提取了','提取').replace('已完成','准备完成').replace('尺寸匹配且无损坏','还要检查尺寸和文件完整性')
            if n=='web_search' and re.search('关键词|检索词|题名.{0,5}作者',draft) and re.search('网址|地址|返回|链接',draft):opts.insert(0,draft)
            if n=='web_fetch' and re.search('前序|刚才|结果中|返回的|已列出|已出现',draft) and re.search('链接|页面|地址',draft):opts.insert(0,draft)
            if n=='read_image' and 'preview' in a.get('file_path','') and not re.search(r'\d+[x×]\d+|已确认|确认了|看到了',draft):opts.insert(0,draft)
            if not n and 'cover.pptx' in draft and '下载' not in draft and re.search('交付|提交|交给|交出',draft):opts.insert(0,draft)
            opts.append(draft)
            if j==2:
                lead=next((v for v in ['投影','报告','组会','读书会','分享','开场','英文封面'] if v in prompts[k]),'封面')
                seq=[x+y+z for x in [f'为{lead}页取材，',f'先从原论文首页核实{lead}需要的信息，','先读完整第一页，','我要先核实封面的书目信息，','从首页版头一直读到脚注，']
                       for y in ['核对正式题名、作者与所属机构','按论文顺序抄录题名和作者，再关联机构脚注','提取完整题名与署名，并区分每位作者的单位','检查题名、作者名单和所属单位','保留题名原文和作者顺序，记录对应单位']
                       for z in ['，看看是否标了会议。','，检查页脚有没有会议名称。','，会议只记录论文上写明的部分。','，避免遗漏页尾的会议说明。','，再从首页可见信息确认会议出处。']]
                rng.shuffle(seq);opts.extend(seq)
            else:
                # If the drafting model produced an identical note, keep its evidence
                # and qualify it with a topic that has already appeared on the first page.
                for val in list(opts):
                    opts.extend([f'就{cue}而言，'+val.removeprefix('我'), f'{cue}这页，'+val.removeprefix('我')])
            ntext=note_fit(opts)
            if ntext in seen_notes:
                for t in opts:
                    if 25<=len(t)<=70 and t not in seen_notes:ntext=t;break
            seen_notes.add(ntext);m['reasoning_content']=ntext
            notes.append({'message_index':j,'action':n or '交付','loss':m['loss'],'reasoning_content':ntext})
            stats[n or 'final']+=1
        assert image_idx==len(r['images']) and r['tools']==base_ref['tools'] and v['messages'][0]==base_ref['messages'][0]
        assert r['images']==v['images'] and len(r['tools'])==6 and len(v['messages'][0]['content'])==223
        for old,new in zip(r['messages'],v['messages']):
            if old['role']=='assistant':assert {a:b for a,b in new.items() if a!='reasoning_content'}==old
            elif old is not r['messages'][1]:assert old==new
        if k in ('001','036','116','146','170','076'):samples[k]={'prompt':prompts[k],'turns':notes}
        out.append(v)
    raw=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out)
    assert len(out)==len(set(allids))==len(set(prompts.values()))==305 and sum(len(r['images']) for r in out)==549
    assert not any(s in raw for s in ['source.json','candidates.jpg','reference.png','/Users/']) and not errors,errors[:2]
    assert len(seen_notes)==sum(stats.values()),(len(seen_notes),sum(stats.values()))
    (root/'train-pure-pdf-v3-think.jsonl').write_text(raw)
    review=[]
    for sid in ('001','116','146','170','076','036'):
        sample=samples[sid]
        review+=['# '+('r40-076' if sid=='076' else sid),'',sample['prompt'],'']
        review += [f"{x['message_index']:02d}  {x['action']}  loss={x['loss']}  {x['reasoning_content']}" for x in sample['turns']]
        review.append('')
    (root/'sample-notes.txt').write_text('\n'.join(review))
    (root/'sample-notes.json').write_text(json.dumps(samples,ensure_ascii=False,indent=2))
    checks=json.loads((root/'runner/input-hashes.json').read_text())
    assert hashlib.sha256(original.read_bytes()).hexdigest()==checks['train_sha256']
    for p,h in checks['images'].items():assert hashlib.sha256((repo/p).read_bytes()).hexdigest()==h
    checks['train_sha256']=hashlib.sha256(raw.encode()).hexdigest()
    (root/'input-hashes.json').write_text(json.dumps(checks))
    report=dict(rows=len(out),observations=549,unique_prompts=len(set(prompts.values())),open_prompts=len(json.loads((root/'data-work/open.json').read_text())['open']),assistant_turns=sum(stats.values()),unique_notes=len(seen_notes),counts=stats,notes_length=[min(len(m['reasoning_content']) for r in out for m in r['messages'] if m['role']=='assistant'),max(len(m['reasoning_content']) for r in out for m in r['messages'] if m['role']=='assistant')],failures=errors)
    query_count=sum(len(a['queries']) for r in out for m in r['messages'] for n,a in calls(m) if n=='web_search')
    report.update(dataset_sha256=checks['train_sha256'],v2_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),tool_schema_count=len(base_ref['tools']),system_length=len(base_ref['messages'][0]['content']),query_count=query_count,open_percent=100*report['open_prompts']/report['rows'],rewritten_prompts=sum(prompts[key(r)]!=r['messages'][1]['content'] for r in rows),loss_true_turns=sum(m['loss'] for r in out for m in r['messages'] if m['role']=='assistant'))
    report['checks']={k:0 for k in ('missing_or_changed_image','placeholder_mismatch','forbidden_path_or_material','url_in_search_query','ungrounded_fetch_or_literal_curl_url','text_runs_dual_write','assistant_note_missing_or_outside_25_70','duplicate_note','mutated_tool_output_or_assistant_content_calls_loss','changed_system_or_tools','duplicate_prompt')}
    (root/'validation.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':package()
