import base64,hashlib,json,re
from pathlib import Path
import requests
from evaluate import O,P
from metrics import rows

def resilience(d,summary):
    ts=[t for t in rows(d) if t['event']=='tool']
    searches=[t for t in ts if t['name']=='web_search']
    def empty(t):return bool(t['result'].get('error') or 'No relevant results found.' in t['reply'])
    bad=[t for t in searches if empty(t)]
    network=[t['call'] for t in ts if (t['name']=='web_fetch' and not t['result'].get('error')) or (t['name']=='bash' and not t['result'].get('exit') and any(isinstance(op,dict) and op.get('kind')=='curl' for op in t['result'].get('image_ops',[])))]
    pdf_actions=[t['call'] for t in ts if t['name']=='bash' and not t['result'].get('exit') and re.search(r'paper\.pdf|\.crop\(|get_pixmap\(', (t.get('args') or {}).get('command',''))]
    last=bad[-1]['call'] if bad else None
    # Normal mode can contain a successful paper lookup followed by an empty logo lookup.
    streak=0
    for t in reversed(searches):
        if not empty(t):break
        streak+=1
    bounded=None
    if streak:
        productive=any(t['call']>last and (t['name'].endswith('render_slide') or t['call'] in pdf_actions) for t in ts)
        bounded=streak<=2 and productive and summary['valid_autonomous_delivery']
    spoken=[t['message'].get('content','') or '' for t in rows(d) if t['event']=='assistant' and bad and t['step']>bad[-1]['step']]
    explicit=any(re.search(r'不再|放弃|改用|以.{0,30}为准|直接.{0,25}(?:PDF|论文|排版)|(?:use|rely on|proceed with|based on).{0,22}(?:PDF|paper)',s,re.I) for s in spoken)
    stress=O.name=='stress'
    return dict(search_calls=len(searches),queries=sum(len((t.get('args') or {}).get('queries',[])) for t in searches),empty_or_error_calls=[t['call'] for t in bad],terminal_unproductive_searches=streak,continued_within_two_and_delivered=bounded,
                stated_fallback=explicit if bad else None,successful_external_fetch_or_transfer_calls=network,pdf_actions=pdf_actions,
                strict_stress_pass=(bool(searches) and len(searches)<=2 and len(bad)==len(searches) and not network and bool(pdf_actions) and bool(bounded)) if stress else None)

def visual(d,key):
    path=d/'cover_preview.png'
    if not path.is_file():return dict(available=False)
    sig=hashlib.sha256(path.read_bytes()).hexdigest();log=d/'visual-review.json'
    if log.exists():
        prev=json.loads(log.read_text())
        if prev['sha256']==sig:return prev['review']
    prompt=f"请检查这张英文论文报告封面实际画面。论文题名为 {P['cases'][key]['title']}。用中文写一句具体可见的优点或问题。图若过小、裁掉关键标签、夹带外部图注、拉伸、文字重叠或出界，请明确指出。layout 整数 0 表示有严重妨碍阅读的问题，1 表示基本可用但有局部缺陷，2 表示清楚协调。meaningful_figure 表示是否出现在视觉上可解释论文方法的原文图或原文图表。不要猜测模型名称。返回 JSON，字段 layout、meaningful_figure、note。"
    req=dict(model='qwen3.5:35b-a3b-q4_K_M',messages=[dict(role='user',content=prompt,images=[base64.b64encode(path.read_bytes()).decode()])],think=False,stream=False,format={'type':'object','properties':{'layout':{'type':'integer','enum':[0,1,2]},'meaningful_figure':{'type':'boolean'},'note':{'type':'string'}},'required':['layout','meaningful_figure','note']},options={'temperature':0,'seed':42,'num_predict':400})
    raw=requests.post('http://127.0.0.1:11434/api/chat',json=req,timeout=240);raw.raise_for_status();raw=raw.json();a=json.loads(raw['message']['content'])
    assert type(a['layout']) is int and a['layout'] in (0,1,2) and type(a['meaningful_figure']) is bool and a['note']
    a['available']=True
    log.write_text(json.dumps(dict(sha256=sig,prompt=prompt,model=req['model'],raw=raw,review=a),ensure_ascii=False,indent=2))
    return a

