import json, re, hashlib
from pathlib import Path
from collections import Counter
from PIL import Image
import torch
from transformers import AutoProcessor
root=Path('repo')
base='/home/lss/models/Qwen3.8-27B'
p=AutoProcessor.from_pretrained(base)
tok=p.tokenizer
p.image_processor.size['longest_edge']=1280*720
cache=Path('encoded'); cache.mkdir(exist_ok=True)
rows=[json.loads(s) for s in Path('train-seed42.jsonl').read_text().splitlines()]
assert len(rows)==405
manifest=[]
for number,row in enumerate(rows,1):
    paths=iter(row['images'])
    ims=[]; turns=[]
    for m in row['messages']:
        if m['role']=='assistant':
            turns.append(m)
            for t in m.get('tool_calls',[]):
                f=t['function']
                if isinstance(f['arguments'],str): f['arguments']=json.loads(f['arguments'])
        if '<image>' in m['content']:
            parts=[]
            for chunk in re.split('(<image>)',m['content']):
                if chunk=='<image>':
                    path=(root/next(paths)).resolve(); assert root.resolve() in path.parents
                    with Image.open(path) as im: ims.append(im.convert('RGB'))
                    parts.append({'type':'image'})
                elif chunk: parts.append({'type':'text','text':chunk})
            m['content']=parts
    assert next(paths,None) is None and 1<=len(ims)
    text=p.apply_chat_template(row['messages'],tools=row['tools'],enable_thinking=False,tokenize=False,add_generation_prompt=False)
    assert 'Reasoning effort is set to' not in text
    d=p(text=[text], images=ims, truncation=False, return_tensors='pt')
    ids=d['input_ids'][0]; labs=torch.full_like(ids,-100)
    start=tok.convert_tokens_to_ids('<|im_start|>'); end=tok.convert_tokens_to_ids('<|im_end|>')
    header=tok.encode('assistant\n',add_special_tokens=False)
    starts=[j for j in (ids==start).nonzero().flatten().tolist() if ids[j+1:j+1+len(header)].tolist()==header]
    assert len(starts)==len(turns)
    stats=[]
    for j,m in zip(starts,turns):
        a=j+1+len(header); b=a+(ids[a:]==end).nonzero()[0].item()+1
        decoded=tok.decode(ids[a:b-1],skip_special_tokens=False)
        prefix='<think>\n\n</think>\n\n'
        if decoded.startswith(prefix):
            prefix_ids=tok.encode(prefix,add_special_tokens=False)
            assert ids[a:a+len(prefix_ids)].tolist()==prefix_ids
            a+=len(prefix_ids); decoded=decoded[len(prefix):]
        assert '<think>' not in decoded and '</think>' not in decoded
        if m.get('content'): assert m['content'].strip() in decoded
        for call in m.get('tool_calls',[]):
            assert '<function='+call['function']['name']+'>' in decoded
            for name in call['function']['arguments']: assert '<parameter='+name+'>' in decoded
        if m['loss']: labs[a:b]=ids[a:b]
        assert torch.equal(labs[a:b],ids[a:b]) if m['loss'] else (labs[j:b]==-100).all()
        stats.append(dict(message=row['messages'].index(m)+1,loss=m['loss'],tool=bool(m.get('tool_calls')),content=bool(m.get('content')),span=b-a,supervised=int((labs[a:b]!=-100).sum())))
    paper=json.load(open("preflight.json"))["ordered_ids"][number-1]
    assert len(d['image_grid_thw'])==len(ims) and len(d['pixel_values'])>0
    d['labels']=labs[None,:]; torch.save(dict(d),cache/f'{number:03}.pt')
    manifest.append(dict(row=number,paper=paper,tokens=len(ids),images=len(ims),targets=int((labs!=-100).sum()),turns=stats))
    if paper in ('001','036'): print('MASK_SAMPLE_'+paper,json.dumps(manifest[-1]),flush=True)
    print(number,len(ids),len(ims),flush=True)
(cache/'manifest.json').write_text(json.dumps(manifest,indent=2))



import math
lens=sorted(r['tokens'] for r in manifest)
limit=math.ceil(lens[-1]/2048)*2048
audit=dict(model=base,template='qwen3_8',chat_template_sha256=hashlib.sha256((Path(base)/'chat_template.jinja').read_bytes()).hexdigest(),processor=type(p).__name__,max_pixels=p.image_processor.size['longest_edge'],enable_thinking=False,rows=len(lens),images=sum(r['images'] for r in manifest),max=max(lens),p99=lens[math.ceil(.99*len(lens))-1],p95=lens[math.ceil(.95*len(lens))-1],percentile_method='nearest-rank',min=min(lens),max_length=limit,truncated=sum(t>limit for t in lens),total_tokens=sum(lens),supervised_tokens=sum(r['targets'] for r in manifest))
assert audit['truncated']==0 and audit['images']==959 and all(r['targets']>0 for r in manifest)
print('LENGTH',audit,flush=True)
audit['samples']=[{k:v for k,v in m.items() if k!='turns'} for m in manifest]
Path('length-audit.json').write_text(json.dumps(audit,indent=2))
