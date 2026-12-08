import base64,copy,json
from PIL import Image
from pathlib import Path
from transformers import AutoProcessor
base='/home/lss/models/Qwen3.8-27B'
p=AutoProcessor.from_pretrained(base)
p.image_processor.size["longest_edge"]=921600
row=json.loads(Path('train-pure-pdf-v3-think.jsonl').open().readline())
messages=copy.deepcopy(row['messages'])
for m in messages:
    for t in m.get('tool_calls',[]):t['function']['arguments']=json.loads(t['function']['arguments'])
    if '<image>' in m['content']:
        m['content']=[{'type':'text','text':'Attached image(s) from tool result:'},{'type':'image'}]
def render(ms,**kw):
    return p.apply_chat_template(ms,tools=row['tools'],enable_thinking=True,tokenize=False,**kw)
observed=render(messages,add_generation_prompt=False)
kept=render(messages,preserve_thinking=True,add_generation_prompt=False)
stripped=render(messages,preserve_thinking=False,add_generation_prompt=False)
notes=[m['reasoning_content'] for m in messages if m['role']=='assistant']
assert observed==kept and all('<think>\n'+x+'\n</think>\n\n' in kept for x in notes)
assert notes[0] not in stripped and notes[-1] in stripped
# Exercise every boundary before the first observation, including tool responses.
probes=[]
for j,m in enumerate(messages):
    if sum(isinstance(h.get('content'),list) for h in messages[:j])>1:break
    if m['role']!='assistant' or j<3:continue
    prefix=messages[:j]
    train=render(prefix,add_generation_prompt=True,preserve_thinking=True)
    wire=copy.deepcopy(prefix)
    used_images=[]
    for item in wire:
        if isinstance(item.get('content'),list):
            image_path=Path('repo')/row['images'][len(used_images)]
            with Image.open(image_path) as img:used_images.append(img.convert('RGB'))
            for part in item['content']:
                if part['type']=='image':
                    part.clear();part.update(type='image_url',image_url={'url':'data:image/png;base64,'+base64.b64encode(image_path.read_bytes()).decode()})

        item.pop('loss',None)
        if 'reasoning_content' in item:item['reasoning']=item.pop('reasoning_content')
        for call in item.get('tool_calls',[]):call['function']['arguments']=json.dumps(call['function']['arguments'],ensure_ascii=False)
    expected=p(text=[train],images=used_images,return_tensors='pt')['input_ids'][0].tolist() if used_images else p.tokenizer.encode(train,add_special_tokens=False)
    probes.append(dict(messages=wire,tokens=expected,tools=row['tools']))
    if used_images:break
assert len(probes)>=2
Path('template-probes.json').write_text(json.dumps(probes,ensure_ascii=False))
Path('template-preflight.json').write_text(json.dumps(dict(model=base,history_turns=len(notes),default_retained=len(notes),explicit_false_retained=sum(n in stripped for n in notes),rendered_sample=kept,live_probe_count=len(probes)),ensure_ascii=False,indent=2))
print('TEMPLATE OK',len(probes),len(notes))
