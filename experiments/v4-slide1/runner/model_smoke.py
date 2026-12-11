from evaluate import E,P,contract,schemas
import requests,json,jsonschema,os
from pathlib import Path
s=requests.Session()
s.trust_env=False
s.headers['Authorization']='Bearer '+Path(os.environ['PURE_PDF_API_KEY_FILE']).read_text().strip()
six=json.loads((Path(P['reference_run'])/'eval'/'contract.json').read_text())
assert six['system']==contract['system'] and len(contract['tools'])==38
def chat(model,tools,prompt,max_tokens):
    payload=dict(model=model,tools=tools,tool_choice='auto',temperature=P['temperature'],top_p=1,top_k=-1,presence_penalty=.2,seed=42,max_tokens=max_tokens,chat_template_kwargs={'enable_thinking':True},messages=[dict(role='system',content=contract['system']),dict(role='user',content=prompt)])
    r=s.post(f"http://127.0.0.1:{os.environ['SMOKE_PORT']}/v1/chat/completions",json=payload,timeout=600)
    if not r.ok:raise RuntimeError(str(r.status_code)+r.text[:700])
    return r.json()
results={}
for model in ['v4-slide1']:
    fixture={'slide_index':1,'output_path':'smoke.pptx','commands':[{'command':'set','path':'/','props':{'slideWidth':'960pt','slideHeight':'540pt'}},{'command':'add','parent':'/','type':'slide','props':{'background':'#ffffff'}},{'command':'add','parent':'/slide[1]','type':'shape','props':{'name':'title','x':'30pt','y':'40pt','width':'400pt','height':'80pt','text':'Smoke test'}}]}
    prompt='接口连通性测试。请只调用一次 mcp__officecli_ppt__render_slide，严格使用以下参数，不读取文件：'+json.dumps(fixture)
    short=chat(model,six['tools'],prompt,1)
    full=chat(model,contract['tools'],prompt,2048)
    calls=full['choices'][0]['message']['tool_calls']
    assert len(calls)==1 and calls[0]['function']['name']=='mcp__officecli_ppt__render_slide'
    args=json.loads(calls[0]['function']['arguments'])
    jsonschema.validate(args,schemas[calls[0]['function']['name']])
    from evaluate import server
    wk=E/'model-smoke-files'/os.environ['SMOKE_PORT']/model;wk.mkdir(exist_ok=True,parents=True); assert args.get('output_path')=='smoke.pptx'
    render=server.render_slide(**dict(args,workspace_dir=str(wk)));assert render['ok'] and (wk/'smoke_preview.png').is_file()
    before=short['usage']['prompt_tokens']
    after=full['usage']['prompt_tokens']
    results[model]=dict(tools=38,parsed_calls=calls,strict_render_valid=True,prompt_tokens_6=before,prompt_tokens_38=after,delta=after-before,finish=full['choices'][0]['finish_reason'],request_id=full['id'])
    print(model,results[model],flush=True)
assert len(set(v['delta'] for v in results.values()))==1
(E/('model-smoke-'+os.environ['SMOKE_PORT']+'.json')).write_text(json.dumps(dict(passed=True,by_model=results),ensure_ascii=False,indent=2))
