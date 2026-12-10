import json,jsonschema,pathlib
s=json.load(open('eval/summary.json'))
strict={t['function']['name']:jsonschema.Draft202012Validator(t['function']['parameters']) for t in json.load(open('../qwen38-bench20-logo-tool/eval/contract.json'))['tools']}
def first_render(path):
    with open(path) as f:
        return next((t for t in map(json.loads,f) if t.get('name','').endswith('render_slide')),None)
for arm in ('Base','V2'):
    a=s['aggregate'][arm]
    for k,d in s['cases'].items():
        r=d[arm]
        origin=r['reference']['run']
        path=json.load(open('../'+origin+'/eval/summary.json'))['cases'][k][arm]['trajectory']
        first=first_render(path)
        r['reference']['first_render_error']=bool(first['result'].get('error')) if first else None
        t=first_render(r['trajectory'])
        r['first_render_passes_benchmark_schema']=strict[t['name']].is_valid(t['args'])
        r['irrelevant_calls']=[]
        for extra in r['extra_tool_calls']:
            extra['purpose']={'present':'登记已有封面文件','read':'读取渲染命令文件','list_mcp_resources':'查询 OfficeCLI MCP 资源，返回空列表'}[extra['name']]
        print(k,arm,r['first_render_passes_benchmark_schema'],r['reference']['first_render_error'],r['reference']['turns'])
    a['irrelevant_calls']=sum(len(d[arm]['irrelevant_calls']) for d in s['cases'].values())
    a['first_render_errors']=sum(d[arm]['first_render_error'] for d in s['cases'].values())
    a['reference_first_render_errors']=sum(d[arm]['reference']['first_render_error'] is True for d in s['cases'].values())
    a['logo_delivery']=sum(s['cases'][k][arm]['delivered'] for k in ('maskrcnn','paper370'))
    a['logo_valid']=sum(s['cases'][k][arm]['valid_pptx'] for k in ('maskrcnn','paper370'))
s['verification']=json.load(open('eval/verification.json'))['counts']
s['interpretation']='Tool definitions replayed in a local sandbox. Extra counts retain task-related calls. First-render failures include workspace-path errors. Historical differences mix tool count, parameter descriptions, budget and live search.'
s['decision']='Do not deploy step78 unattended with the raw 38-tool contract. Include the deployment schema in multi-slide SFT and test strict OfficeCLI schemas with the other 32 tools retained.'
pathlib.Path('eval/summary.json').write_text(json.dumps(s,ensure_ascii=False,indent=2))
