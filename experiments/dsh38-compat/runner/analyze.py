from collections import Counter
from pathlib import Path
import json,hashlib,zipfile
from statistics import mean
from compare import P,E,O,ARMS,summarize,aggregate
from board import board,keys,names
from evaluate import core,contract,schemas
from verify_results import verify,read,digest
from metrics import rows

def save(name,data):
    p=E/(name+'.json')
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2))
    tmp.replace(p)

old=E.parents[1]/'qwen38-bench20-base-vs-v2'/'eval'
logo=Path(P['reference_run'])/'eval'
refs={folder:json.loads((folder/'summary.json').read_text())['cases'] for folder in (old,logo)}
smoke=read('model-smoke')['by_model']

def audit(k,arm,label):
    folder=O/k/arm
    r=summarize(k,arm)
    events=rows(folder)
    ref=logo if k in refs[logo] else old
    base=refs[ref][k][label]
    hist=rows(Path(base['trajectory']).parent)
    assert hist[0]['messages'][1]==events[0]['messages'][1]
    assert hist[0]['pdf_sha256']==events[0]['pdf_sha256']
    before=[x['usage']['prompt_tokens'] for x in hist if x['event']=='assistant']
    now=[x['usage']['prompt_tokens'] for x in events if x['event']=='assistant']
    tools=[x for x in events if x['event']=='tool']
    extras=[dict(step=x['step'],call=x['call'],name=x['name'],arguments=x['args'],schema_valid=x['schema_valid'],guard=x['guard_reason'],error=x['result'].get('error'),reply=x['reply']) for x in tools if x['name'] not in core]
    assert all(x['extra_tool']==(x['name'] not in core) for x in tools)
    media={}
    if (folder/'cover.pptx').exists():
        with zipfile.ZipFile(folder/'cover.pptx') as z:
            media={hashlib.sha256(z.read(n)).hexdigest():n for n in z.namelist() if n.startswith('ppt/media/')}
    assets=[]
    for t in tools:
        for op in t['result'].get('image_ops',[]):
            if isinstance(op,dict) and op.get('kind')=='fetch-asset':
                assets.append(dict(**op,step=t['step'],embedded=media.get(op['sha256'])))
    commands=[t for t in tools if t['name'].startswith('mcp__officecli_ppt__')]
    errors=[dict(step=t['step'],call=t['call'],name=t['name'],error=str(t['result']['error'])[:900],schema_valid=t['schema_valid']) for t in commands if t['result'].get('error')]
    r.update(office_calls=len(commands),office_errors=errors,office_error_count=len(errors),
             first_render_error=next((bool(t['result'].get('error')) for t in commands if t['name'].endswith('render_slide')),None),
             slide_previews=sum(bool(t.get('snapshot')) for t in commands),
             trajectory_sha256=digest(folder/'trajectory.jsonl'),extra_tool_calls=extras,extra_tool_count=len(extras),
             extra_tool_names=dict(Counter(v['name'] for v in extras)),prompt_tokens=now,mean_prompt_tokens=mean(now),
             peak_prompt_tokens=max(now),mean_prompt_delta=mean(now)-mean(before),first_turn_delta=now[0]-before[0],
             schema_only_delta=smoke[P['arms'][arm]]['delta'],fetch_asset_success=len(assets),
             fetch_asset_embedded=sum(bool(a['embedded']) for a in assets),assets=assets,
             turn18_last_tool=[t['name'] for t in tools if t['step']==18],
             invalid_calls=[dict(step=t['step'],name=t['name'],error=t['reply'][:300]) for t in tools if not t['schema_valid']],
             context_errors=sum(t['event']=='api_error' for t in events),
             length_stops=sum(t.get('finish')=='length' for t in events),
             first_render=next((t['step'] for t in tools if t['name'].endswith('render_slide')),None),
             reference=dict(run=ref.parent.name,turns=base['turns'],prompt_tokens=before,mean_prompt_tokens=mean(before),valid_pptx=base['valid_pptx'],delivered=base['delivered'],reviewed=base['reviewed'],faithful=base['faithful']))
    return r

def group(ds):
    a=aggregate(ds)
    v=list(ds.values())
    now=[n for r in v for n in r['prompt_tokens']]
    before=[n for r in v for n in r['reference']['prompt_tokens']]
    for key in ('extra_tool_count','fetch_asset_success','fetch_asset_embedded','context_errors','length_stops','office_calls','office_error_count'):
        a[key]=sum(r[key] for r in v)
    a.update(prompt_tokens_per_turn=mean(now),reference_prompt_tokens_per_turn=mean(before),
             prompt_tokens_per_turn_delta=mean(now)-mean(before),peak_prompt_tokens=max(now),
             first_turn_delta=mean(r['first_turn_delta'] for r in v),schema_only_delta=v[0]['schema_only_delta'],
             invalid_calls=sum(len(r['invalid_calls']) for r in v),
             extra_tool_names=dict(Counter(item['name'] for r in v for item in r['extra_tool_calls'])),
             total_calls=sum(sum(r['tool_counts'].values()) for r in v),
             deliveries_after_18=sum(r['turns']>18 and r['delivered'] for r in v),
             reference_deliveries=sum(r['reference']['delivered'] for r in v))
    return a

def main():
    ds={k:{label:audit(k,arm,label) for arm,label in zip(ARMS,names)} for k in keys}
    stats={label:group({k:v[label] for k,v in ds.items()}) for label in names}
    grids={k:{a:v[a]['grid_audit'] for a in names} for k,v in ds.items()}
    g=[row for d in grids.values() for row in d.values()]
    result={f:sum(x[f] for x in g) for f in ['image_reads','grid_observations','clean_preview_reads','grid_leaks','ppt_raster_media_checked']}
    result.update(trials=grids,independent_pixel_matches=sum(x['independent_replay_pixel_equal'] is True for x in g))
    save('grid-audit',result)
    save('summary',dict(aggregate=stats,cases=ds,tools=len(schemas),source=read('schema-source'),grid_leaks=result['grid_leaks']))
    board(1,keys,ds)
    verify()
    print(json.dumps(stats,indent=2))
if __name__=='__main__':main()
