from evaluate import bash,ExtraTools,schemas,E,core,jsonschema
from pathlib import Path
import tempfile,json
def fixture(p):
    if 'enum' in p:return p['enum'][0]
    if 'anyOf' in p:return fixture(p['anyOf'][0])
    if 'oneOf' in p:return fixture(p['oneOf'][0])
    if p.get('type')=='object':return {k:fixture(p['properties'][k]) for k in p.get('required',[])}
    if p.get('type')=='array':return [fixture(p['items'])]
    if p.get('type') in ('number','integer'):return 1
    if p.get('type')=='boolean':return False
    return 'sample'
with tempfile.TemporaryDirectory(dir=E.parent) as td:
    w=Path(td)/'work';w.mkdir()
    tools=ExtraTools(w,bash)
    class Ground:cap='offline'
    tests={'write':dict(file_path='example.txt',content='test one'),'edit':dict(file_path='example.txt',old_string='one',new_string='two'),'read':dict(file_path='example.txt'),'glob':dict(pattern='*.txt'),'grep':dict(pattern='two'),'present':dict(files=[dict(path='example.txt')]),'create_goal':dict(objective='test'),'update_goal':dict(goal_id='local-1',revision=1,action='complete')}
    results={}
    for name in list(tests)+sorted(ExtraTools.supported-set(tests)):
        args=tests.get(name) or fixture(schemas[name])
        jsonschema.validate(args,schemas[name])
        result=tools.call(name,args,Ground())
        if name in tools.disabled:assert 'error' in result
        else:assert 'error' not in result
        results[name]=result
    assert 'test two' in results['read']['text'] and results['grep']['total']==1 and results['glob']['total']==1
    assert set(results)==set(schemas)-core and len(results)==32
    try:tools.call('read',dict(file_path='../forbidden'),Ground())
    except ValueError:pass
    else:raise AssertionError()
    result,_=bash(w,dict(command='git status --porcelain'),Ground())
    assert result['exit']!=0
    (E/'dispatch-smoke.json').write_text(json.dumps(dict(passed=True,results=results,git_status=result['stdout'][:200],path_escape_rejected=True),indent=2))
