from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parents[1]
old=root.parent/'qwen38-bench20-base-vs-v2'
e=root/'eval'
def read(name):
    return json.loads((old/'eval'/name).read_text())
def write(name,obj):
    (e/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
plan=read('analysis-plan.json')
for f,h in plan['files'].items():
    assert sha(old/'eval'/f)==h
contract=read('contract.json')
contract['system']+='下载或处理官网标识（尤其是 .svg/.zip/.webp/.png）时，优先用 bash 调用 fetch-asset <已核实URL或本地文件> --out assets/logo.png 一步转为高清透明 PNG 并查看其尺寸与深浅底提示，不要反复尝试各种 SVG 转换命令；若 1-2 次检索仍无可靠官方标识，立即改用清晰文字标注会议/机构。'
write('contract.json',contract)
p=read('protocol.json')
p['crop_hint_threshold']=3
p['reference_run']='../'+old.name
write('protocol.json',p)
for k,v in p['cases'].items():
    assert sha(root/'papers'/(k+'.pdf'))==sha(old/'papers'/(k+'.pdf'))==v['pdf_sha256']
assert sha(e/'benchmark-20.json')==p['benchmark_sha256']
plan['files']={f:sha(e/f) for f in plan['files']}
plan['phase1']=['maskrcnn','paper211','paper333','paper370','fpn']
plan['gate']='V2 explicit delivery with valid files >= 3 of 4 logo prompts, zero grid leaks and zero ungrounded URL executions across all 10 trials'
plan['comparison']='Within each arm compare the same prompts to the archived benchmark. Intervention includes CLI, prompt sentence and 3-crop threshold.'
write('analysis-plan.json',plan)
for f in [*root.glob('runner/bin/*'),*root.glob('runner/*.py'),root/'runner/task.sb',root/'runner/serve.sh']:
    if not f.is_file() or f.name=='setup_bench.py':continue
    s=f.read_text().replace(old.name,root.name)
    if f.name=='edge.py':s=s.replace('4+ times','3+ times').replace('self.same_page>=4','self.same_page>=3')
    if f.name=='controls.py':s=s.replace(r'\bcurl\b|',r'\bfetch-asset\b|\bcurl\b|')
    if f.name=='evaluate.py':s=s.replace('for k in P[\'cases\']:',"for k in (sys.argv[1:] or P['cases']):")
    f.write_text(s)
