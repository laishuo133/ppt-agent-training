from pathlib import Path
src=Path('/Users/ldsmbp/AI/ppt-agent-training/experiments/pure-pdf-v2/runner')
def get(f):return (src/f).read_text()
def put(f,s):Path('runner',f).write_text(s)
s=get('train.py').replace('len(manifest)==305 and max(r[\'tokens\'] for r in manifest)<=20480',"""len(manifest)==405 and max(r['tokens'] for r in manifest)<=json.load(open("length-audit.json"))['max_length']
world=int(os.environ['WORLD_SIZE'])
assert world in (2,4)
padded=((len(manifest)+world-1)//world)*world""").replace('return len(manifest)+1','return padded').replace('i==len(manifest)','i>=len(manifest)').replace('dist.get_world_size()==2','dist.get_world_size()==world').replace('len(manifest)+1,2','padded,world')
s=s.replace('Exactly one masked synthetic microbatch','Masked padding for unfilled ranks').replace('allows rank 1 to join','allows all ranks to join')
s=s.replace("def on_epoch_end(self,args,state,control,model,**kwargs):","def on_epoch_end(self,args,state,control,model,**kwargs):")
put('train.py',s)
s=get('run.sh').replace('ppt-sft-pure-pdf-v2','qwen38-v4-slide1').replace('set -eu','set -euo pipefail').replace('len(info["gpu_names"])==2','len(info["gpu_names"])==int(__import__("os").environ["NGPU"])').replace('mode=${1:-zero3}',"""maxlen=$("$p" -c "import json;print(json.load(open('length-audit.json'))['max_length'])")
mode=${1:-nf4-lr3e5}""").replace('--nproc_per_node=2','--nproc_per_node="$NGPU"').replace('--gradient_accumulation_steps 4','--gradient_accumulation_steps "$((8/NGPU))"').replace('--max_length 20480','--max_length "$maxlen"').replace(' -l 10',' -l 5').replace('OMP_NUM_THREADS=3','OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1')
put('run.sh',s)
s=get('verify.py').replace('range(1,79)','range(1,103)').replace('(20,39,40,60,78)','(20,40,51,60,80,100,102)').replace('(39,78)','(51,102)').replace('step/39','step/51').replace("('gradient_accumulation_steps',4)","('gradient_accumulation_steps',8//world)").replace("('max_length',20480)","('max_length',json.load(open('length-audit.json'))['max_length'])").replace("args=json.loads", "world=len(json.load(open('hardware.json'))['gpu_names'])\nargs=json.loads")
s=s[:s.index('ranks=')]+"""ranks=[[json.loads(v) for v in Path(f'seen-rank-{i}.jsonl').read_text().splitlines()] for i in range(world)]
per=(len(manifest)+world-1)//world
assert all(len(stream)==per*2 for stream in ranks)
for ep in range(2):
    ordered=[p for group in zip(*(r[ep*per:(ep+1)*per] for r in ranks)) for p in group if p is not None]
    assert ordered==[m['paper'] for m in manifest] and Counter(Counter(ordered).values())=={1:305,2:50}
report.update(real_papers_consumed_per_epoch=[405,405],unique_papers=355,hardware=json.loads(Path('hardware.json').read_text()))
def order(e):
    loss=e['mean_step_loss']
    return (loss<.10, max(.18-loss,loss-.25,0),abs(loss-.215),-e['step'])
e=min(reports,key=order)
report['selection']=[dict(step=e['step'],last_step_loss=steps[e['step']]['loss'],trailing_five_loss=e['mean_step_loss'],in_range=.18<=e['mean_step_loss']<=.25)]
report['epochs']=[dict(epoch=i+1,step=(i+1)*51,mean_step_loss=sum(steps[n]['loss'] for n in range(1+51*i,52+51*i))/51) for i in range(2)]
for e in reports:e['last_step_loss']=steps[e['step']]['loss']
Path('result.json').write_text(json.dumps(report,indent=2))
print('VERIFIED',report['selection'],peaks)
"""
put('verify.py',s)
put('loss_chart.py',get('loss_chart.py').replace('.16,.26','.18,.25').replace('0.16–0.26','0.18–0.25').replace('27B V2','27B V4 Slide 1').replace('step 39','step 51').replace('axvline(39','axvline(51'))
