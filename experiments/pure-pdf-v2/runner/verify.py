import os, socket, ast, csv, hashlib, json, math, re
from collections import Counter
from pathlib import Path
from safetensors import safe_open
import torch
root=Path('run-nf4-lr3e5')
manifest=json.loads(Path('encoded/manifest.json').read_text())
coverage=json.loads((root/'coverage.json').read_text())
steps={}
for line in (root/'logging.jsonl').read_text().splitlines():
    entry=json.loads(line)
    if 'loss' in entry: steps[int(entry['global_step/max_steps'].split('/')[0])]=entry
assert sorted(steps)==list(range(1,79))
assert all(math.isfinite(s['loss']) and math.isfinite(s['grad_norm']) for s in steps.values())
peaks=Counter()
with open('gpu-nf4-lr3e5.csv') as f:
    for r in list(csv.reader(f))[1:]:
        if len(r)==4:
            ix=r[1].strip(); peaks[ix]=max(peaks[ix],int(r[2].split()[0]))
reports=[]
previous=None
for step in (20,39,40,60,78):
    ck=root/f'checkpoint-{step}'; weights=ck/'adapter_model.safetensors'
    state=json.loads((ck/'trainer_state.json').read_text())
    assert state['global_step']==step
    epoch=state['epoch']
    if step in (39,78):assert abs(epoch-step/39)<1e-4
    cfg=json.loads((ck/'adapter_config.json').read_text())
    assert cfg['r']==16 and cfg['lora_alpha']==32
    expected={k.replace('.default.weight','.weight') for k in coverage['trainable']}
    total=0; delta=0
    with safe_open(weights,framework='pt',device='cpu') as f:
        assert set(f.keys())==expected
        for k in f.keys():
            t=f.get_tensor(k); assert torch.isfinite(t).all(),k
            total+=t.numel()
            if '.lora_B.' in k: delta+=t.float().square().sum().item()
    assert total==sum(coverage['trainable'].values()) and delta>0
    h=hashlib.sha256()
    with weights.open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''): h.update(chunk)
    digest=h.hexdigest(); assert digest!=previous; previous=digest
    losses=[steps[i]['loss'] for i in range(step-4,step+1)]
    reports.append(dict(epoch=epoch,step=step,losses=losses,mean_step_loss=sum(losses)/len(losses),path=str(ck.resolve()),sha256=digest,adapter_elements=total,tensor_count=len(expected)))
report=dict(commit=json.loads(Path('preflight.json').read_text())['source_commit'],gpu_peak_MiB=peaks,training_steps=steps,checkpoints=reports,mask_samples={k:next(m for m in manifest if m["paper"]==k) for k in ("001","036")},max_tokens=max(m["tokens"] for m in manifest),samples=len(manifest),images=sum(r['images'] for r in manifest),layers=coverage['layers'],modules=len(coverage['modules']))
args=json.loads((root/'args.json').read_text())
for key,value in [('learning_rate',3e-5),('gradient_accumulation_steps',4),('num_train_epochs',2),('weight_decay',0.1),('warmup_ratio',0.05),('max_grad_norm',1.0),('lora_rank',16),('lora_alpha',32),('max_length',20480),('enable_thinking',False),('bnb_4bit_quant_type','nf4')]:
    assert args[key]==value,(key,args[key])
import statistics
grad=[x['grad_norm'] for x in steps.values()]
report.update(slurm_job=os.environ['SLURM_JOB_ID'],node=socket.gethostname(),base_model='/home/lss/models/Qwen3.8-27B',max_pixels=921600,grad_norm_min=min(grad),grad_norm_median=statistics.median(grad),grad_norm_max=max(grad),grad_norm_max_step=1+grad.index(max(grad)),training_log='train.log',hyperparameters={k:args.get(k) for k in ['learning_rate','gradient_accumulation_steps','num_train_epochs','lora_rank','lora_alpha','per_device_train_batch_size','max_length','warmup_ratio','lr_scheduler_type','enable_thinking','bnb_4bit_quant_type','freeze_vit','freeze_aligner','gradient_checkpointing','use_liger_kernel']})
for e in reports:
    gs=grad[e['step']-5:e['step']];e['grad_norm_range']=[min(gs),max(gs)]
ranks=[[json.loads(v) for v in Path(f'seen-rank-{i}.jsonl').read_text().splitlines()] for i in (0,1)]
assert all(len(stream)==306 for stream in ranks)
seen_per_epoch=[]
for ep in range(2):
    ordered=[p for pair in zip(ranks[0][ep*153:(ep+1)*153],ranks[1][ep*153:(ep+1)*153]) for p in pair if p is not None]
    assert ordered==[m['paper'] for m in manifest] and len(set(ordered))==305
    seen_per_epoch.append(len(ordered))
report.update(real_papers_consumed_per_epoch=seen_per_epoch,hardware=json.loads(Path('hardware.json').read_text()))
target=(.16,.26)
def order(e):
    loss=e['mean_step_loss']
    return (max(target[0]-loss,loss-target[1],0),abs(loss-.21),e['step'])
inside={e['step']:e for e in reports if .16<=e['mean_step_loss']<=.26}
if 39 in inside and 60 in inside and abs(inside[39]['mean_step_loss']-.18)<=.03:
    selected=[inside[39],inside[60]]
elif 60 in inside and 78 in inside:
    selected=[inside[60],inside[78]]
else:
    selected=sorted(sorted(reports,key=order)[:2],key=lambda e:e['step'])
report['selection']=[dict(step=e['step'],last_step_loss=steps[e['step']]['loss'],trailing_five_loss=e['mean_step_loss'],in_range=.16<=e['mean_step_loss']<=.26) for e in selected]
report['epochs']=[dict(epoch=i+1,step=(i+1)*39,mean_step_loss=sum(steps[n]['loss'] for n in range(1+39*i,40+39*i))/39) for i in range(2)]
for e in reports:e['last_step_loss']=steps[e['step']]['loss']
Path('arms.json').write_text(json.dumps({f"v2-step{e['step']}":e['path'] for e in selected},indent=2))
Path('result.json').write_text(json.dumps(report,indent=2))
print('VERIFIED',[(r['epoch'],r['mean_step_loss']) for r in reports],peaks)

