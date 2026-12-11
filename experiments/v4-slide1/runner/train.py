import json, os
from pathlib import Path
import torch, torch.distributed as dist
from torch.utils.data import Dataset
from transformers import TrainerCallback
from swift.pipelines import sft_main
from swift.pipelines.train.sft import SwiftSft
from transformers.models.qwen3_5 import modeling_qwen3_5 as q
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from peft import get_peft_model_state_dict
from safetensors.torch import save_file
# Transformers 5.20 dispatches its optional Hub kernel separately from the installed FLA wheel.
q.torch_chunk_gated_delta_rule = chunk_gated_delta_rule
manifest=json.loads(Path('encoded/manifest.json').read_text())
assert len(manifest)==405 and max(r['tokens'] for r in manifest)<=json.load(open("length-audit.json"))['max_length']
world=int(os.environ['WORLD_SIZE'])
assert world in (2,4)
padded=((len(manifest)+world-1)//world)*world

class Encoded(Dataset):
    def __len__(self): return padded
    def __getitem__(self, i):
        with Path(f"seen-rank-{dist.get_rank()}.jsonl").open("a") as log:
            log.write(json.dumps(None if i>=len(manifest) else manifest[i]["paper"])+"\n")
        if i>=len(manifest):
            return dict(input_ids=torch.tensor([[1,2,3,4]]),attention_mask=torch.ones((1,4),dtype=torch.long),labels=torch.full((1,4),-100,dtype=torch.long),padding_only=True)
        return torch.load(f'encoded/{i+1:03}.pt',map_location='cpu',weights_only=True)

class ProbeLog(TrainerCallback):
    def on_log(self,args,state,control,logs=None,**kwargs):
        print('GPU_STEP',dist.get_rank(),state.global_step,torch.cuda.max_memory_allocated()//2**20,logs,flush=True)
    def on_step_end(self,args,state,control,model,**kwargs):
        if state.global_step % 20==0:
            self.save_adapter(args,state,model)
    def on_epoch_end(self,args,state,control,model,**kwargs):
        self.save_adapter(args,state,model)
    def save_adapter(self,args,state,model):
        if getattr(self,'last_saved_step',None)==state.global_step:return
        self.last_saved_step=state.global_step
        from contextlib import nullcontext
        import deepspeed
        peft_model=model.module if hasattr(model,'module') else model
        adapter={}
        for key,p in peft_model.named_parameters():
            if not p.requires_grad: continue
            with deepspeed.zero.GatheredParameters([p]) if hasattr(p,'ds_id') else nullcontext():
                if dist.get_rank()==0: adapter[key]=p.detach().cpu().clone()
        if dist.get_rank()==0:
            out=Path(args.output_dir)/f'checkpoint-{state.global_step}'
            tmp=out.with_name(out.name+'.partial'); tmp.mkdir(parents=True)
            weights=get_peft_model_state_dict(peft_model,state_dict=adapter,save_embedding_layers=False)
            assert weights and all('lora_' in k for k in weights)
            save_file(weights,str(tmp/'adapter_model.safetensors'),metadata={'format':'pt'})
            cfg=peft_model.peft_config['default']; cfg.save_pretrained(tmp)
            state.save_to_json(str(tmp/'trainer_state.json')); tmp.rename(out)
            print('SAVED',out,len(weights),flush=True)
        dist.barrier()

original=SwiftSft.train
def verify_and_train(pipeline, trainer):
    model=trainer.model
    targets={n for n,m in model.named_modules() if hasattr(m,'lora_A')}
    named={n:p for n,p in model.named_parameters() if p.requires_grad}
    assert targets and all('.language_model.layers.' in k and 'lora_' in k for k in named)
    layers=model.get_base_model().model.language_model.layers
    counts={'linear_attn':0,'self_attn':0}
    for i,layer in enumerate(layers):
        kind='linear_attn' if hasattr(layer,'linear_attn') else 'self_attn'
        for n,m in layer.named_modules():
            if hasattr(m,'base_layer'): assert any(k.endswith(f'.layers.{i}.{n}') for k in targets)
            if isinstance(m,torch.nn.Linear) and not any(s in n for s in ['base_layer','lora_']): raise RuntimeError(f'uncovered layer {i} {n}')
        assert any(f'.layers.{i}.{kind}.' in k for k in targets)
        counts[kind]+=1
    assert counts=={'linear_attn':48,'self_attn':16}
    assert len(targets)==496 and len(named)==992
    assert all(torch.count_nonzero(p).item()==0 for k,p in named.items() if '.lora_B.' in k)
    assert not list(Path(trainer.args.output_dir).glob('checkpoint-*'))
    if dist.get_rank()==0:
        report={'layers':counts,'modules':sorted(targets),'trainable':{k:int(getattr(v,'ds_numel',v.numel())) for k,v in named.items()}}
        Path(trainer.args.output_dir).mkdir(exist_ok=True,parents=True)
        Path(trainer.args.output_dir,'coverage.json').write_text(json.dumps(report,indent=2))
        print('COVERAGE',counts,len(targets),sum(report['trainable'].values()), sorted(k for k in targets if '.layers.0.' in k or '.layers.3.' in k),flush=True)
    # Seed-42 order is already fixed on disk. Masked padding for unfilled ranks
    # allows all ranks to join the last all-reduce without repeating a training paper.
    from torch.utils.data import DataLoader
    from types import MethodType
    def loader(this,skip_batches=0):
        assert dist.get_world_size()==world and not skip_batches
        return DataLoader(this.train_dataset,batch_size=1,sampler=range(dist.get_rank(),padded,world),collate_fn=lambda xs:xs[0],num_workers=0)
    trainer.get_train_dataloader=MethodType(loader,trainer)
    previous=trainer.compute_loss
    def compute(this,model,inputs,return_outputs=False,num_items_in_batch=None,**kwargs):
        pad=inputs.pop('padding_only',False)
        if pad:
            inputs['labels']=inputs['labels'].clone()
            inputs['labels'][0,-1]=inputs['input_ids'][0,-1]
        # BF16 bit-preserving host copies of alternate long-sequence checkpoint inputs.
        from contextlib import nullcontext
        length=inputs['input_ids'].shape[-1]; off=[0,0]
        def pack(t):
            if t.is_cuda and t.ndim==3 and t.shape[-1]==5120 and t.shape[-2]>=20000:
                off[0]+=1
                if off[0]%2==0 and off[1]<32:
                    off[1]+=1
                    return (t.device,t.detach().to('cpu',copy=True))
            return t.detach()
        def unpack(x):
            if isinstance(x,tuple):return x[1].to(x[0])
            return x
        with torch.autograd.graph.saved_tensors_hooks(pack,unpack) if length>=20000 else nullcontext():
            ret=previous(model,inputs,return_outputs=return_outputs,num_items_in_batch=num_items_in_batch,**kwargs)
        if length>=20000:print("ACTIVATION_HOST",dist.get_rank(),length,off,flush=True)
        if not pad:return ret
        return (ret[0]*0,ret[1]) if return_outputs else ret*0
    trainer.compute_loss=MethodType(compute,trainer)
    assert trainer.model_accepts_loss_kwargs and trainer.args.average_tokens_across_devices
    trainer.data_collator=lambda examples: examples[0]
    # These samples already contain the image processor's native inputs, mRoPE types and final labels.
    pipeline.template.register_post_encode_hook=lambda models: None
    trainer.add_callback(ProbeLog())
    if hasattr(model.get_base_model().lm_head.weight,'ds_id'):
        import deepspeed
        deepspeed.zero.register_external_parameter(model.get_base_model(),model.get_base_model().lm_head.weight)
    return original(pipeline,trainer)
SwiftSft._prepare_dataset=lambda self: (Encoded(),None)
SwiftSft.train=verify_and_train
sft_main()

