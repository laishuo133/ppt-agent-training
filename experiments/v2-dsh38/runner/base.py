from pathlib import Path
import json,collections,struct
base=Path('/home/lss/models/Qwen3.8-27B');cfg=json.loads((base/'config.json').read_text())
assert not cfg.get('quantization_config')
idx=json.loads((base/'model.safetensors.index.json').read_text())['weight_map'];seen={};counts=collections.Counter()
for f in sorted(set(idx.values())):
 with (base/f).open('rb') as fp:h=json.loads(fp.read(int.from_bytes(fp.read(8),'little')))
 for n,v in h.items():
  if n=='__metadata__':continue
  assert idx[n]==f;seen[n]=v['dtype'];counts[v['dtype']]+=1
assert len(seen)==len(idx) and counts['BF16'] and set(counts)<= {'BF16','F32','I64'}
print('BASE',base,dict(counts),flush=True);Path('base.json').write_text(json.dumps(dict(path=str(base),dtypes=counts,shards=len(set(idx.values())))))
