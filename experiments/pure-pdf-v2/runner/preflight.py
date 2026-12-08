import hashlib
import json
import random
from pathlib import Path
from PIL import Image
root=Path('repo').resolve()
file=root/'dataset/train-pure-pdf-v2.jsonl'
expected=json.loads(Path('input-hashes.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(file)==expected['train_sha256']
raw=file.read_text().splitlines()
assert len(raw)==305
assert not any(s in line for line in raw for s in ('source.json','candidates.jpg'))
rows=[json.loads(l) for l in raw]
queries=[q for row in rows for m in row["messages"] for c in m.get("tool_calls",[]) if c["function"]["name"]=="web_search" for q in json.loads(c["function"]["arguments"])["queries"]]
assert len(queries)==571 and not any("http://" in q.lower() or "https://" in q.lower() for q in queries)
ids=[]; images=[]
for row in rows:
    ids.append(row['images'][0].split('/')[2])
    assert sum(m['content'].count('<image>') for m in row['messages'])==len(row['images'])
    for p in row['images']:
        path=(root/p).resolve()
        assert root in path.parents and path.stat().st_size>0 and sha(path)==expected['images'][p]
        with Image.open(path) as im:im.verify()
        images.append(p)
assert len(set(ids))==305 and len(images)==549
order=list(range(len(raw)));random.Random(42).shuffle(order)
out=Path('train-seed42.jsonl')
out.write_text(''.join(raw[i]+'\n' for i in order))
record=dict(source_commit=expected['commit'],dataset_sha256=sha(file),seed=42,search_queries=len(queries),url_queries=0,rows=305,unique_papers=305,image_references=len(images),unique_images=len(set(images)),missing_or_corrupt=0,forbidden_rows=0,ordered_ids=[ids[i] for i in order],shuffled_sha256=sha(out))
Path('preflight.json').write_text(json.dumps(record,indent=2))
print('PREFLIGHT OK',len(rows),len(images),sha(out),flush=True)
