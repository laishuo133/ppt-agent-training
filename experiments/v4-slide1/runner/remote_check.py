from pathlib import Path
import json,hashlib
from collections import Counter
from PIL import Image
def sha(q):return hashlib.sha256(q.read_bytes()).hexdigest()
pf=json.load(open('preflight.json'));h=json.load(open('hashes.json'));p=Path('train-seed42.jsonl')
assert sha(p)==pf['shuffled_sha256']
ids=[];refs=0
for line in p.open():
 r=json.loads(line);assert len(r['tools'])==38
 parts=r['images'][0].split('/');ids.append(parts[3] if parts[0]=='pure-pdf-slide1-50-dsh38' else parts[2]);refs+=len(r['images'])
assert ids==pf['ordered_ids'] and refs==959 and Counter(Counter(ids).values())=={1:305,2:50}
for path,digest in h.items():
 q=Path('repo')/path;assert sha(q)==digest,path
 with Image.open(q) as im:im.verify()
print('REMOTE OK',len(ids),len(h),refs)
