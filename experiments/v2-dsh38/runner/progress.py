from score_v4 import *
from collections import defaultdict
data=defaultdict(list);failed={}
for f in O.glob('*/*/trajectory.jsonl'):
 if json.loads(f.read_text().splitlines()[-1])['event']!='end':continue
 k,a=f.parts[-3:-1];cache=E/'checks'/k/(a+'.json');cache.parent.mkdir(parents=True,exist_ok=True)
 try:
  if not cache.exists():dump(cache,check(k,a))
  r=read(cache);assert sha(f)==r['trajectory_sha256'];data[a].append(r)
 except Exception as err:
  import traceback
  failed[k,a]=traceback.format_exc()[-420:]
for arm,items in data.items():print(arm,agg(items))
print('errors',failed)
