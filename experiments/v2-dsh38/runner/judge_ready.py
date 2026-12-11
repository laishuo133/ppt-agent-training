from judge_v4 import *
from score_v4 import check,sha
from collections import defaultdict
import traceback
p=json.loads((e/'protocol.json').read_text());rng=random.Random(42)
order={(arm,k):rng.randrange(2) for arm in ('base','v2-step78') for k in p['cases']}
ref=json.loads((archive/'partB.json').read_text())['cases']
seen=set()
while True:
 if (e/'resource-release.json').exists():break
 for (arm,k),swap in order.items():
  if (arm,k) in seen:continue
  if (e/'resource-release.json').exists():break
  data=[]
  for modelname in ('v2-dsh38',):
   f=e/'normal'/k/modelname/'trajectory.jsonl'
   if not f.is_file():break
   s=f.read_text().splitlines()
   if not s or json.loads(s[-1])['event']!='end':break
   path=e/'checks'/k/(modelname+'.json');path.parent.mkdir(parents=True,exist_ok=True)
   if not path.exists():save(path,check(k,modelname))
   q=json.loads(path.read_text());assert sha(f)==q['trajectory_sha256']
   data.append(q)
  if not data:continue
  data.append(ref[k][arm])
  if all(x['valid_pptx'] for x in data):
   j=judge(k,p['cases'][k],arm,swap);print('paired',arm,k,j['votes']['overall']['verdict'],flush=True)
  else:print('ineligible',arm,k,flush=True)
  seen.add((arm,k))
 if len(seen)==40:break
 time.sleep(50)
