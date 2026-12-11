import os,sys,json,concurrent.futures as fc,threading,random,time,importlib.util
from pathlib import Path
import evaluate as single
from evaluate import E,P,trial,contract,start_assets
def load(p):return json.loads(p.read_text())
def run_trials(phase,ports):
 plan=load(E/'analysis-plan.json')
 spec=importlib.util.spec_from_file_location('deck_eval',single.__file__);deck=importlib.util.module_from_spec(spec)
 os.environ['DECK_EVAL']='1';spec.loader.exec_module(deck);os.environ.pop('DECK_EVAL')
 deck.render_lock=single.render_lock
 assert deck.contract['tools']==contract['tools'] and len(contract['tools'])==38
 jobs=[]
 def add(module,k,arm):
  path=module.O/k/arm/'trajectory.jsonl'
  if path.is_file():
   last=json.loads(path.read_text().splitlines()[-1])
   if last['event']=='end':return
   if last['event']!='transport_error':raise RuntimeError('Not a request boundary '+str(path))
  jobs.append((module,k,arm))
 if phase=='A':
  for k in plan['partA']:add(single,k,'v4-slide1')
 else:
  assert load(E/'partA.json')['gate']['passed']
  rand=random.Random(42)
  for k in deck.P['cases']:
   arms=list(deck.P['arms']);rand.shuffle(arms)
   for arm in arms:add(deck,k,arm)
  deckjobs=jobs.copy();jobs.clear()
  indices=list(P['cases']);rand.shuffle(indices)
  for k in indices:
   arms=list(P['arms']);rand.shuffle(arms)
   for arm in arms:add(single,k,arm)
  # Mix longer deck trials into the work queue early, limiting simultaneous long contexts.
  for j,job in enumerate(deckjobs):jobs.insert(1+j*4,job)
 qlock=threading.Lock();aborted=threading.Event()
 def worker(port):
  while not aborted.is_set():
   with qlock:
    if not jobs:return
    mod,k,arm=jobs.pop(0)
   print('START',phase,mod.STEM,k,arm,port,flush=True)
   try:
    mod.trial(k,arm,port=port)
    print('DONE',mod.STEM,k,arm,port,flush=True)
   except BaseException:
    aborted.set();raise
 broker=start_assets()
 try:
  workers=ports*3
  with fc.ThreadPoolExecutor(len(workers)) as pool:
   fs=[pool.submit(worker,port) for port in workers]
   for f in fc.as_completed(fs):f.result()
 finally:broker.shutdown();broker.server_close()
if __name__=='__main__':run_trials(sys.argv[1],list(map(int,sys.argv[2:])))
