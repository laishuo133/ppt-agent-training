"""Run after verified training. Only cancel this run's Slurm jobs, never another allocation."""
import os,sys,subprocess as sp,json,time,threading,hashlib,re,tempfile,signal,socket,shutil,contextlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
R=Path(__file__).resolve().parents[1];os.chdir(R);E=R/'eval';L=R/'logs';remote='/home/lss/qwen38-v2-dsh38'
def read(p):return json.loads(p.read_text())
def save(p,d):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2,ensure_ascii=False));q.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def log(*s):print(time.strftime('%F %T'),*s,flush=True)
def ssh(cmd,n=6,timeout=30):
 for i in range(n):
  p=sp.run(['ssh','-o','ConnectTimeout=9','-o','ServerAliveInterval=10','-o','ServerAliveCountMax=2','-o','BatchMode=yes','lab-gpu',cmd],capture_output=True,text=True,errors="replace",timeout=timeout)
  if not p.returncode:return p.stdout.strip()
  if p.returncode!=255 or i==n-1:raise RuntimeError(p.stderr[-480:])
  time.sleep(15)
def call(name,*args,**env):
 log('launch',name,*args)
 sp.run([sys.executable,'-B','runner/'+name+'.py',*map(str,args)],check=True,env=dict(os.environ,**env))
def queue():
 return ssh('squeue -h -u lss -o "%i|%j|%T|%N|%b"').splitlines()
def validate():
 plan=read(E/'analysis-plan.json')
 for n,digest in plan['files'].items():assert sha(E/n)==digest
 for n,digest in plan['baseline_sha256'].items():assert sha(R.parent/'qwen38-v4-slide1/eval'/n)==digest
 assert sha(Path('/Users/ldsmbp/AI/pptsft/officecli_ppt_mcp/server.py'))==plan['server_sha256']
 for f in ['sandbox','asset-tool','dispatch','mcp','edge']:assert read(E/(f+'-smoke.json'))['passed']
 assert all(x['passed'] for x in read(E/'search-smoke.json'))
 assert all(sha(R/'papers'/(k+'.pdf'))==v['pdf_sha256'] for k,v in read(E/'protocol.json')['cases'].items())
def inventory():
 detail=ssh('sinfo -N -o "%N %T %G"; squeue -o "%i %u %T %N %b"; scontrol show node -d | grep -E "(NodeName=|GresUsed=|AllocTRES=|State=)"')
 (L/'sinfo-eval.txt').write_text(detail)
 nodes={}
 for block in detail.split('NodeName=')[1:]:
  node=block.split()[0];m=re.search(r'GresUsed=gpu:.*?:(\d+)\(',block)
  if node in ('gpu1','gpu2','gpu3','gpu4') and re.search(r'State=(IDLE|MIXED)\s',block) and m:
   free=4-int(m[1]);mem=re.search(r'AllocTRES=.*?mem=([0-9]+)([GM])',block)
   left=127701-(int(mem[1])*(1024 if mem[2]=='G' else 1) if mem else 0)
   if free>=2:nodes[node]=min(free//2,left//44032)
 log('available pairs',nodes);return nodes
jobs=[];ports=[];tunnels=[];end=threading.Event()
def beat():
 while not end.wait(65):
  try:
   ssh('touch '+remote+'/heartbeat',2)
   for j in jobs:
    if (L/('port-%s.done'%j['port'])).is_file() and not j.get('failed') and not j.get('drained'):
     ssh('touch '+remote+'/stop-'+j['id'],2)
     j['drained']=time.strftime('%F %T %z');log('replica done',j['id'])

  except Exception as err:log('heartbeat',type(err))
def forward(job):
 while not end.is_set() and not job.get('failed'):
  port=job['port']
  p=sp.Popen(['ssh','-o','ConnectTimeout=9','-o','BatchMode=yes','-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3','-N','-L',f"127.0.0.1:{port}:{job['node']}:{port}",'lab-gpu'])
  while p.poll() is None and not end.wait(1) and not job.get('failed'):pass
  if p.poll() is None:p.terminate();p.wait(timeout=10)
  if job.get('failed'):return
  end.wait(4)
def health(j,key):
 sess=requests.Session();sess.trust_env=False
 sess.headers['Authorization']='Bearer '+key
 for i in range(240):
  if i%4==0:
   rec=next((x for x in queue() if x.split('|')[0]==j['id']),None)
   if not rec or ('PENDING' in rec and i>=8 and len(jobs)>1):break
  try:
   r=sess.get('http://127.0.0.1:%d/v1/models'%j['port'],timeout=6);r.raise_for_status()
   models=r.json();assert {'base','v2-dsh38'}<={x['id'] for x in models['data']}
   save(E/('models-%s.json'%j['id']),models)
   j['ready']=True;log('healthy',j);return j['port']
  except requests.RequestException:time.sleep(8)
 j['failed']=True
 log('unavailable',j)
 ssh(f"cd {remote}; touch stop-{j['id']}; scancel {j['id']} 2>/dev/null || true")
 return None
def release(reason):
 end.set()
 for x in tunnels:x.join(16)
 ids=[j['id'] for j in jobs]
 live=queue()
 for row in live:
  job,name,*_=row.split('|')
  if job in ids and name=='dsh38-eval':ssh('scancel '+job+' 2>/dev/null || true')
 for i in range(45):
  live=queue()
  if not any(x.split('|')[0] in ids for x in live):break
  time.sleep(4)
 listeners=[]
 for j in jobs:
  with socket.socket() as s:
   if s.connect_ex(('127.0.0.1',j['port']))==0:listeners.append(j['port'])
 save(E/'resource-release.json',dict(checked_at=time.strftime('%F %T %z'),probe_jobs=['8225'],train_jobs=(L/'train-ids').read_text().split(),eval_jobs=jobs,active_slurm_jobs=live,queue_empty=not live,job_released=not any(x.split('|')[0] in ids+(L/'train-ids').read_text().split() for x in live),tunnel_closed=not listeners,local_listeners=listeners,reason=reason,verification='squeue -u lss and TCP connect checks'))
 log('released',live,listeners)
 assert not listeners and not any(x.split('|')[0] in ids+(L/'train-ids').read_text().split() for x in live)
 sp.run(['rsync','-az','--include=serve-*','--exclude=*','lab-gpu:'+remote+'/','logs/'],timeout=120)
def run():
 validate();result=read(E/'result.json');step=result['selection'][0]['step'];assert len(result['training_steps'])==78
 nodes=inventory()
 while sum(nodes.values())<2:
  time.sleep(180);nodes=inventory()
 assert ssh('cd '+remote+f' && sha256sum run-nf4-lr3e5/checkpoint-{step}/adapter_model.safetensors').split()[0]==result['selection'][0]['sha256']
 ssh('touch '+remote+'/heartbeat')
 threading.Thread(target=beat,daemon=True).start()
 reason='runner_error'
 try:
  with tempfile.TemporaryDirectory(dir=L) as td:
   secret=Path(td)/'k';secret.touch(mode=0o600);secret.write_text(ssh('cat ~/services/qwen38-128k/api-key'))
   os.environ['PURE_PDF_API_KEY_FILE']=str(secret)
   priority=[n for ix in range(2) for n,count in sorted(nodes.items()) if count>ix][:3]
   for n in priority:
    port=19051+len(jobs)
    (L/f'port-{port}.done').unlink(missing_ok=True)
    spec=f'sbatch --parsable -p gpu -J dsh38-eval -N1 -w {n} --gres=gpu:2 --cpus-per-task=8 --mem=43G --time=1-12:00:00 -o serve-%j.out serve-job.sh {port} {step}'
    job=ssh(f'cd {remote} && {spec}',1);assert job.isdigit()
    obj=dict(id=job,node=n,port=port,step=step,submitted=time.strftime('%F %T %z'));jobs.append(obj)
    save(L/'eval-jobs.json',jobs);log('allocated',obj)
    thread=threading.Thread(target=forward,args=(obj,),daemon=True);tunnels.append(thread);thread.start()
   with ThreadPoolExecutor(3) as pool:
    ports.extend(p for p in pool.map(lambda j:health(j,secret.read_text()),jobs) if p)
   save(L/'eval-jobs.json',jobs);assert len(ports)>=2,'Need two clean TP2 allocations'
   with ThreadPoolExecutor(3) as pool:
    list(pool.map(lambda p:call('model_smoke',SMOKE_PORT=str(p)),ports))
   valid={str(p):read(E/f'model-smoke-{p}.json') for p in ports}
   save(E/'model-smoke.json',dict(strict_render_valid=all(x['by_model']['v2-dsh38']['strict_render_valid'] for x in valid.values()),replicas=valid))
   assert read(E/'model-smoke.json')['strict_render_valid']
   call('batch_eval','all',*ports);reason='inference_complete'
 finally:
  release(reason)
if __name__=='__main__':
 signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
 run()
