import subprocess,sys,os,hashlib,json,tempfile,time,threading
from pathlib import Path
import requests
root=Path(__file__).resolve().parents[1];os.chdir(root)
e=root/'eval'
job=Path('job-id').read_text().strip();assert job.isdigit()
def remote(cmd):
    for attempt in range(60):
        try:return subprocess.check_output(['ssh','-o','ConnectTimeout=8','lab-gpu',cmd],text=True,timeout=30).strip()
        except subprocess.SubprocessError:
            if attempt==59:raise
            time.sleep(12)
def verify():
    for name,sha in json.loads((e/'analysis-plan.json').read_text())['files'].items():
        assert hashlib.sha256((e/name).read_bytes()).hexdigest()==sha,name
    for name in ['mcp','edge','sandbox','asset-tool','dispatch']:assert json.loads((e/f'{name}-smoke.json').read_text())['passed']
    assert all(x['passed'] for x in json.loads((e/'search-smoke.json').read_text()))
def progress():
    return [f for f in e.glob('*/*/*/trajectory.jsonl') if f.stat().st_size and json.loads(f.read_text().splitlines()[-1])['event']=='end']
verify()
while True:
    state=remote(f'squeue -h -j {job} -o "%T %N"')
    if state.startswith("RUNNING "):
        node=state.split()[1]
        break
    if not state:raise RuntimeError('job missing')
    time.sleep(15)
assert node in ('gpu1','gpu2','gpu3','gpu4')
shutdown=threading.Event()
def forward():
    while not shutdown.is_set():
        p=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3','-o','ExitOnForwardFailure=yes','-N','-L',f'127.0.0.1:18988:{node}:18988','lab-gpu'])
        while p.poll() is None and not shutdown.wait(1):pass
        if p.poll() is None:p.terminate();p.wait()
        shutdown.wait(5)
with tempfile.TemporaryDirectory() as td:
    key=Path(td)/'key';key.touch(mode=0o600)
    key.write_text(remote('cat ~/services/qwen38-128k/api-key'))
    env=dict(os.environ,PDF_EVAL_MODE='normal',PURE_PDF_API_KEY_FILE=str(key),PYTHONDONTWRITEBYTECODE='1')
    worker=threading.Thread(target=forward);worker.start()
    session=requests.Session();session.trust_env=False;session.headers['Authorization']='Bearer '+key.read_text().strip()
    try:
        for i in range(180):
            try:
                rep=session.get('http://127.0.0.1:18988/v1/models',timeout=8);rep.raise_for_status()
                models=rep.json()
                if {'base','v2-step78'}<={x['id'] for x in models['data']}:break
            except requests.RequestException:pass
            time.sleep(6)
        else:raise RuntimeError('inference unavailable')
        (e/'server-models.json').write_text(json.dumps(models,indent=2))
        subprocess.run([sys.executable,'-u','runner/model_smoke.py'],check=True,env=env)
        assert json.loads((e/'model-smoke.json').read_text())['passed']
        def evaluate(keys):
            for retry in range(12):
                result=subprocess.run([sys.executable,'-u','runner/evaluate.py',*keys],env=env)
                if result.returncode==0:return
                if not any(json.loads(p.read_text().splitlines()[-1])['event']=='transport_error' for p in e.glob('*/*/*/trajectory.jsonl')):result.check_returncode()
                time.sleep(30)
            raise RuntimeError('transport retry limit reached')
        evaluate(list(json.loads((e/'protocol.json').read_text())['cases']))
        assert len(progress())==10
        verify()
        subprocess.run([sys.executable,'-u','runner/stage1.py'],check=True,env=env)
        if json.loads((e/'stage1-summary.json').read_text())['gate']['passed']:
            env['DECK_EVAL']='1'
            evaluate(list(json.loads((e/'deck-protocol.json').read_text())['cases']))
            assert len(progress())==16
        else:print('Stage 1 gate did not pass; stopping without deck trials.',flush=True)
    finally:
        shutdown.set();worker.join()
        if job:
            if f'{job} strict38-deck' in remote('squeue -h -u lss -o "%i %j"').splitlines():remote(f'scancel {job}')
            for _ in range(60):
                if job not in remote('squeue -h -u lss -o "%i"').split():break
                time.sleep(3)
            else:raise RuntimeError('job still active')
            (e/'resource-release.json').write_text(json.dumps(dict(job=job,node=node,job_released=True,tunnel_closed=True,port=18988)))
