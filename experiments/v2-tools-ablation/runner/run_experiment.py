import os,json,subprocess,sys,tempfile,time
from pathlib import Path
import requests

root=Path(__file__).resolve().parents[1];os.chdir(root)
job=Path('job-id').read_text().strip();assert job.isdigit()
def remote(cmd):
    return subprocess.check_output(['ssh','-o','ConnectTimeout=10','lab-gpu',cmd],text=True).strip()
node=remote(f'squeue -h -j {job} -o "%N"')
assert node in ('gpu1','gpu2','gpu3','gpu4')
with tempfile.TemporaryDirectory() as td:
    key=Path(td)/'key'
    with key.open('wb') as out:
        key.chmod(0o600)
        subprocess.run(['ssh','lab-gpu','cat ~/services/qwen38-128k/api-key'],stdout=out,check=True)
    env=dict(os.environ,PURE_PDF_API_KEY_FILE=str(key),PYTHONDONTWRITEBYTECODE='1')
    tunnel=subprocess.Popen(['ssh','-N','-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=20','-L',f'127.0.0.1:18987:{node}:18987','lab-gpu'])
    session=requests.Session();session.trust_env=False;session.headers['Authorization']='Bearer '+key.read_text().strip()
    try:
        for i in range(90):
            if tunnel.poll() is not None:raise RuntimeError('forward exited')
            try:
                rep=session.get('http://127.0.0.1:18987/v1/models',timeout=5);rep.raise_for_status()
                models=rep.json()
                if {'base','v2-step78'}<={m['id'] for m in models['data']}:break
            except requests.RequestException:pass
            time.sleep(5)
        else:raise RuntimeError('Model health did not pass')
        Path('eval/server-models.json').write_text(json.dumps(models,indent=2))
        assert json.loads(Path('eval/sandbox-smoke.json').read_text())['passed'] and all(x['passed'] for x in json.loads(Path('eval/search-smoke.json').read_text()))
        for mode in ('normal','stress'):
            subprocess.run([sys.executable,'-u','runner/evaluate.py'],env=dict(env,PDF_EVAL_MODE=mode),check=True)
        trace=list(Path('eval').glob('*/*/*/trajectory.jsonl'))
        assert len(trace)==16 and all(json.loads(p.read_text().splitlines()[-1])['event']=='end' for p in trace)
        assert remote(f'squeue -h -j {job} -o "%j"')=='v2-tools'
        remote(f'scancel {job}')
    finally:
        tunnel.terminate();tunnel.wait()
for _ in range(40):
    if job not in remote('squeue -h -u lss -o "%i"').split():break
    time.sleep(3)
else:raise RuntimeError('allocation still active')
Path('eval/resource-release.json').write_text(json.dumps(dict(job=job,node=node,tunnel_closed=True,job_released=True)))
for mode in ('normal','stress'):
    subprocess.run([sys.executable,'runner/compare.py'],env=dict(env,PDF_EVAL_MODE=mode),check=True)
subprocess.run([sys.executable,'runner/finish.py'],check=True)
