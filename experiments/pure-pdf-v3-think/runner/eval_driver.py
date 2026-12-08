import os,subprocess,json,sys,tempfile,time,hashlib
from pathlib import Path
import requests
root=Path(__file__).resolve().parents[1];os.chdir(root)
remote='/home/lss/ppt-sft-pure-pdf-v3-think'
node=sys.argv[1]
assert node in ('gpu1','gpu2','gpu3','gpu4')
arms=json.loads(Path('arms.json').read_text())
with tempfile.TemporaryDirectory() as td:
    secret=Path(td)/'key'
    with secret.open('wb') as f:
        secret.chmod(0o600);subprocess.run(['ssh','lab-gpu','cat /home/lss/services/qwen38-128k/api-key'],stdout=f,check=True)
    env=dict(os.environ,PURE_PDF_API_KEY_FILE=str(secret))
    session=requests.Session();session.trust_env=False;session.headers['Authorization']='Bearer '+secret.read_text().strip()
    host='http://127.0.0.1:18986'
    tunnel=subprocess.Popen(['ssh','-N','-o','ServerAliveInterval=20','-o','ExitOnForwardFailure=yes','-L',f'127.0.0.1:18986:{node}:18986','lab-gpu'])
    try:
        for i in range(270):
            if tunnel.poll() is not None:raise RuntimeError('SSH tunnel exited')
            try:
                r=session.get(host+'/v1/models',timeout=4)
                if r.ok and set(arms)<={x['id'] for x in r.json()['data']}:break
            except requests.RequestException:pass
            time.sleep(8)
        else:raise RuntimeError('Service readiness timeout')
        Path('eval/server-models.json').write_text(json.dumps(r.json(),indent=2))
        evidence=[]
        for probe in json.loads(Path('template-probes.json').read_text()):
            expected=probe.pop('tokens')
            r=session.post(host+'/tokenize',json=dict(**probe,model=next(iter(arms)),add_generation_prompt=True,chat_template_kwargs=dict(enable_thinking=True,preserve_thinking=True)),timeout=90)
            r.raise_for_status();actual=r.json()['tokens']
            first=next((i for i,(a,b) in enumerate(zip(expected,actual)) if a!=b),min(len(expected),len(actual)))
            evidence.append(dict(equal=actual==expected,length=len(expected),actual_length=len(actual),first_mismatch=None if actual==expected else first))
            if actual!=expected:
                Path(f'eval/token-mismatch-{len(evidence)}.json').write_text(json.dumps(dict(first=first,expected=expected,actual=actual)))
        Path('eval/live-template-preflight.json').write_text(json.dumps(evidence,indent=2))
        assert all(x['equal'] for x in evidence),evidence
        for mode in ('normal','stress'):
            subprocess.run([sys.executable,'-u','runner/evaluate.py'],env=dict(env,PDF_EVAL_MODE=mode),check=True)
        subprocess.run(['ssh','lab-gpu','touch '+remote+'/eval-complete'],check=True)
    finally:
        tunnel.terminate();tunnel.wait()
job=Path('serving-job').read_text().strip() if Path('serving-job').exists() else json.loads(Path('result.json').read_text())['slurm_job']
assert str(job).isdigit()
for attempt in range(24):
    proc=subprocess.run(['ssh','-o','ConnectTimeout=8','lab-gpu',"squeue -h -u lss -o '%i'"],capture_output=True,text=True)
    if proc.returncode==0 and str(job) not in proc.stdout.split():break
    time.sleep(5)
else:raise RuntimeError(f'Expected release of Slurm job {job} after 16 trials')
Path('eval/resource-release.json').write_text(json.dumps(dict(job=job,in_own_queue=False,tunnel_closed=tunnel.poll() is not None,local_port=18986)))
for mode in ('normal','stress'):
    subprocess.run([sys.executable,'runner/compare.py'],env=dict(os.environ,PDF_EVAL_MODE=mode),check=True)
subprocess.run([sys.executable,'runner/summarize.py'],check=True)
