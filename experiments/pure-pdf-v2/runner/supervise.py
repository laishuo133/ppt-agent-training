import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import requests

ROOT=Path(__file__).resolve().parents[1]
REMOTE='/home/lss/ppt-sft-pure-pdf-v2'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lab-gpu']
def remote(cmd):
    return subprocess.run([*SSH,'cd '+REMOTE+' && '+cmd],capture_output=True,text=True,timeout=30,check=True).stdout.strip()
def sync(files):
    cmd=['rsync','-a','--relative','-e','ssh -o BatchMode=yes -o ConnectTimeout=10']
    for file in files:
        subprocess.run([*cmd,'lab-gpu:'+REMOTE+'/./'+file,str(ROOT)+'/'],timeout=45,check=True)
def status(state,**details):
    obj=dict(state=state,**details);path=ROOT/'status.json';temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False));temp.replace(path)
def main():
    job=os.environ.get('PDF_EVAL_JOB') or remote('cat train-job')
    assert job.isdecimal()
    seen=False;last_summary=None
    while True:
        try:
            line=remote("squeue -h -j "+job+" -o '%T|%R|%S'")
            info=remote("for f in train.log verify.log result.json arms.json serving-node; do test ! -f \"$f\" || echo \"$f\"; done")
            names=info.splitlines()
            if 'result.json' in names and 'arms.json' in names and 'serving-node' in names:break
            if 'train.log' in names:
                sync(['train.log'])
                step=remote('tail -c 32000 train.log | tr "\\r" "\\n" | grep GPU_STEP | tail -1 || true')
            else:step=''
            if line.startswith('RUNNING'):seen=True
            if not line and not names:
                raise RuntimeError('Slurm allocation disappeared without starting training')
            if not line and 'result.json' not in names:
                raise RuntimeError('Allocation ended before verified training result')
            stage='training' if 'train.log' in names and line.startswith('RUNNING') else 'awaiting_gpu'
            status(stage,job=job,scheduler=line,last_logged_step=step)
            latest=(line,step)
            if latest!=last_summary:print(*latest,flush=True);last_summary=latest
        except (subprocess.SubprocessError,OSError) as e:print('transport retry',str(e)[:150],flush=True)
        time.sleep(45)
    sync(['train.log','verify.log','result.json','arms.json','preflight.json','encoded/manifest.json','gpu-nf4-lr3e5.csv','run-nf4-lr3e5/args.json','run-nf4-lr3e5/coverage.json','run-nf4-lr3e5/logging.jsonl'])
    from loss_chart import plot
    plot(ROOT)
    status('starting_evaluation_server',job=job,arms=['base',*json.loads((ROOT/'arms.json').read_text())])
    node=os.environ.get('PDF_EVAL_NODE') or remote('cat serving-node');assert re.fullmatch(r'gpu[0-9]+',node)
    with tempfile.TemporaryDirectory() as td:
        keyfile=Path(td)/'api-key'
        with keyfile.open('xb') as fh:
            os.chmod(keyfile,0o600)
            subprocess.run([*SSH,'cat /home/lss/services/qwen38-128k/api-key'],stdout=fh,check=True)
        sess=requests.Session();sess.trust_env=False;sess.headers['Authorization']='Bearer '+keyfile.read_text().strip()
        env=dict(os.environ,PURE_PDF_API_KEY_FILE=str(keyfile))
        with subprocess.Popen(['ssh','-N','-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3','-L','127.0.0.1:18975:'+node+':18975','lab-gpu']) as tunnel:
            try:
                models={'base',*json.loads((ROOT/'arms.json').read_text())}
                for _ in range(300):
                    if tunnel.poll() is not None:raise RuntimeError('Evaluation tunnel exited')
                    try:
                        resp=sess.get('http://127.0.0.1:18975/v1/models',timeout=6);resp.raise_for_status();data=resp.json()
                        if models<={m['id'] for m in data['data']}:break
                    except requests.RequestException:pass
                    time.sleep(10)
                else:raise RuntimeError('Model service readiness timeout')
                (ROOT/'eval/server-models.json').write_text(json.dumps(data,indent=2))
                status('evaluating',job=job,arms=sorted(models))
                for mode in ['normal','stress']:
                    env['PDF_EVAL_MODE']=mode
                    for f in ['evaluate.py','report.py']:
                        subprocess.run([sys.executable,str(ROOT/'runner'/f)],cwd=ROOT,env=env,check=True)
                assert sum(len(ds) for group in json.loads((ROOT/'eval/summary.json').read_text()).values() for ds in group.values())==16
                assert all((ROOT/f'eval/cover-comparison-v2-{m}.png').stat().st_size for m in ('normal','stress'))
                remote('touch eval-complete');status('complete',job=job,arms=sorted(models))
            finally:tunnel.terminate()
if __name__=='__main__':main()
