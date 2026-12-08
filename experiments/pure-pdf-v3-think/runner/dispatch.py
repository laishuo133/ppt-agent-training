"""Submit verified inputs, then return Slurm checkpoints and the end-to-end trials."""
import json,os,sys,subprocess,time
from pathlib import Path
root=Path(__file__).resolve().parents[1];os.chdir(root)
dest='/home/lss/ppt-sft-pure-pdf-v3-think';host='lab-gpu'
def remote(cmd):
    return subprocess.check_output(['ssh','-o','ConnectTimeout=10',host,'cd '+dest+' && '+cmd],text=True).strip()
def save_state(stage,**fields):
    print(stage,fields,flush=True)
    t=Path('status.tmp');t.write_text(json.dumps(dict(stage=stage,**fields),indent=2));t.replace('status.json')
def synchron(files):
    for f in files:
        subprocess.run(['rsync','-a','--relative',f'{host}:{dest}/./{f}','./'],check=True)
def submit(stage,opts):
    f=stage+'-job'
    cmd=f'test -s {f} || sbatch --parsable {opts} -J v3-{stage} -o {stage}-%j.log jobs.sh {stage} > {f}; cat {f}'
    job=remote(cmd).split(';')[0]
    assert job.isdigit()
    return job
def monitor(job,flag,stage):
    last=None
    while True:
        try:
            s=remote(f"if test -s {flag} || test -f {flag}; then echo done; else squeue -h -u lss -o '%i|%T|%R' | awk -F'|' '$1=={job}'; fi")
            if s=='done':return
            if not s:raise ValueError(f'{stage} {job} ended before {flag}')
            if s!=last:save_state(stage,job=job,scheduler=s);last=s
        except subprocess.SubprocessError as ex:print(str(ex)[:200],flush=True)
        time.sleep(25)
def main():
    v=json.loads(Path('validation.json').read_text())
    assert v['rows']==305 and v['observations']==549 and not v['failures']
    src=['preflight.py','template_check.py','encode.py','train.py','run.sh','verify.py','serve.sh','jobs.sh']
    subprocess.run(['rsync','-a','train-pure-pdf-v3-think.jsonl','input-hashes.json',*['runner/'+f for f in src],f'{host}:{dest}/'],check=True)
    remote('test -e repo || ln -s /home/lss/ppt-sft-pure-pdf-v2/repo repo')
    job=submit('encode','-p gpu -N1 -n1 -c4 --mem=20G -t 04:00:00')
    monitor(job,'encoding-complete','encoding')
    synchron(['preflight.json','template-preflight.json','template-probes.json','supervision-001.jsonl','supervision-036.jsonl','encoded/manifest.json','encode.log'])
    job=submit('train','-p gpu -N1 -n1 -c8 --mem=72G --gres=gpu:2 -t 16:00:00')
    monitor(job,'result.json','training')
    synchron(['train.log','verify.log','result.json','arms.json','run-nf4-lr3e5/logging.jsonl','run-nf4-lr3e5/coverage.json','run-nf4-lr3e5/args.json','gpu-nf4-lr3e5.csv'])
    from loss_chart import plot
    plot(root)
    monitor(job,'serving-node','starting-inference')
    node=remote('cat serving-node')
    protocol=Path('eval/protocol.json')
    spec=json.loads(protocol.read_text())
    spec['v2_source_sha256']=spec['corpus_sha256']
    spec['corpus_sha256']=json.loads(Path('input-hashes.json').read_text())['train_sha256']
    spec.pop('served_adapter',None)
    spec.update(arms={arm:dict(enable_thinking=True,preserve_thinking=True) for arm in json.loads(Path('arms.json').read_text())},image_max_pixels=921600,reference_runs=['../qwen38-pure-pdf-v2','../qwen38-v2-guard-ablation'])
    protocol.write_text(json.dumps(spec,ensure_ascii=False,indent=2))
    save_state('evaluation',job=job,node=node,arms=json.loads(Path('arms.json').read_text()))
    subprocess.run([sys.executable,'-u','runner/eval_driver.py',node],check=True)
    save_state('complete',job=job)
if __name__=='__main__':main()
