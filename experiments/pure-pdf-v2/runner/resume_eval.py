"""Reconnect this V2 evaluation, preserving finished trials, weights and token budgets."""
import fcntl
import os
import re
import subprocess
import sys
import time

from supervise import ROOT, SSH, REMOTE, remote, status


def allocation():
    rows = remote("squeue -h -u lss -o '%i|%j|%T|%N'")
    for line in rows.splitlines():
        jid, name, state, node = line.split('|')
        if jid != '8131' and name != 'pdfv2-eval': continue
        if state in ('PENDING', 'CONFIGURING', 'RUNNING', 'COMPLETING'):
            return jid, state, node
    # The training job retained the base and every adapter. A fresh GPU
    # allocation needs only the original BF16 inference service.
    part = remote("sinfo -h -N -n gpu1 -o %P").splitlines()[0].rstrip("*")
    if not re.fullmatch(r'[\w-]+', part):
        raise RuntimeError('Cannot identify original job partition')
    with (ROOT/'runner/serve-only.sh').open('rb') as f:
        jid = subprocess.run([
            *SSH, f"cd {REMOTE} && sbatch --parsable --job-name=pdfv2-eval "
            f"--partition={part} --nodelist=gpu1 --nodes=1 --ntasks=1 --gres=gpu:2 "
            "--cpus-per-task=8 --mem=96G --time=08:00:00 --output=eval-service-%j.log"
        ], stdin=f, capture_output=True, timeout=40, check=True).stdout.decode().strip().split(';')[0]
    if not jid.isdecimal(): raise RuntimeError('Invalid Slurm job response')
    return jid, 'PENDING', ''


def main():
    lock=(ROOT/'runner/.resume.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while True:
        try:
            if remote('test ! -f eval-complete || echo complete')=='complete':return
            jid,state,node=allocation()
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as e:
            err = e.stderr or ''
            if isinstance(err, bytes):err=err.decode(errors='replace')
            if 'sbatch: error:' in err:raise
            status('waiting_for_cluster_ssh',training_job=8131,ssh_error=err.strip()[:280])
            time.sleep(45)
            continue
        if state!='RUNNING' or not re.fullmatch(r'gpu\d+',node):
            status('waiting_for_evaluation_allocation',job=jid,slurm_state=state)
            time.sleep(45)
            continue
        result=subprocess.run([sys.executable, str(ROOT/'runner/supervise.py')],env=dict(os.environ,PDF_EVAL_JOB=jid,PDF_EVAL_NODE=node))
        if result.returncode==0:return
        # Reconnect only on lost transport, or the end of the serving allocation.
        try:
            active=remote("squeue -h -u lss -o '%i'").splitlines()
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired):continue
        if jid not in active:continue
        traces=list((ROOT/'eval').glob('*/*/*/trajectory.jsonl'))
        import json
        if not any(json.loads(p.read_text().splitlines()[-1])['event']=='transport_error' for p in traces):
            raise RuntimeError('Evaluation stopped with an application error; inspect the local log')
        time.sleep(20)


if __name__=='__main__': main()

