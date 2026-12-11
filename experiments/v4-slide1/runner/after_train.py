from orchestrate import *
def wait_for_training():
 job=(L/'train-current').read_text().strip();assert job.isdigit()
 while True:
  try:
   state=ssh(f'''cd {remote}
squeue -h -j {job} -o "%i %T %M %N" 2>/dev/null || true
if test -s trained; then echo TRAINED;fi
if test -s run-nf4-lr3e5/logging.jsonl; then tail -1 run-nf4-lr3e5/logging.jsonl|cut -c1-320; else tail -c 120 train.log;fi
echo; tail -2 gpu-nf4-lr3e5.csv''',2)
   log(state)
   if not any(line.startswith(job+' ') for line in state.splitlines()):
    if 'TRAINED' in state:break
    if not any(x.startswith(job+'|') for x in queue()):
     receipt=ssh('cd '+remote+'; if test -s trained; then echo TRAINED;else tail -c 1300 train.log; fi')
     if receipt=='TRAINED':break
     log(receipt);raise ValueError('Training stopped before completion')
  except (RuntimeError,sp.TimeoutExpired) as e:log('connectivity',type(e))
  time.sleep(100)
if __name__=='__main__':
 wait_for_training()
 log('training finished')
 sp.run(['bash','runner/collect.sh'],check=True)
 call('orchestrate')
 if read(E/'partA.json')['gate']['passed']:
  with ThreadPoolExecutor(2) as pool:
   def single():
    call('score_v4','B');call('judge_v4')
   left=pool.submit(single);right=pool.submit(call,'stage2');left.result();right.result()
 call('finalize_v4')
 log('all finished')
