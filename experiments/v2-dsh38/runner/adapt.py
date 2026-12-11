from pathlib import Path
old=Path('../qwen38-v4-slide1/runner')
def get(f):return (old/f).read_text()
def put(f,s):compile(s,f,'exec');Path('runner',f).write_text(s)
s=get('batch_eval.py')
s=s[:s.index(" if phase=='A':")]+""" assert list(P['arms'])==list(deck.P['arms'])==['v2-dsh38']
 assert len(P['cases'])==20 and len(deck.P['cases'])==3
 for k in deck.P['cases']:add(deck,k,'v2-dsh38')
 indices=list(P['cases']);random.Random(42).shuffle(indices)
 for k in indices:add(single,k,'v2-dsh38')
"""+s[s.index(' qlock='):]
s=s.replace('   for f in fc.as_completed(fs):f.result()',"""   for f in fc.as_completed(fs):
    f.result()
    port=workers[fs.index(f)]
    if all(y.done() for y,pt in zip(fs,workers) if pt==port):
     (E.parent/'logs'/f'port-{port}.done').touch()""")
put('batch_eval.py',s)
s=get('orchestrate.py').replace('qwen38-v4-slide1','qwen38-v2-dsh38').replace('v4-slide1','v2-dsh38').replace('v4s1-eval','dsh38-eval').replace("'base','v2-step78','v2-dsh38'","'base','v2-dsh38'").replace("['8217','8218',*(L/'train-retry-ids').read_text().split()]","(L/'train-ids').read_text().split()").replace('==102','==78').replace('19041+len(jobs)','19051+len(jobs)').replace('while not sum(nodes.values()):','while sum(nodes.values())<2:').replace("assert ports,'No clean TP2 allocation'","assert len(ports)>=2,'Need two clean TP2 allocations'")
s=s.replace("for n,digest in plan['files'].items():assert sha(E/n)==digest","""for n,digest in plan['files'].items():assert sha(E/n)==digest
 for n,digest in plan['baseline_sha256'].items():assert sha(R.parent/'qwen38-v4-slide1/eval'/n)==digest""")
s=s.replace("ssh('touch '+remote+'/heartbeat')","""assert ssh('cd '+remote+f' && sha256sum run-nf4-lr3e5/checkpoint-{step}/adapter_model.safetensors').split()[0]==result['selection'][0]['sha256']
 ssh('touch '+remote+'/heartbeat')""")
s=s.replace("  try:ssh('touch '+remote+'/heartbeat',2)","""  try:
   ssh('touch '+remote+'/heartbeat',2)
   for j in jobs:
    if (L/('port-%s.done'%j['port'])).is_file() and not j.get('failed') and not j.get('drained'):
     ssh('touch '+remote+'/stop-'+j['id'],2)
     j['drained']=time.strftime('%F %T %z');log('replica done',j['id'])
""")
s=s.replace("    spec=f'sbatch","""    (L/f'port-{port}.done').unlink(missing_ok=True)
    spec=f'sbatch""")
s=s[:s.index("   call('batch_eval','A'")]+"""   call('batch_eval','all',*ports);reason='inference_complete'
"""+s[s.index(' finally:\n  release(reason)'):]
s=s.replace("train_jobs=(L/'train-ids')","probe_jobs=['8225'],train_jobs=(L/'train-ids')")
put('orchestrate.py',s)
s=get('after_train.py').replace('time.sleep(100)','time.sleep(60)')
s=s[:s.index(" if read(E/'partA.json')")]+""" with ThreadPoolExecutor(2) as pool:
  def single():
   call('score_v4');call('judge_v4')
  left=pool.submit(single);right=pool.submit(call,'stage2');left.result();right.result()
 call('finish')
 log('all finished')
"""
put('after_train.py',s)
s=get('score_v4.py');s=s[:s.index(" phase=sys.argv")]+""" a='v2-dsh38'
 cases={k:{a:check(k,a)} for k in P['cases']}
 out=dict(cases=cases,aggregate={a:agg([v[a] for v in cases.values()])})
 out['strata']={kind:{a:agg([v[a] for k,v in cases.items() if P['cases'][k]['kind']==kind])} for kind in sorted({p['kind'] for p in P['cases'].values()})}
 dump(E/'partA.json',out)
 print(out['aggregate'])
"""
put('score_v4.py',s)
s=get('stage2.py').replace("E/'partC.json'","E/'partB.json'")
s=s[:s.index(' font=ImageFont.truetype')]+""" print(agg)
if __name__=='__main__':main()
"""
put('stage2.py',s)
s=get('judge_v4.py').replace('v4-slide1','v2-dsh38')
s=s.replace('def judge(k,x,other,reverse):',"""archive=e.parents[1]/'qwen38-v4-slide1/eval'
def folder(a):return e if a=='v2-dsh38' else archive
def judge(k,x,other,reverse):""").replace("[e/'normal'/k/a/","[folder(a)/'normal'/k/a/")
s=s[:s.index("if __name__=='__main__'")]+"""if __name__=='__main__':
 ours=json.loads((e/'partA.json').read_text())['cases'];ref=json.loads((archive/'partB.json').read_text())['cases']
 execute({k:{**ref[k],**ours[k]} for k in ours})
"""
put('judge_v4.py',s)
s=get('judge_ready.py').replace('v4-slide1','v2-dsh38')
s=s.replace('seen=set()',"""ref=json.loads((archive/'partB.json').read_text())['cases']
seen=set()""").replace("  for modelname in ('v2-dsh38',arm):","  for modelname in ('v2-dsh38',):").replace("  if len(data)<2:continue","  if not data:continue\n  data.append(ref[k][arm])").replace('time.sleep(180)','time.sleep(50)')
put('judge_ready.py',s)
