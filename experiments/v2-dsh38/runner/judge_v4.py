"""Counterbalanced anonymous local judging. Never send model labels."""
import json,random,hashlib,math,sys,time
from pathlib import Path
from blind import e,board,request,save,truth,model,rubric,dims,combine
archive=e.parents[1]/'qwen38-v4-slide1/eval'
def folder(a):return e if a=='v2-dsh38' else archive
def judge(k,x,other,reverse):
 facts=truth[k];context=json.dumps(dict(request=x['prompt'],title=facts['title'],authors=facts['authors'],institutions=[g[0] for g in facts['affiliations']]),ensure_ascii=False)
 arms=['v2-dsh38',other];assess=[]
 for j in range(2):
  order=arms[::-1] if (j+reverse)%2 else arms
  png=board([folder(a)/'normal'/k/a/'cover_preview.png' for a in order]);digest=hashlib.sha256(png).hexdigest()
  path=e/'judge-raw'/other/(k+f'-{j}.json');path.parent.mkdir(parents=True,exist_ok=True)
  if path.exists():
   result=json.loads(path.read_text());assert result['image_sha256']==digest
  else:
   path.with_suffix('.png').write_bytes(png)
   result=request(png,context);save(path,result)
  assert result['model']==model
  assess.append(dict(order=order,**result))
 votes={}
 for dim in dims+['overall']:
  choices=[]
  for a in assess:
   def score(s):return sum(s[n] for n in dims) if dim=='overall' else s[dim]
   diff=score(a['scores']['A'])-score(a['scores']['B'])
   choices.append(a['order'][0 if diff>0 else 1] if diff else 'Tie')
  votes[dim]=dict(decisions=choices,verdict=choices[0] if choices[0]==choices[1] else 'Tie',disagreement=choices[0]!=choices[1])
 return dict(assessments=assess,votes=votes)
def sign(w,l):
 n=w+l
 return min(1.,2*sum(math.comb(n,i) for i in range(min(w,l)+1))/(2**n))
def execute(keep):
 protocol=json.loads((e/'protocol.json').read_text())
 results=dict(model=model,seed=42,temperature=0,rubric=rubric,method='Paired valid previews only, 2 stateless requests per pair. Both orders must agree. Overall compares dimension sums. Two-sided exact sign test excludes ties.',comparisons={})
 rng=random.Random(42)
 for other in ('base','v2-step78'):
  done={};d=results['comparisons'][other]=dict(pairs=done,counts={},excluded=[])
  for k,x in protocol['cases'].items():
   rev=rng.randrange(2)
   if not all(keep[k][a]['valid_pptx'] for a in (other,'v2-dsh38')):d['excluded'].append(k);continue
   done[k]=judge(k,x,other,rev);print('judged',k,other,done[k]['votes']['overall']['verdict'],flush=True)
  d['eligible_pairs']=len(done);d['calls']=2*len(done)
  for dim in dims+['overall']:
   vs=[p['votes'][dim] for p in done.values()]
   counts={n:sum(v['verdict']==n for v in vs) for n in ['v2-dsh38','Tie',other]}
   counts.update(swapped_disagreements=sum(v['disagreement'] for v in vs),sign_p=sign(counts['v2-dsh38'],counts[other]))
   d['counts'][dim]=counts
  save(e/'blind-judge.partial.json',results)
 save(e/'blind-judge.json',results)
if __name__=='__main__':
 ours=json.loads((e/'partA.json').read_text())['cases'];ref=json.loads((archive/'partB.json').read_text())['cases']
 execute({k:{**ref[k],**ours[k]} for k in ours})
