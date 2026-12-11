from pathlib import Path
import subprocess as sp,json,socket,hashlib,re
from graphics import E,N
from judge_v4 import save
from write_report import report
from PIL import Image
def load(n):return json.loads((E/(n+'.json')).read_text())
r=load('resource-release');s=load('summary');z=load('result')
if not r.get('final_recheck'):
 cmd="set -e; date '+%F %T %z'; cd ~/qwen38-v2-dsh38; sha256sum run-nf4-lr3e5/checkpoint-78/adapter_model.safetensors; squeue --me -h -o '%i %j %T %N %b'"
 lines=sp.check_output(['ssh','-o','BatchMode=yes','lab-gpu',cmd],text=True).strip().splitlines()
 assert lines[1].split()[0]==z['selection'][0]['sha256']
 ports=[j['port'] for j in r['eval_jobs']];listeners=[]
 for no in ports:
  with socket.socket() as sock:
   if sock.connect_ex(('127.0.0.1',no))==0:listeners.append(no)
 assert not listeners and not lines[2:],(listeners,lines[2:])
 r['final_recheck']=dict(at=lines[0],slurm_jobs=lines[2:],ports_checked=ports,listeners=listeners,checkpoint_78_sha256=lines[1].split()[0])
 r['probe_jobs']=['8225','8227']
 for job in r['eval_jobs']:
  row=(E.parent/'logs'/('serve-'+job['id']+'.alloc')).read_text().split()
  assert row[:2]==[job['id'],job['node']] and int(row[3])==job['port']
  job['physical_gpus']=list(map(int,row[2].split(',')))
 r['training_allocation']=(E.parent/'logs/allocation.txt').read_text().strip()
 save(E/'resource-release.json',r)
s['resource_release']=r
s['conclusion']={'retained_95pct_explicit_delivery':False,'single_recommendation':'保留 V2 Step 78（6 工具训练）作为严格显式交付基线。','deck_result':'两臂各完成 2/3，V2-DSH38 生成 16 页并明确交付 1 份。三篇不足以证明无退化。','visual_result':'对 Base 和 V2 均未观察到显著优势。21 对换位分歧计平。','efficiency_vs_v2':{'mean_tokens_reduction':1-3477.25/7686,'mean_turns_reduction':1-10.05/14.15},'supplementary':'20 份有效封面均成功展示，5 份最终正文未注明文件名。'}
s['deck_diagnoses']={'mobilenet':'21 次裁图，第 27 轮触及单轮生成长度，第 28 轮开始渲染，最终 4 页。','fpn':'第 37 轮已有 6 页，末两轮修补和重渲失败，耗尽轮次，未明确交付。','paper370':'第 36 轮已生成 6 页，复查总览并于第 42 轮明确交付。'}
save(E/'summary.json',s)
report(s,load('protocol')['cases'])
paths=set(re.findall(r'\]\(([^)]+)\)',(E/'comparison.md').read_text()))
assert all((E/f).exists() for f in paths)
assert len(s['partA']['cases'])==20 and len(s['partB']['cases'])==3 and len(s['training']['checkpoints'])==5
for d in s['graphics']:
 f=E/d['name'];assert f.stat().st_size==d['bytes']
 if f.suffix=='.jpg':assert d['bytes']<4000000
 with Image.open(f) as q:q.verify()
assert all(r[x] for x in ['queue_empty','tunnel_closed','job_released'])
print('Verified links',len(paths),'release',r['final_recheck'])
