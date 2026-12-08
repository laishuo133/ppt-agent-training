import json
import os
import subprocess
import sys
import time
from pathlib import Path

root=Path(__file__).resolve().parents[1]
os.chdir(root)
def completed():
    paths=list(Path('eval').glob('*/*/*/trajectory.jsonl'))
    if len(paths)!=16:return False
    for p in paths:
        try:last=json.loads(p.read_text().splitlines()[-1])
        except (IndexError,ValueError):return False
        if last['event']!='end' or last.get('stop')=='api_error':return False
    return True

while not completed():time.sleep(15)
for job,label in [(8175,'lss-a40x2'),(8176,'guard-extra')]:
    state=subprocess.check_output(['ssh','lab-gpu',f"squeue -u lss -h -o '%i %j'"],text=True)
    if f'{job} {label}' in state.splitlines():
        subprocess.run(['ssh','lab-gpu',f'scancel {job}'],check=True)
for mode in ('normal','stress'):
    subprocess.run([sys.executable,'runner/compare.py'],env=dict(os.environ,PDF_EVAL_MODE=mode),check=True)
combined={mode:json.loads(Path(f'eval/{mode}/summary.json').read_text()) for mode in ('normal','stress')}
Path('eval/summary.json').write_text(json.dumps(combined,ensure_ascii=False,indent=2))
