import sys,subprocess,time
from pathlib import Path
from build import root,rows,key
expected=sum(m['role']=='assistant' for r in rows for m in r['messages'])
while len(list((root/'data-work').glob('*/*.json')))<expected:
    time.sleep(12)
subprocess.run([sys.executable,'-u','runner/package.py'],check=True)
subprocess.run([sys.executable,'-u','runner/dispatch.py'],check=True)
