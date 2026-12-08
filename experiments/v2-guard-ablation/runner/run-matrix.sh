#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
keyfile=$(mktemp)
trap 'rm -f "$keyfile"' EXIT
ssh lab-gpu 'cat /home/lss/services/qwen38-128k/api-key' > "$keyfile"
export PURE_PDF_API_KEY_FILE="$keyfile"
python_bin='/Users/ldsmbp/AI/PPT agentic RL/.arcdeck-official-venv/bin/python'
"$python_bin" - <<'PY'
import os, time, json
from pathlib import Path
import requests
s=requests.Session();s.trust_env=False
s.headers['Authorization']='Bearer '+Path(os.environ['PURE_PDF_API_KEY_FILE']).read_text().strip()
for i in range(120):
 try:
  r=s.get('http://127.0.0.1:18985/v1/models',timeout=5)
  if r.ok and 'v2-step78' in [x['id'] for x in r.json()['data']]:
   Path('eval/server-models.json').write_text(json.dumps(r.json(),indent=2));break
 except requests.RequestException:pass
 time.sleep(5)
else:raise RuntimeError('model readiness timeout')
PY
for mode in normal stress; do
  PDF_EVAL_MODE=$mode "$python_bin" -u runner/evaluate.py
done
