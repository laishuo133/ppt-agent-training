#!/bin/bash
set -euo pipefail
umask 077
cd /home/lss/ppt-sft-pure-pdf-v1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=3
p=/home/lss/.venvs/cover-sft-qwen38/bin/python
"$p" -c 'import torch; assert torch.cuda.device_count()==2 and all("A40" in torch.cuda.get_device_name(i) for i in (0,1)); print([torch.cuda.get_device_name(i) for i in (0,1)])'
test -f encoding-complete
test ! -e run-nf4-lr5e5
bash run.sh nf4-lr5e5 >train.log 2>&1
"$p" verify.py >verify.log 2>&1
python3 - <<'PY'
import json
from pathlib import Path
r=json.loads(Path('result.json').read_text()); epochs=r['epochs'];selected=epochs[:2] if epochs[1]['mean_step_loss']<.15 else epochs[1:]
Path('arms.json').write_text(json.dumps({f"pure-pdf-ep{e['epoch']}":e['path'] for e in selected}))
PY
export CUDA_HOME=/soft/cuda13.0 VLLM_USE_FLASHINFER_SAMPLER=0
export PATH="$CUDA_HOME/bin:$PATH"
export VLLM_API_KEY="$(cat ~/services/qwen38-128k/api-key)"
readarray -t adapters < <(python3 -c 'import json;print("\n".join(k+"="+v for k,v in json.load(open("arms.json")).items()))')
hostname -s > serving-node
~/.venvs/qwen38-128k/bin/vllm serve /home/lss/models/Qwen3.8-27B --host 0.0.0.0 --port 18965 --served-model-name base --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 65536 --max-num-seqs 4 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.90 --enforce-eager --enable-lora --max-lora-rank 16 --max-loras 2 --max-cpu-loras 2 --lora-modules "${adapters[@]}" --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 >serve.log 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT
while kill -0 "$server_pid" 2>/dev/null; do
  if test -f eval-complete; then exit 0; fi
  sleep 20
done
wait "$server_pid"
