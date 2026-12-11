#!/bin/bash
set -euo pipefail
umask 077
cd /home/lss/qwen38-v4-slide1
port="$1"
step="$2"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=3 CUDA_HOME=/soft/cuda13.0 VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONDONTWRITEBYTECODE=1
export PATH="$CUDA_HOME/bin:$PATH"
p=/home/lss/.venvs/cover-sft-qwen38/bin/python
echo "$SLURM_JOB_ID $SLURMD_NODENAME $CUDA_VISIBLE_DEVICES $port $step" > "serve-$SLURM_JOB_ID.alloc"
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,memory.used,memory.total --format=csv > "serve-$SLURM_JOB_ID.csv"
awk -F, 'NR>1 && ($3+0>3100 || $2!~/A40/){exit 1} END{if(NR!=3)exit 1}' "serve-$SLURM_JOB_ID.csv"
"$p" -c 'import torch; assert torch.cuda.device_count()==2 and all("A40" in torch.cuda.get_device_name(i) for i in (0,1))'
v4="$PWD/run-nf4-lr3e5/checkpoint-$step"
test -s "$v4/adapter_model.safetensors"
export VLLM_API_KEY="$(cat ~/services/qwen38-128k/api-key)"
~/.venvs/qwen38-128k/bin/vllm serve /home/lss/models/Qwen3.8-27B --host 0.0.0.0 --port "$port" --served-model-name base --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 65536 --max-num-seqs 4 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.90 --enforce-eager --enable-lora --max-lora-rank 16 --max-loras 2 --max-cpu-loras 2 --lora-modules v2-step78=/home/lss/ppt-sft-pure-pdf-v2/run-nf4-lr3e5/checkpoint-78 "v4-slide1=$v4" --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 >"serve-$SLURM_JOB_ID.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
while kill -0 "$pid" 2>/dev/null; do
 if [[ -e "stop-$SLURM_JOB_ID" ]];then exit 0;fi
 if [[ $(($(date +%s)-$(stat -c %Y heartbeat))) -gt 1200 ]];then echo "Runner heartbeat lost";exit 3;fi
 sleep 15
done
wait "$pid"
