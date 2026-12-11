#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
id=$(cat logs/train-current)
remote=/home/lss/qwen38-v4-slide1
ssh -o BatchMode=yes lab-gpu "cd $remote && test -f trained && export SLURM_JOB_ID=$id OMP_NUM_THREADS=3 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 && ~/.venvs/cover-sft-qwen38/bin/python verify.py >verify.log 2>&1 || { tail -10 verify.log; exit 1; }"
rsync -az --include='/*.log' --include='/*.csv' --include='/*.out' --include='/*.txt' --include='/seen-rank*' --include='/hardware.json' --include='/run-nf4-lr3e5/' --include='/run-nf4-lr3e5/*.json*' --exclude='*' "lab-gpu:$remote/" logs/
scp -q "lab-gpu:$remote/result.json" eval/
export MPLCONFIGDIR="$PWD/logs/mpl" PYTHONDONTWRITEBYTECODE=1
/private/tmp/q38-v2-plots/bin/python runner/loss_chart.py eval
