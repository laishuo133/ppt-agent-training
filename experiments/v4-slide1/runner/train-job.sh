#!/bin/bash
set -euo pipefail
umask 077
cd /home/lss/qwen38-v4-slide1
export NGPU="$1" PYTHONDONTWRITEBYTECODE=1
echo "$SLURM_JOB_ID $SLURMD_NODENAME $CUDA_VISIBLE_DEVICES $NGPU" > allocation.txt
test -s length-audit.json
test ! -e run-nf4-lr3e5
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,memory.used,memory.total --format=csv > physical.csv
cat physical.csv
if ! awk -F, 'NR>1 && ($3+0>3500 || $2!~/A40/){exit 1}' physical.csv; then echo 'Unexpected preexisting GPU occupancy or device type';exit 24;fi
bash run.sh nf4-lr3e5 >train.log 2>&1
echo complete > trained
