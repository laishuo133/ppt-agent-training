#!/bin/bash
set -euo pipefail
cd /home/lss/ppt-sft-pure-pdf-v3-think
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
p=/home/lss/.venvs/cover-sft-qwen38/bin/python
case "$1" in
 encode)
 "$p" preflight.py
 "$p" template_check.py
 "$p" -u encode.py >encode.log 2>&1
 touch encoding-complete
 ;;
 train)
 test -f encoding-complete
 test ! -e run-nf4-lr3e5
 "$p" -c 'import torch;assert torch.cuda.device_count()==2 and all("A40" in torch.cuda.get_device_name(i) for i in range(2));print([(torch.cuda.get_device_name(i),torch.cuda.mem_get_info(i)) for i in range(2)])'
 echo "scheduler_gpus=$SLURM_JOB_GPUS visible=$CUDA_VISIBLE_DEVICES node=$(hostname -s)" > train-allocation.txt
 # Wait for sufficient VRAM on the allocated devices before loading either rank.
 while true; do
   if test -f approved-allocation.env; then . ./approved-allocation.env; fi
   if "$p" -c 'import sys,torch;free=[torch.cuda.mem_get_info(i)[0]//2**20 for i in range(torch.cuda.device_count())];print("free MiB",free,flush=True);sys.exit(0 if len(free)==2 and min(free)>=40960 else 1)'; then break; fi
   sleep 45
 done
 bash run.sh nf4-lr3e5 >train.log 2>&1
 "$p" verify.py >verify.log 2>&1
 bash serve.sh
 ;;
esac
