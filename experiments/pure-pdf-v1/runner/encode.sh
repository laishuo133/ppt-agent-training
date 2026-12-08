#!/bin/bash
set -euo pipefail
cd /home/lss/ppt-sft-pure-pdf-v1
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
p=/home/lss/.venvs/cover-sft-qwen38/bin/python
"$p" preflight.py
"$p" base.py
"$p" -u encode.py >encode.log 2>&1
touch encoding-complete
