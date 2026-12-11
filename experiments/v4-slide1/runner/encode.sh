#!/bin/bash
set -euo pipefail
cd /home/lss/qwen38-v4-slide1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
p=/home/lss/.venvs/cover-sft-qwen38/bin/python
"$p" remote_check.py
"$p" base.py
"$p" -u encode.py
