#!/bin/bash
set -euo pipefail
umask 077
cd /home/lss/qwen38-v4-slide1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="/home/lss/ppt-sft-v6-160/deps${PYTHONPATH:+:$PYTHONPATH}" CUDA_HOME=/soft/cuda13.0
export PATH="$CUDA_HOME/bin:/soft/miniconda3/envs/voxtral/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
p=/home/lss/.venvs/cover-sft-qwen38/bin/python
"$p" - <<'PYHW'
import importlib.metadata as m,json,torch
from pathlib import Path
info=dict(gpu_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],gpu_memory_bytes=[torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())],ms_swift=m.version("ms-swift"),torch=torch.__version__)
assert info["ms_swift"]=="4.6.1" and len(info["gpu_names"])==int(__import__("os").environ["NGPU"]) and all("A40" in n for n in info["gpu_names"])
Path("hardware.json").write_text(json.dumps(info,indent=2))
PYHW
maxlen=$("$p" -c "import json;print(json.load(open('length-audit.json'))['max_length'])")
mode=${1:-nf4-lr3e5}
out="run-$mode"
shift || true
if [[ "$mode" = zero3* ]]; then extra=(--deepspeed "$PWD/zero3.json"); else extra=(--quant_method bnb --quant_bits 4 --bnb_4bit_quant_type nf4 --bnb_4bit_use_double_quant true --bnb_4bit_compute_dtype bfloat16 --ddp_find_unused_parameters false); fi
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv -l 5 > "gpu-$mode.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
"$p" -m torch.distributed.run --standalone --nproc_per_node="$NGPU" train.py --model /home/lss/models/Qwen3.8-27B --model_type qwen3_5 --template qwen3_8 --enable_thinking false --dataset train-seed42.jsonl --split_dataset_ratio 0 --attn_impl sdpa --use_liger_kernel true --tuner_type lora --lora_rank 16 --lora_alpha 32 --target_modules all-linear --freeze_vit true --freeze_aligner true --bf16 true --torch_dtype bfloat16 --gradient_checkpointing true --gradient_checkpointing_kwargs '{"use_reentrant":false}' --max_length "$maxlen" --per_device_train_batch_size 1 --gradient_accumulation_steps "$((8/NGPU))" --learning_rate 3e-5 --lr_scheduler_type cosine --warmup_ratio 0.05 --weight_decay 0.1 --max_grad_norm 1.0 --average_tokens_across_devices true --num_train_epochs 2 --lora_dropout 0 --dataloader_num_workers 0 --logging_steps 1 --save_strategy no --eval_strategy no --report_to none --output_dir "$out" --add_version false --seed 42 --optim adamw_torch "${extra[@]}" "$@"

