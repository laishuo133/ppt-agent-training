#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=.:runner
exec /usr/bin/caffeinate -i "/Users/ldsmbp/AI/PPT agentic RL/.arcdeck-official-venv/bin/python" -B runner/after_train.py >>logs/pipeline.log 2>&1
