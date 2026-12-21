#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f .venv/bin/activate ]]; then source .venv/bin/activate; fi
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1}"
[[ "$ASCEND_RT_VISIBLE_DEVICES" =~ ^[0-9]+,[0-9]+$ ]] || exit 2
export OMP_NUM_THREADS=2
exec python -m torch.distributed.run --standalone --nproc-per-node=2 mrcr.py "$@"
