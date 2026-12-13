#!/bin/bash
set -eo pipefail
source "$WORK/eigendexplore/env.sh"
source "$ED/gym.sh"
export PYTHONHASHSEED=202
export CUDA_VISIBLE_DEVICES="${EVAL_GPU:-1}" PYTHONDONTWRITEBYTECODE=1
stage=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$stage/source/research/dppo"
if [[ ! -d "$PYTHONPATH" ]]; then export PYTHONPATH="$stage/../dppo"; fi
exec python -u "$stage/score_1b.py" "$@"
