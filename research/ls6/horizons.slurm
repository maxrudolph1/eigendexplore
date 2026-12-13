#!/bin/bash
#SBATCH -J dex-horizon
#SBATCH -A MLL
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 16:00:00
#SBATCH --array=0-3
#SBATCH -o logs/%x-%A_%a.out
#SBATCH -e logs/%x-%A_%a.err
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
# Matched first PPO evaluation milestone shared with the standard evaluation schedule.
export DPPO_WINDOWS=100
holds=(1 5)
export TARGET_TICKS=${holds[SLURM_ARRAY_TASK_ID/2]}
bash ./compare1b.sh "$WORK/eigendexplore/horizons-$SLURM_ARRAY_JOB_ID" "$((SLURM_ARRAY_TASK_ID%2))"
root="$WORK/eigendexplore/horizons-$SLURM_ARRAY_JOB_ID"
archs=(unet dppo_mlp)
name=${archs[SLURM_ARRAY_TASK_ID%2]}-ft5-hz$((30/TARGET_TICKS))
out="$root/evaluation/results/$name.98304000.json"
mkdir -p "$root/evaluation/results"
EVAL_GPU=0 bash ./score.sh --run "$root/$name" --checkpoint "$root/$name/checkpoint.pt" \
    --steps 98304000 --output "$out" > "$root/$name.eval.log" 2>&1
"$WORK/eigendexplore/tracking/bin/python" -B - "$root" "$out" <<'PY'
import fcntl,sys
from pathlib import Path
from evaluate_1b import publish, table
root,out = map(Path, sys.argv[1:])
with (out.parent / ".lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    table(out.parent)
publish(root, out)
PY
