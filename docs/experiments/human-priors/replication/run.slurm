#!/bin/bash
#SBATCH -A MLL
#SBATCH -p gpu-a100
#SBATCH -J al-replicate
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 30:00:00
#SBATCH --array=0-7
#SBATCH -o logs/%x-%A_%a.out
#SBATCH -e logs/%x-%A_%a.err
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
index=${SLURM_ARRAY_TASK_ID:?}
test -s preflight.passed
test -s plan.tsv
nvidia-smi --query-gpu=index,name,memory.used --format=csv
test "$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)" -eq 3
rc=0
for wave in 0 1; do
    pids=()
    while read -r k w gpu seed arm horizon rep; do
        if [[ "$k" == "$index" && "$w" == "$wave" ]]; then
            bash trial.sh "$gpu" "$seed" "$arm" "$horizon" "$rep" &
            pids+=($!)
        fi
    done < plan.tsv
    test "${#pids[@]}" -eq 3
    for pid in "${pids[@]}"; do
        wait "$pid" || rc=1
    done
done
set +u
source "$SLURM_SUBMIT_DIR/env.sh"
set -u
seed=$((126+index))
runs=("$OUTPUT/core/$seed"/*/*/*)
test "${#runs[@]}" -eq 6
CUDA_VISIBLE_DEVICES="" python -B "$ROOT/check.py" starts "${runs[@]}"
date -Is > "$OUTPUT/core/$seed/start.verified"
exit "$rc"
