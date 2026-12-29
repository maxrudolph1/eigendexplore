#!/bin/bash
set -euo pipefail
umask 077
source "$SLURM_SUBMIT_DIR/env.sh"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv
for arm in DP IID; do
    for horizon in 20360 40691; do
        bash "$LR/train.sh" smoke 103 "$arm" "$horizon"
    done
done
echo "Completed all four smoke runs at $(date -Is)"
