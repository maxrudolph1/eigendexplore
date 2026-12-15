#!/bin/bash
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=2-12:00:00
set -euo pipefail
repo=$SLURM_SUBMIT_DIR
HAND_COMMIT=$(git -C "$repo" rev-parse HEAD)
export HAND_COMMIT OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$repo/research/ls6"
cd "$HAND_WORK/corrected-ppo"
exec "$TRACK_PYTHON" "$repo/research/dextreme_hands/logged.py"
