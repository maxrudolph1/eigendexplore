#!/bin/bash
#SBATCH -J dex-1b
#SBATCH -A MLL
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 36:00:00
#SBATCH --array=0-10
#SBATCH -o logs/%x-%A_%a.out
#SBATCH -e logs/%x-%A_%a.err
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
bash ./compare1b.sh "$WORK/eigendexplore/compare1b-$SLURM_ARRAY_JOB_ID" "$SLURM_ARRAY_TASK_ID"
