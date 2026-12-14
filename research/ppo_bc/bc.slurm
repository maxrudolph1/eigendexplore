#!/bin/bash
#SBATCH -J dex-ppo-bc
#SBATCH -A MLL
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
bash grid.sh "${1:?absolute study directory}" "${2:?wave}" "${3:-4}"
