#!/bin/bash
#SBATCH --job-name=cross-bc
#SBATCH --partition=allnodes
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=backfill-%A_%a.log
# Submit from the shared root. For a separate short backfill array use
# sbatch --time=00:20:00 --array=0-N%4 cross_worker.slurm --sharpa-transfer
set -eo pipefail
umask 077
source ./env.sh
exec python3 -u "$BC_REPO/research/ppo_bc/cross_study.py" --once "$@"
