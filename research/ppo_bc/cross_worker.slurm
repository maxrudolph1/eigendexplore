#!/bin/bash
#SBATCH --job-name=cross-bc
#SBATCH --partition=allnodes
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=02:15:00
#SBATCH --output=backfill-%A_%a.log
# Submit from the shared root with an array sized for the remaining work.
set -eo pipefail
umask 077
source ./env.sh
exec python3 -u "$BC_REPO/research/ppo_bc/cross_study.py" --once
