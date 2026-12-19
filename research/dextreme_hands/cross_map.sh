#!/bin/bash
#SBATCH -c 6
#SBATCH --mem=14G
#SBATCH --time=03:00:00
#SBATCH --job-name=cross-ik
#SBATCH --array=0-9%5
#SBATCH --output=map-%A_%a.log
set -eo pipefail
umask 077
source ./env.sh
pairs=("allegro sharpa" "wuji allegro" "sharpa wuji" "sharpa allegro" "wuji sharpa")
variants=(joint palm)
read -r src dst <<< "${pairs[SLURM_ARRAY_TASK_ID % 5]}"
variant=${variants[SLURM_ARRAY_TASK_ID / 5]}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=$DEX_COMPAT
exec "$DEX_ENV/bin/python" -u "$BC_REPO/research/dextreme_hands/cross_dataset.py" "$src" "$dst" "$variant"
