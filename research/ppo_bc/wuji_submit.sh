#!/bin/bash
set -euo pipefail
umask 077
cd "$BC_REPO/research/ppo_bc"
test -s "$BC_ROOT/wuji.json"
mkdir -p "$BC_ROOT/data"
opts=(--parsable --partition=allnodes -o "$BC_ROOT/%x-%j.log")
prepare=$(sbatch "${opts[@]}" "$@" wuji_prepare.slurm)
echo "prepare $prepare"
train=$(sbatch "${opts[@]}" --dependency=afterok:"$prepare" -o "$BC_ROOT/train-%A_%a.log" wuji_scale.slurm)
echo "train $train"
report=$(sbatch "${opts[@]}" --dependency=afterany:"$train" --time=00:08:00 -c2 --mem=4G -J wuji-report \
    --wrap='export MPLCONFIGDIR="$BC_ROOT/mpl"; "${PLOT_PYTHON:-python3}" "$BC_REPO/research/ppo_bc/wuji_compare.py" "$BC_ROOT"')
echo "report $report"
