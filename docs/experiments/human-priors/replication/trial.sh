#!/bin/bash
# The private env.sh supplies ROOT, HOST, CODE, PRIORS, OUTPUT, PLAN and PLAY_BUNDLE.
set -eo pipefail
umask 077
source "$SLURM_SUBMIT_DIR/env.sh"
set -u
gpu=$1 seed=$2 arm=$3 horizon=$4 rep=$5
run=$seed/$arm/$horizon/$rep
out=$OUTPUT/core/$run
scores=$OUTPUT/play/$run
method=joint_absolute
if [[ "$arm" == EigenDExplore ]]; then method=eigendexplore; fi
tag=$seed-$arm-$horizon-$rep
log=$ROOT/logs/$tag-$SLURM_JOB_ID
exec 9>"$ROOT/logs/$tag.lock"
flock -n 9
exec > "$log.log" 2>&1
trap 'echo $? > "$log.exit"' EXIT
echo "$(date -Is) $(hostname) GPU $gpu $tag"
export CUDA_VISIBLE_DEVICES=$gpu
export CUDA_CACHE_PATH=${TMPDIR:-/tmp}/allegro-$USER-$SLURM_JOB_ID-$tag
mkdir -p "$CUDA_CACHE_PATH"
cd "$CODE"
if [[ ! -e "$out" ]]; then
    python -Bu -m research.human_priors.launch "$PLAN/$method/launch.json" "$out" "$arm" "$seed" 10000 \
      --hand allegro --schedule-updates "$horizon" --paired "$PRIORS/paired.npz" --ema "$PRIORS/ema.pt"
fi
# Never replace an interrupted training run. A completed run can be rescored.
test "$(cat "$out/complete")" = 10000
python -B "$ROOT/check.py" train "$out" "$seed" "$arm" "$horizon"
date -Is > "$out/training.verified"
mkdir -p "$scores"
export FIXED_PLAY=1 ACTION_BENCH_BUNDLE=$PLAY_BUNDLE
export PYTHONPATH=$HOST:$CODE/research/dextreme_hands:$CODE/packages/eigendexplore/src
cd "$HOST"
for play in 303 404 505; do
    if [[ -s "$scores/$play.json" && -s "$scores/$play.initial.npy" ]]; then continue; fi
    tmp=$scores/$play-$SLURM_JOB_ID.partial
    python -Bu "$CODE/research/dextreme_hands/score.py" allegro "$tmp.json" \
      "$out/update-10000.pth" 491520000 --seed "$play" --full
    mv "$tmp.initial.npy" "$scores/$play.initial.npy"
    mv "$tmp.json" "$scores/$play.json"
done
python -B "$ROOT/check.py" play "$out" "$scores"
date -Is > "$scores/verified"
