#!/bin/bash
set -eu -o pipefail
umask 077
source "$SLURM_SUBMIT_DIR/env.sh"
stage=$1
seed=$2
arm=$3
horizon=$4
case "$stage" in
    smoke) n=2 ;;
    core) n=10000 ;;
    *) exit 1 ;;
esac
out="$LR/$stage/$seed/$arm/$horizon"
echo "Starting $stage Allegro $seed $arm $horizon on $(hostname) $SLURM_JOB_ID at $(date -Is)"
python3 -B -m research.human_priors.launch "$O/joint_absolute/launch.json" "$out" "$arm" "$seed" "$n" --hand allegro --schedule-updates "$horizon" --paired "$LR/inputs/paired.npz" --ema "$LR/inputs/ema.pt"
test "$(cat "$out/complete")" = "$n"
echo "Training finished $stage $seed $arm $horizon at $(date -Is)"
