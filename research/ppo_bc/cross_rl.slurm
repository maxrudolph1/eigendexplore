#!/bin/bash
#SBATCH --job-name=cross-rl
#SBATCH --partition=allnodes
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --array=0-44%13
#SBATCH --output=rl-%A_%a.log
# Submit from a fresh run root with env.sh setting CROSS, ORIGINAL, WUJI20,
# WUJI40, OUT, BC_REPO and the hand environment variables.
set -eo pipefail
umask 077
source ./env.sh
set -u
id=${SLURM_ARRAY_TASK_ID:?}
hands=(allegro wuji sharpa)
hand=${hands[id%3]}
src=none
mapping=none
if (( id < 9 )); then
    arms=(random target20 target40)
    arm=${arms[id/3]}
    ck=-
    if [[ $arm != random ]]; then
        root=$CROSS/$hand/scratch-${arm#target}000
        if [[ $hand == wuji ]]; then
            root=$WUJI20
            if [[ $arm == target40 ]]; then root=$WUJI40; fi
        fi
        ck=$root/diffusion/100000/lstm-d4/checkpoint.pt
    fi
else
    (( id < 45 ))
    k=$((id-9))
    src=${hands[(id+1+(k/3)%2)%3]}
    variants=(joint palm)
    mapping=${variants[k/18]}
    arms=(full adapt high)
    arm=${arms[(k/6)%3]}
    root=$CROSS/$src-$hand
    if [[ $src-$hand == allegro-wuji ]]; then root=$ORIGINAL; fi
    case $arm in
        full) sub=pre-0 ;;
        high) sub=pre-1 ;;
        adapt) sub=p1-f1/100000/lstm-d4 ;;
    esac
    ck=$root/$mapping/$sub/checkpoint.pt
fi
[[ $ck == - || -s $ck ]]
run=$OUT/runs/$src-$hand-$mapping-$arm
echo "$id $run $ck"
if [[ ${1:-} == --list ]]; then exit 0; fi
source "$BC_REPO/research/ppo_bc/hand_env.sh" "$hand" "$OUT"
if [[ ${1:-} == --pilot ]]; then
    python "$here/cross_rl.py" "$hand" "$arm" "$src" "$mapping" "$ck" "$OUT/smoke-$id" --updates 3
    exit 0
fi
python "$here/cross_rl.py" "$hand" "$arm" "$src" "$mapping" "$ck" "$run"
for seed in 303 404 505; do
    python "$here/../dextreme_hands/score.py" "$hand" "$run/full-$seed.json" \
        "$run/checkpoint.pt" 100663296 --student --full --seed "$seed"
done
touch "$run/complete"
