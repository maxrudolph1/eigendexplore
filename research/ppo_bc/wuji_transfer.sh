#!/bin/bash
# Submit from the sweep directory containing env.sh and the frozen code tree.
set -eo pipefail
umask 077
source ./env.sh
source "$BC_REPO/research/ppo_bc/hand_env.sh" wuji "$OUT"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
id=${SLURM_ARRAY_TASK_ID:-0}
mode=$1
mapping=$2
if [[ $mapping == joint ]]; then SOURCE=$OUT/joint/train; fi
base=$OUT/$mapping
steps=20000
if [[ $mode == smoke ]]; then
    steps=40
    base=$OUT/smoke
    id=2
fi
if [[ $mode == smoke || $mode == pre ]]; then
    mkdir -p "$base"
    python "$here/wuji_source.py" "$SOURCE" "$base/pre-$id" --steps "$steps" --low "$id"
    if [[ $mode == pre ]]; then exit 0; fi
    id=39
fi
sizes=(25000 50000 100000 500000 1000000)
# Four full-source controls and three matched high-source splits.
low=(0 0 0 0 1 1 2 2 3 3)
high=(4 1 2 3 4 1 4 2 4 3)
n=${sizes[id%5]}
lo=${low[id/5]}
hi=${high[id/5]}
root=$base/p$lo-f$hi/$n
run=$root/lstm-d4
mkdir -p "$root"
if [[ ! -L $root/data ]]; then ln -s "$BC_ROOT/data" "$root/data"; fi
if [[ ! -f $root/trained ]]; then
    python "$here/recurrent.py" "$root/data" "$run" --denoise 4 --samples "$n" --steps "$steps" \
        --pretrained "$base/pre-$lo/checkpoint.pt" --high "$hi"
    cmp "$run/intervals.pt" "$BC_ROOT/diffusion/$n/lstm-d4/intervals.pt" || \
        python -c 'import torch,sys; a,b=[torch.load(p,weights_only=True) for p in sys.argv[1:]]; assert torch.equal(a,b)' \
        "$run/intervals.pt" "$BC_ROOT/diffusion/$n/lstm-d4/intervals.pt"
    touch "$root/trained"
fi
python "$here/check_recurrent.py" "$root" "$teacher" --depths 4
for seed in 303 404 505; do
    if [[ ! -s $run/full-$seed.json ]]; then
        python "$here/../dextreme_hands/score.py" wuji "$run/full-$seed.json" "$run/checkpoint.pt" 0 \
            --student --full --seed "$seed"
    fi
    if [[ $mode == smoke ]]; then break; fi
done
touch "$root/complete"
echo "evaluation_complete $mapping $lo $hi $n"
if [[ $mode != smoke ]]; then
    python "$here/wuji_transfer_report.py" "$OUT" "$BC_ROOT"
fi
