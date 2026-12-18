#!/bin/bash
# Run one method over one or more sample budgets in a fresh sweep directory.
set -euo pipefail
umask 077
method=$1
shift
flags=()
case "$method" in
  diffusion) depth=4 ;;
  gaussian) depth=0; flags+=(--gaussian) ;;
  *) exit 2 ;;
esac
source "$BC_REPO/research/ppo_bc/hand_env.sh" wuji "$OUT"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for n in "$@"; do
    root=$OUT/$method/$n
    run=$root/lstm-d$depth
    mkdir -p "$root"
    if [[ ! -L $root/data ]]; then ln -s "$BC_ROOT/data" "$root/data"; fi
    if [[ ! -f $root/trained ]]; then
        python "$here/recurrent.py" "$root/data" "$run" --denoise "$depth" "${flags[@]}" --samples "$n" --steps 40000
        cmp "$run/intervals.pt" "$BC_ROOT/$method/$n/lstm-d$depth/intervals.pt"
        touch "$root/trained"
    fi
    if [[ ! -s $run/validation.json ]]; then
        python "$here/check_recurrent.py" "$root" "$teacher" --depths "$depth"
    fi
    for seed in 303 404 505; do
        if [[ ! -s $run/full-$seed.json ]]; then
            python "$here/../dextreme_hands/score.py" wuji "$run/full-$seed.json" "$run/checkpoint.pt" 0 \
                --student --full --seed "$seed"
        fi
    done
    touch "$root/complete"
    echo "evaluation_complete $method $n $(date -Is)"
done
