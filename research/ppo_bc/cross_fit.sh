#!/bin/bash
# One source checkpoint or one target policy with three entire-episode evaluations.
set -euo pipefail
umask 077
hand=$1; base=$2; method=$3; samples=$4; updates=$5; pre=$6; low=$7; high=$8; reference=$9
source "$BC_REPO/research/ppo_bc/hand_env.sh" "$hand" "$OUT"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
if [[ $method == pre ]]; then
    python "$here/wuji_source.py" "$pre" "$base" --steps "$updates" --low "$low"
    exit 0
fi
depth=4
flags=()
case "$method" in
    gaussian) depth=0; flags+=(--gaussian) ;;
    diffusion) ;;
    transfer) flags+=(--pretrained "$pre/checkpoint.pt" --high "$high") ;;
    *) exit 2 ;;
esac
run=$base/lstm-d$depth
if [[ ! -d $base ]]; then mkdir -p "$base"; fi
if [[ ! -L $base/data ]]; then ln -s "$OUT/$hand/data" "$base/data"; fi
if [[ ! -f $base/trained ]]; then
    python "$here/recurrent.py" "$base/data" "$run" --denoise "$depth" --samples "$samples" \
        --steps "$updates" "${flags[@]}"
    if [[ $reference != - ]]; then cmp "$run/intervals.pt" "$reference/intervals.pt"; fi
    touch "$base/trained"
fi
if [[ ! -s $run/validation.json ]]; then
    python "$here/check_recurrent.py" "$base" "$teacher" --depths "$depth"
fi
for seed in 303 404 505; do
    file=$run/full-$seed.json
    if [[ ! -s $file ]]; then
        python "$here/../dextreme_hands/score.py" "$hand" "$file" "$run/checkpoint.pt" 0 \
            --student --seed "$seed" --full
    fi
done
echo "evaluation_complete $base"
