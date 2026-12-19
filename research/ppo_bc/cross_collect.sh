#!/bin/bash
set -eu
hand=$1
phase=$2
base=$OUT/$hand
mkdir -p "$base"/{data,teacher,source}
source "$BC_REPO/research/ppo_bc/hand_env.sh" "$hand" "$OUT"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
case "$phase" in
  teacher)
    for seed in 303 404 505; do
        dest=$base/teacher/full-$seed.json
        if [[ ! -s $dest ]]; then
            python "$here/../dextreme_hands/score.py" "$hand" "$dest" "$teacher" 1000734720 --seed "$seed" --full
        fi
    done ;;
  native)
    for i in 3 0 1 2; do
        split=train; file=train-$i; seed=$((810+i)); ticks=4096
        if [[ $i == 3 ]]; then split=valid; file=valid; seed=910; ticks=1024; fi
        if [[ ! -s $base/data/$file.json ]]; then
            python "$here/collect.py" "$teacher" "$base/data/$file.pt" "$split" "$seed" "$ticks" \
                --hand "$hand" --joints "$base/joints.json"
        fi
    done
    python "$here/audit.py" "$base/data" > "$base/audit.json"
    touch "$base/collected" ;;
  source)
    for i in valid {0..9}; do
        file=train-$i; flags=(train --shard "$i")
        if [[ $i == valid ]]; then file=valid; flags=(valid); fi
        if [[ ! -s $base/source/$file.npz ]]; then
            python "$here/../dextreme_hands/allegro_pairs.py" "$base/source" "${flags[@]}" --hand "$hand" --joints "$base/joints.json"
        fi
    done ;;
  *) exit 2 ;;
esac
echo "done $hand $phase"
