#!/bin/bash
# Run the full student grid for one of three simulator seeds, resuming finished scores.
set -eo pipefail
umask 077
root=$(realpath "${1:?supply the student root}")
gpu=${2:?supply a GPU index from 0 to 2}
[[ $gpu =~ ^[012]$ ]] || exit 2
cd "$(dirname "$0")"
seeds=(303 404 505)
seed=${seeds[gpu]}
python3 -B -c '
from report_full import trials
for name, execute in trials():
    if name != "teacher":
        print(name, execute)
' | xargs -r -n2 -P "${PARALLEL:-1}" bash -c '
    set -e
    root=$1 gpu=$2 seed=$3 trial=$4 k=$5
    dest="$root/$trial"
    path="$dest/full-k$k-s$seed"
    [[ ! -e "$path.json" ]] || exit 0
    echo "$(date -Is) $trial k=$k seed=$seed"
    bash run.sh "$gpu" evaluate "$dest" "$k" --seed "$seed" --full >"$path.log" 2>&1
    echo "$(date -Is) finished $trial k=$k seed=$seed"
' _ "$root" "$gpu" "$seed"
