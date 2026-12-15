#!/bin/bash
# Run from a GPU node. One worker per GPU by default.
set -eo pipefail
umask 077
root=$(realpath "${1:?student root}")
teacher=$(realpath "${2:?joint_absolute run}")
checkpoint=$(realpath "${3:?teacher checkpoint}")
mkdir -p "${4:?capture directory}"
out=$(realpath "$4")
gpu=${5:?GPU index from 0 to 2}
[[ $gpu =~ ^[012]$ ]] || exit 2
cd "$(dirname "$0")"
python3 -B -c '
from report_full import trials
for i, (name, execute) in enumerate(trials()):
    print(i % 3, name, execute)
' | grep "^$gpu " | xargs -r -n3 -P "${PARALLEL:-1}" bash -c '
    set -e
    root=$1 teacher=$2 checkpoint=$3 out=$4 gpu=$5 name=$6 k=$7
    dest="$out/$name-k$k"
    [[ ! -e "$dest.npz" ]] || exit 0
    run="$root/$name"
    flags=()
    if [[ $name == teacher ]]; then
        run="$teacher"
        flags=(--teacher "$checkpoint")
    fi
    bash run.sh "$gpu" record_rollout "$run" "$dest.npz" --execute "$k" "${flags[@]}" >"$dest.log" 2>&1
' _ "$root" "$teacher" "$checkpoint" "$out"
