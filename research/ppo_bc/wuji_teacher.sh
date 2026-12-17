#!/bin/bash
# Run from a GPU allocation with BC_ROOT and the Wuji host environment set.
set -euo pipefail
umask 077
source "$BC_REPO/research/ppo_bc/hand_env.sh" wuji "$BC_ROOT"
mkdir -p "$BC_ROOT/teacher"
for seed in "$@"; do
    out="$BC_ROOT/teacher/full-$seed.json"
    test ! -e "$out"
    python "$here/../dextreme_hands/score.py" wuji "$out" "$teacher" 1000734720 --seed "$seed" --full
done
