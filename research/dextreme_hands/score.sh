#!/bin/bash
set -euo pipefail
export PATH="$DEX_ENV/bin:$PATH" CXX=/usr/bin/g++ MAX_JOBS=2
r=$PWD
repo=$(cd "$(dirname "$0")/../.." && pwd)
hand=$1
out=$r/$2
ck=$(find "$r/runs/$2/nn" -name "last_*_$3_rew*.pth" |head -1)
test -s "$ck"
export FIXED_PLAY=1 OMP_NUM_THREADS=3 PYTHONPATH="$r/host-$hand:$repo/packages/eigendexplore/src:$repo/research/ls6" TORCH_EXTENSIONS_DIR="$out/ext" PYTHONDONTWRITEBYTECODE=1
cd "$r/host-$hand"
exec "$DEX_ENV/bin/python" "$repo/research/dextreme_hands/score.py" "$hand" "$out/evaluation.json" "$ck" "$4"
