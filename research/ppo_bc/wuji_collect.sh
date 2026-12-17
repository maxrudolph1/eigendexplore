#!/bin/bash
set -euo pipefail
umask 077
source "$BC_REPO/research/ppo_bc/hand_env.sh" wuji "$BC_ROOT"
for i in 0 1 2 3; do
  split=train; file=train-$i; seed=$((810+i)); ticks=4096
  if [[ $i == 3 ]]; then split=valid; file=valid; seed=910; ticks=1024; fi
  if [[ -s $BC_ROOT/data/$file.pt && -s $BC_ROOT/data/$file.json ]]; then continue; fi
  python "$here/collect.py" "$teacher" "$BC_ROOT/data/$file.pt" "$split" "$seed" "$ticks" \
      --hand wuji --joints "$BC_ROOT/wuji.json"
done
python "$here/audit.py" "$BC_ROOT/data" > "$BC_ROOT/audit.json"
touch "$BC_ROOT/collected"
