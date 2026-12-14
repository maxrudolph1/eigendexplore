#!/bin/bash
set -eo pipefail
umask 077
source "$WORK/eigendexplore/env.sh"
cd "$(dirname "$0")"
root=$1
gpu=$2
history=$3
denoise=$4
plan=$5
name=h$history-d$denoise-p$plan
dest=$root/$name
[[ -f "$root/data/valid.json" && ! -e "$dest" ]]
bash run.sh "$gpu" train "$root/data" "$dest" --history "$history" --denoise "$denoise" --plan "$plan" --steps "${BC_STEPS:-20000}" >"$dest.train.log" 2>&1 &
trainer=$!
while [[ ! -s "$dest/config.json" ]]; do
  if ! kill -0 "$trainer" 2>/dev/null; then wait "$trainer"; exit 1; fi
  sleep 2
done
"$ED/tracking/bin/python" -B track.py "$dest" --stage train >"$dest/track.log" 2>&1 &
tracker=$!
wait "$trainer"
for ((k=1; k<=plan; k*=2)); do
  bash run.sh "$gpu" evaluate "$dest" "$k" >"$dest/eval-k$k.log" 2>&1
done
wait "$tracker"
"$ED/tracking/bin/python" -B track.py "$dest" --stage eval >>"$dest/track.log" 2>&1
