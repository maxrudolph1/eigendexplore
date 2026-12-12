#!/bin/bash
# Each stock rl_games arm uses a separate GPU.
set -eo pipefail
umask 077
source "$WORK/eigendexplore/env.sh"
core=$ED/core/bin/action-bench
source "$ED/gym.sh"
root=$(mktemp -d "$ED/check-ppo.XXXXXXXX")
echo "$root"
gpu=0
pids=()
for method in joint_absolute eigendexplore; do
    "$core" config --benchmark dextreme --hand allegro --method "$method" >"$root/$method.yaml"
done
for method in joint_absolute eigendexplore; do
    "$core" run "$root/$method.yaml" --installation "$ED/dextreme/installation.json" \
      --output "$root/$method" --seed 101 --gpu "$gpu" --num-envs 3072 --max-epochs 3 \
      >"$root/$method.log" 2>&1 &
    pids+=($!)
    gpu=$((gpu+1))
done
rc=0
for p in "${pids[@]}";do wait "$p" || rc=1;done
exit "$rc"
