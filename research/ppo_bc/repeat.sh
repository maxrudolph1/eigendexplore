#!/bin/bash
# Score a frozen student and/or the teacher on three independent simulator seeds.
set -eo pipefail
umask 077
source "$WORK/eigendexplore/env.sh"
cd "$(dirname "$0")"
root=$1
student=$2
k=$3
seeds=(303 404 505)
for gpu in 0 1 2; do
  seed=${seeds[gpu]}
  if [[ $student == joint_absolute ]]; then
    mkdir -p "$root/teacher"
    dest="$root/teacher/teacher-s$seed"
    [[ ! -e "$dest.json" ]]
    EVAL_GPU=$gpu bash ../ls6/score.sh --run "${4:?teacher run directory}" --checkpoint "${5:?checkpoint}" --steps 1000734720 --seed "$seed" --output "$dest.json" >"$dest.log" 2>&1 &
  else
    dest="$root/$student/eval-k$k-s$seed"
    [[ ! -e "$dest.json" ]]
    bash run.sh "$gpu" evaluate "$root/$student" "$k" --seed "$seed" >"$dest.log" 2>&1 &
  fi
  pids[$gpu]=$!
done
failure=0
for pid in "${pids[@]}"; do wait "$pid" || failure=1; done
if [[ $student == joint_absolute ]]; then
  "$ED/tracking/bin/python" -B track.py "$root/teacher" --stage teacher >>"$root/teacher/track.log" 2>&1
else
  "$ED/tracking/bin/python" -B track.py "$root/$student" --stage eval >>"$root/$student/track.log" 2>&1
fi
exit "$failure"
