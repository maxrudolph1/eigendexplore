#!/bin/bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
root=$1
wave=$2
case "$wave" in
  0) trials=("1 4 1" "4 4 1" "16 4 1") ;;
  1) trials=("$3 1 1" "$3 8 1" "$3 4 2") ;;
  2) trials=("$3 4 4" "$3 4 8" "$3 20 1") ;;
  3) trials=("$3 2 1" "$3 1 2" "$3 1 4") ;;
  *) exit 2 ;;
esac
for gpu in 0 1 2; do
  read -r h d p <<< "${trials[gpu]}"
  bash pilot.sh "$root" "$gpu" "$h" "$d" "$p" &
  pids[$gpu]=$!
done
failure=0
for pid in "${pids[@]}"; do wait "$pid" || failure=1; done
exit "$failure"
