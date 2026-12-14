#!/bin/bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
root=$1
ck=$2
mkdir -p "$root"
for i in 0 1 2; do
  (
    bash run.sh "$i" collect "$ck" "$root/train-$i.pt" train "$((810+i))" 4096 >"$root/train-$i.log" 2>&1
    if [[ $i == 0 ]]; then
      bash run.sh 0 collect "$ck" "$root/valid.pt" valid 910 1024 >"$root/valid.log" 2>&1
    fi
  ) &
  pids[$i]=$!
done
failure=0
for pid in "${pids[@]}"; do wait "$pid" || failure=1; done
exit "$failure"
