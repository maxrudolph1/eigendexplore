#!/bin/bash
# Score one finished recurrent student on the three follow-up seeds.
set -eo pipefail
umask 077
cd "$(dirname "$0")"
dest=$1
gpu=$2
for seed in 303 404 505; do
    file="$dest/eval-k1-s$seed"
    if [[ ! -e "$file.json" ]]; then
        bash run.sh "$gpu" evaluate "$dest" 1 --seed "$seed" >"$file.log" 2>&1
    fi
done
