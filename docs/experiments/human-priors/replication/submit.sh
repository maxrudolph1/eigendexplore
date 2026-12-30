#!/bin/bash
# Run once, on the login node from the private study root.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
exec 9>submit.lock
flock -n 9
test ! -e array.id
test -s preflight.passed
test -d logs
python3 -B plan.py | cmp - plan.tsv
sbatch -A MLL --parsable run.slurm | tee array.id
squeue -j "$(cat array.id)" -o '%.21i %.12a %.14T %R'
