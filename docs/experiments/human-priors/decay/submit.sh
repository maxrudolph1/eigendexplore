#!/bin/bash
# Run from the private study root after verifying the smoke jobs.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
test -f smoke.passed
test "$(wc -l < plan/tasks.tsv)" -eq 28
test ! -e core-job
test -x core.sh
test -f study.py
exec 9>submit.lock
flock -n 9
test ! -e core-job
sbatch --parsable --partition=allnodes --job-name=alr-paired --array=0-27%4 \
    --cpus-per-task=4 --mem=16G --gres=gpu:1 --time=22:00:00 --no-requeue \
    --output="$PWD/logs/core-%A_%a.log" core.sh | tee core-job
