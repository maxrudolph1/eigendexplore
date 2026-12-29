#!/bin/bash
set -euo pipefail
umask 077
source "$SLURM_SUBMIT_DIR/env.sh"
mkdir -p "$LR/results"
CUDA_VISIBLE_DEVICES="" "$H/env-dextreme/bin/python" -B "$LR/summarize.py" | tee "$LR/results/summary.txt"
date -Is > "$LR/results/verified"
