#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
source ./env.sh
CUDA_VISIBLE_DEVICES="" "$H/env-dextreme/bin/python" -B "$LR/study.py" smoke
date -Is > "$LR/smoke.passed"
