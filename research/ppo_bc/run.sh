#!/bin/bash
set -eo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
source "$WORK/eigendexplore/env.sh"
source "$ED/gym.sh"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=202
export PYTHONPATH="$here/../dppo:$here/../ls6"
export CUDA_VISIBLE_DEVICES="$1"
shift
program=$1
shift
exec python -u "$here/$program.py" "$@"
