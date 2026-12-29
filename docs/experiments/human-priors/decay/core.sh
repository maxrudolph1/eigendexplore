#!/bin/bash
# Submit from the frozen study directory, with one array index per line of plan/tasks.tsv.
set -euo pipefail
umask 077
source "$SLURM_SUBMIT_DIR/env.sh"
test -f "$LR/smoke.passed"
idx=$SLURM_ARRAY_TASK_ID
read -r seed arm horizon < <(sed -n "$((idx+1))p" "$LR/plan/tasks.tsv")
trial="$seed/$arm/$horizon"
out="$LR/core/$trial"
dest="$LR/scores/$trial"
printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$(hostname)" "$SLURM_JOB_ID" "$seed" "$arm" "$horizon" > "$LR/logs/$idx-$SLURM_JOB_ID.start"
nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,memory.used,power.draw --format=csv,nounits -l 30 > "$LR/logs/$idx-$SLURM_JOB_ID.gpu.csv" &
monitor=$!
finish() {
    rc=$?
    kill "$monitor" 2>/dev/null || true
    echo "Finished task $idx at $(date -Is) exit=$rc"
    echo "$rc" > "$LR/logs/$idx-$SLURM_JOB_ID.exit"
}
trap finish EXIT
exec 9>"$LR/logs/$idx.lock"
flock -n 9
case "${1:-train}" in
    train) bash "$LR/train.sh" core "$seed" "$arm" "$horizon" ;;
    score) test -f "$out/complete" ;;
    *) exit 2 ;;
esac
hostpy="$H/env-dextreme/bin/python"
CUDA_VISIBLE_DEVICES="" "$hostpy" -B "$LR/study.py" training "$idx"
mkdir -p "$dest"
export FIXED_PLAY=1 TORCH_EXTENSIONS_DIR="$PRIOR_EXT" ACTION_BENCH_BUNDLE="$S/eval/joint_absolute/bundle"
export PATH="$H/env-dextreme/bin:$PATH" LD_LIBRARY_PATH="$H/env-dextreme/lib:${LD_LIBRARY_PATH:-}"
host="$H/dextreme/host"
export PYTHONPATH="$host:$REPO/research/dextreme_hands:$REPO/packages/eigendexplore/src:$HOST_COMPAT"
cd "$host"
for play in 303 404 505; do
    if [[ -s "$dest/$play.json" && -s "$dest/$play.initial.npy" ]]; then continue; fi
    tmp="$dest/$play.$SLURM_JOB_ID.partial"
    echo "Scoring $trial, play seed $play at $(date -Is)"
    "$hostpy" -u "$REPO/research/dextreme_hands/score.py" allegro "$tmp.json" \
        "$out/update-10000.pth" 491520000 --seed "$play" --full
    mv "$tmp.initial.npy" "$dest/$play.initial.npy"
    mv "$tmp.json" "$dest/$play.json"
done
CUDA_VISIBLE_DEVICES="" "$hostpy" -B "$LR/study.py" evaluation "$idx"
date -Is > "$dest/verified"
