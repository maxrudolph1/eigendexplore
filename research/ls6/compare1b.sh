#!/bin/bash
# Run one full-node DPPO condition, or both native single-GPU PPO controls.
set -eo pipefail
umask 077
source "$WORK/eigendexplore/env.sh"
source "$WORK/eigendexplore/gym.sh"
repo=$SLURM_SUBMIT_DIR/source
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
root=${1:?output root}
index=${2:?condition index}
mkdir -p "$root"
# Logging failures must never interrupt training.
trackers=()
conditions=()
start_tracker() {
    conditions+=("$1")
    "$ED/tracking/bin/python" -u "$SLURM_SUBMIT_DIR/track_1b.py" --performance "$root/$1" \
        >"$root/$1.wandb.log" 2>&1 &
    trackers+=($!)
}
finish_trackers() {
    local status=$?
    for name in "${conditions[@]}"; do
        echo "$status" >"$root/$name.exit"
    done
    for pid in "${trackers[@]}"; do
        if timeout 90 tail --pid="$pid" -f /dev/null; then
            wait "$pid" || echo "Check W&B logs under $root" >&2
        else
            echo "W&B flush timeout, metrics retained under $root" >&2
        fi
    done
}
trap finish_trackers EXIT
if [[ $index == 10 || $index == eigendexplore || $index == joint_absolute ]]; then
    methods=()
    if [[ $index == 10 ]]; then
        for method in joint_absolute eigendexplore; do
            if [[ -f "$root/$method.interactive" ]]; then
                echo "$method assigned to allocation $(cat "$root/$method.interactive")"
            else
                methods+=("$method")
            fi
        done
    else
        methods=("$index")
        [[ ! -e "$root/$index" ]] || exit 2
        (set -C; echo "${SLURM_JOB_ID:?}" >"$root/$index.interactive")
    fi
    core=$ED/core/bin/action-bench
    gpu=0
    pids=()
    for method in "${methods[@]}"; do
        "$core" config --benchmark dextreme --hand allegro --method "$method" >"$root/$method.yaml"
        start_tracker "$method"
        (
            "$core" run "$root/$method.yaml" --installation "$ED/dextreme/installation.json" \
                --output "$root/$method" --seed 101 --gpu "$gpu" --num-envs 3072 --max-epochs 20360 --prepare-only
            "$ED/core/bin/python" -u "$SLURM_SUBMIT_DIR/train_measured.py" prepared "$root/$method"
        ) >"$root/$method.log" 2>&1 &
        pids+=($!)
        gpu=$((gpu+1))
    done
    rc=0
    for p in "${pids[@]}";do wait "$p" || rc=1;done
    for method in "${methods[@]}"; do
        [[ $(wc -l < "$root/$method/performance.jsonl") == 1018 ]] || rc=1
        compgen -G "$root/$method/*/nn/last_*_ep_20360_rew_*.pth" || rc=1
    done
    exit "$rc"
fi
[[ $index =~ ^[0-9]$ ]] || exit 2
archs=(unet dppo_mlp)
depths=(5 1 2 10 20)
arch=${archs[index%2]}
k=${depths[index/2]}
cd "$repo/research/dppo"
export PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2}
# Replan on every control tick by default. Both rollouts divide 320 global lane ticks.
hold=${TARGET_TICKS:-1}
case "$hold" in
    1) rollout=16 ;;
    5) rollout=4 ;;
    *) echo "TARGET_TICKS must be 1 or 5" >&2; exit 2 ;;
esac
windows=${DPPO_WINDOWS:-1018}
[[ "$windows" =~ ^[1-9][0-9]*$ ]] || exit 2
execute=1
suffix=
if [[ -n ${SCRATCH_EXECUTE:-} ]]; then
    execute=$SCRATCH_EXECUTE
    [[ $execute =~ ^(1|2|4|8)$ && $hold == 1 && $index -lt 2 ]] || exit 2
    rollout=$((16 / execute))
    k=20
    suffix="-scratch-exec$execute"
    init=(--scratch-architecture "$arch")
    if [[ -n ${SCRATCH_PREDICT:-} ]]; then
        init+=(--prediction-horizon "$SCRATCH_PREDICT")
        suffix+="-pred$SCRATCH_PREDICT"
    fi
else
    init=(--bc-checkpoint "$ED/bc-6hz-100k/$arch/best.pt" --bc-source "$repo/research/diffusion_bc"
          --ft-denoising-steps "$k")
fi
per_window=$((320 / (rollout * hold * execute)))
iterations=$((windows * per_window))
checkpoint_every=$((20 * per_window))
name=$arch-ft$k-hz$((30 / hold))$suffix
dest=$root/$name
start_tracker "$name"
echo "Training $dest"
torchrun --standalone --nproc_per_node=3 "$SLURM_SUBMIT_DIR/train_measured.py" dppo \
    --task dextreme --installation "$ED/dextreme/installation.json" \
    --bundle "$ED/allegro1024" --basis joint --seed 101 \
    "${init[@]}" --act-steps "$execute" --ticks-per-target "$hold" --rollout-steps "$rollout" \
    --iterations "$iterations" --checkpoint-every "$checkpoint_every" \
    --output "$dest" >"$dest.log" 2>&1
[[ $(wc -l < "$dest/performance.jsonl") == "$windows" ]]
python - "$dest" "$iterations" "$windows" <<'PY'
import json,sys,torch
from pathlib import Path
p=Path(sys.argv[1])
rows=[json.loads(line) for line in (p/'metrics.jsonl').read_text().splitlines()]
assert len(rows)==int(sys.argv[2]) and rows[-1]["environment_steps"]==int(sys.argv[3])*983040
ck=torch.load(p/'checkpoint.pt',map_location='cpu',weights_only=True)
assert ck['iteration']==len(rows)
assert all(torch.isfinite(w).all() for key in ('actor','critic') for w in ck[key].values())
print(rows[-1])
PY
