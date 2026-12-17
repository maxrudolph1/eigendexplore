#!/bin/bash
# Run the paired Wuji data sweep inside an existing single-GPU allocation.
set -euo pipefail
umask 077
here=$BC_REPO/research/ppo_bc
cd "$BC_ROOT"
exec 9>"$BC_ROOT/local.lock"
flock -n 9 || exit 1
echo "Local sweep on $(hostname) allocation ${SLURM_JOB_ID:-local} $(date -Is)"
sizes=(25000 50000 100000 500000 1000000 5000000 10000000)
methods=(diffusion gaussian)
# Register every task before waiting on the shared source dataset.
mkdir -p local
for n in "${sizes[@]}"; do
    for method in "${methods[@]}"; do
        file=local/$method-$n.state
        if [[ ! -s $file ]]; then echo awaiting_data >"$file"; fi
    done
done
if [[ -n ${COLLECTOR_PID:-} ]]; then
    while [[ ! -f collected ]] && kill -0 "$COLLECTOR_PID" 2>/dev/null; do sleep 5; done
fi
if [[ ! -s subsets.json ]]; then
    echo "Preparing and verifying subsets $(date -Is)"
    bash "$here/wuji_prepare.slurm" > local/prepare.log 2>&1
fi

run_task() (
    set -euo pipefail
    phase=$1
    method=$2
    n=$3
    root="$BC_ROOT/$method/$n"
    state="$BC_ROOT/local/$method-$n.state"
    flags=()
    if [[ $method == diffusion ]]; then depth=4; else depth=0; flags+=(--gaussian); fi
    run="$root/lstm-d$depth"
    mkdir -p "$root"
    if [[ ! -L $root/data ]]; then ln -s "$BC_ROOT/data" "$root/data"; fi
    source "$here/hand_env.sh" wuji "$BC_ROOT"
    echo "$phase $method $n $(date -Is)"
    if [[ $phase == train ]]; then
        if [[ -f $root/trained ]]; then exit 0; fi
        echo training >"$state"
        python "$here/recurrent.py" "$root/data" "$run" --denoise "$depth" "${flags[@]}" --samples "$n" --steps 20000
        touch "$root/trained"
        echo trained >"$state"
    else
        if [[ -f $root/complete ]]; then exit 0; fi
        test -f "$root/trained"
        echo evaluating >"$state"
        python "$here/check_recurrent.py" "$root" "$teacher" --depths "$depth"
        for seed in 303 404 505; do
            if [[ ! -s $run/full-$seed.json ]]; then
                python "$here/../dextreme_hands/score.py" wuji "$run/full-$seed.json" "$run/checkpoint.pt" 0 \
                    --student --full --seed "$seed"
            fi
        done
        touch "$root/complete"
        echo complete >"$state"
    fi
    echo "finished $phase $method $n $(date -Is)"
)
failed=0
for phase in train evaluate; do
    if [[ $phase == train ]]; then
        for file in local/*.state; do
            if grep -qx awaiting_data "$file"; then echo ready >"$file"; fi
        done
    fi
    for n in "${sizes[@]}"; do
        echo "$phase pair $n $(date -Is)"
        pids=()
        for method in "${methods[@]}"; do
            run_task "$phase" "$method" "$n" >>"local/$method-$n.log" 2>&1 &
            pids+=("$!")
        done
        for i in 0 1; do
            if ! wait "${pids[$i]}"; then
                echo "$phase failed for ${methods[$i]} $n"
                echo "failed_$phase" >"local/${methods[$i]}-$n.state"
                failed=1
            fi
        done
        if [[ $phase == evaluate ]]; then
            MPLCONFIGDIR="$BC_ROOT/mpl" "$PLOT_PYTHON" "$here/wuji_compare.py" "$BC_ROOT" >local/report.log 2>&1 || {
                grep -q 'Partial comparison only' local/report.log || cat local/report.log
            }
        fi
    done
done
MPLCONFIGDIR="$BC_ROOT/mpl" "$PLOT_PYTHON" "$here/wuji_compare.py" "$BC_ROOT"
exit "$failed"
