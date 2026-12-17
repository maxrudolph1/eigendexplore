#!/bin/bash
#SBATCH --array=0-13%7
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --job-name=wuji-bc
set -euo pipefail
umask 077
sizes=(25000 50000 100000 500000 1000000 5000000 10000000)
n=${sizes[$((SLURM_ARRAY_TASK_ID % 7))]}
flags=()
if (( SLURM_ARRAY_TASK_ID < 7 )); then
    method=diffusion
    depth=4
else
    method=gaussian
    depth=0
    flags+=(--gaussian)
fi
root=$BC_ROOT/$method/$n
test -f "$BC_ROOT/collected"
mkdir -p "$BC_ROOT/$method"
mkdir "$root"
ln -s "$BC_ROOT/data" "$root/data"
source "$BC_REPO/research/ppo_bc/hand_env.sh" wuji "$root"
run=$root/lstm-d$depth
python "$here/recurrent.py" "$root/data" "$run" --denoise "$depth" "${flags[@]}" --samples "$n" --steps 20000
python "$here/check_recurrent.py" "$root" "$teacher" --depths "$depth"
for seed in 303 404 505; do
    python "$here/../dextreme_hands/score.py" wuji "$run/full-$seed.json" "$run/checkpoint.pt" 0 \
        --student --full --seed "$seed"
done
touch "$root/complete"
echo "evaluation_complete $method $n"
