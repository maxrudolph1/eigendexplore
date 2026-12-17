#!/bin/bash
#SBATCH --array=0-1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --job-name=hands-bc
set -euo pipefail
umask 077
hands=(wuji allegro)
hand=${hands[$SLURM_ARRAY_TASK_ID]}
root=$BC_ROOT/$SLURM_ARRAY_JOB_ID/$hand
mkdir -p "$(dirname "$root")"
mkdir "$root" "$root/data"
source "$BC_REPO/research/ppo_bc/hand_env.sh" "$hand" "$root"
score=$here/../dextreme_hands/score.py
git -C "$BC_REPO" rev-parse HEAD > "$root/revision"
git -C "$BC_REPO" diff HEAD -- research/{ppo_bc,dextreme_hands} > "$root/changes.patch"
for i in 0 1 2; do
    python "$here/collect.py" "$teacher" "$root/data/train-$i.pt" train "$((810+i))" 4096 \
        --hand "$hand" --joints "$BC_ROOT/$hand.json"
done
python "$here/collect.py" "$teacher" "$root/data/valid.pt" valid 910 1024 \
    --hand "$hand" --joints "$BC_ROOT/$hand.json"
python "$here/audit.py" "$root/data" > "$root/audit.json"
for depth in 0 1; do
    python "$here/recurrent.py" "$root/data" "$root/lstm-d$depth" --denoise "$depth" --steps 20000
done
python "$here/check_recurrent.py" "$root" "$teacher" --depths 0 1
for seed in 303 404 505; do
    python "$score" "$hand" "$root/teacher-$seed.json" "$teacher" 1000734720 --full --seed "$seed"
    for depth in 0 1; do
        run="$root/lstm-d$depth"
        python "$score" "$hand" "$run/full-$seed.json" "$run/checkpoint.pt" 0 --student --full --seed "$seed"
    done
done
echo "evaluation_complete $hand"
