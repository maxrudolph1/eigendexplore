#!/bin/bash
#SBATCH --job-name=dex6-ft5
#SBATCH --partition=gpu-a100
#SBATCH --account=MLL
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -eo pipefail
umask 077
source "$WORK/eigendexplore/gym.sh"
repo=$STOCKYARD/documents/eigendexplore
cd "$repo/research/dppo"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2}
export PYTHONPATH=$PWD
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
output="$ED/pilots/unet-ft5-$SLURM_JOB_ID"
mkdir -p "$ED/pilots"
test -s "$ED/dextreme/installation.json"
test -s "$ED/bc-6hz-100k/unet/best.pt"
echo "Output $output"
torchrun --standalone --nproc_per_node=3 "$repo/research/ls6/train_measured.py" dppo \
  --task dextreme --installation "$ED/dextreme/installation.json" \
  --bundle "$ED/allegro1024" --basis joint --seed 101 \
  --bc-checkpoint "$ED/bc-6hz-100k/unet/best.pt" \
  --bc-source "$repo/research/diffusion_bc" \
  --ft-denoising-steps 5 --act-steps 1 --ticks-per-target 1 --rollout-steps 16 --iterations 200 \
  --checkpoint-every 40 --output "$output"
python - "$output" <<'PY'
import json, sys, torch
from pathlib import Path
p = Path(sys.argv[1])
rows = [json.loads(line) for line in (p / "metrics.jsonl").read_text().splitlines()]
assert len(rows) == 200 and rows[-1]["environment_steps"] == 9830400
assert torch.load(p / "checkpoint.pt", weights_only=True, map_location="cpu")["iteration"] == 200
print("Verified final checkpoint", rows[-1])
PY
