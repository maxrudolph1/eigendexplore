#!/bin/bash
# Run this short check in an allocated LS6 GPU shell before the real pilot.
set -eo pipefail
umask 077
source "$WORK/eigendexplore/gym.sh"
repo=$STOCKYARD/documents/eigendexplore
cd "$repo/research/dppo"
export PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1
trial=$(mktemp -d "$DATA/verify-cube.XXXXXXXX")
echo "Verification directory $trial"
test -s "$ED/dextreme/installation.json" || { echo "Install Isaac Gym and register DeXtreme first." >&2; exit 1; }
args=(--task dextreme --installation "$ED/dextreme/installation.json"
      --bundle "$ED/allegro1024" --basis joint --seed 101
      --bc-checkpoint "$ED/bc-6hz-100k/unet/best.pt"
      --bc-source "$repo/research/diffusion_bc"
      --ft-denoising-steps 5 --rollout-steps 2 --iterations 2)
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2}
torchrun --standalone --nproc_per_node=3 -m script.train_dexterous "${args[@]}" --output "$trial/output" |& tee "$trial/simulator.log"
python - "$trial/output" <<'PY'
import json, sys, torch
from pathlib import Path
p = Path(sys.argv[1])
rows = [json.loads(line) for line in (p/"metrics.jsonl").read_text().splitlines()]
assert len(rows) == 2 and rows[-1]["environment_steps"] == 491520
ck = torch.load(p/"checkpoint.pt", map_location="cpu", weights_only=True)
assert ck["iteration"] == 2
assert all(torch.isfinite(w).all() for key in ["actor", "critic"] for w in ck[key].values())
print("Verified DeXtreme FT5", rows[-1])
PY
