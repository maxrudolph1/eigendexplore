#!/bin/bash
#SBATCH --job-name=wuji-data
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
set -euo pipefail
umask 077
if [[ ! -f $BC_ROOT/collected ]]; then
    bash "$BC_REPO/research/ppo_bc/wuji_collect.sh"
fi
source "$BC_REPO/research/ppo_bc/hand_env.sh" wuji "$BC_ROOT"
python "$here/recurrent.py" "$BC_ROOT/data" "$BC_ROOT/smoke-10m" --denoise 4 --samples 10000000 --steps 40
python - "$BC_ROOT" <<'PY'
import json, sys, torch
from pathlib import Path
from budgets import segments
root = Path(sys.argv[1])
paths = sorted((root / 'data').glob('train-*.pt'))
assert len(paths) == 3
parts = [torch.load(p, weights_only=True, mmap=True, map_location='cpu') for p in paths]
done = torch.cat([d['terminated'] | d['timeout'] for d in parts], 1)
summary = {}
prev = None
for size in (25000, 50000, 100000, 500000, 1000000, 5000000, 10000000):
    ids = segments(done, size, 101)
    if prev is not None:
        assert torch.equal(prev[:, 0], ids[:len(prev), 0])
        assert (prev[:, 1] <= ids[:len(prev), 1]).all()
    summary[size] = dict(lane_prefixes=len(ids), context_only_rows=int(ids[:,2].sum()))
    prev = ids
assert torch.equal(prev, torch.load(root/'smoke-10m/intervals.pt', weights_only=True))
(root/'subsets.json').write_text(json.dumps(summary, indent=2))
print(summary)
PY
echo data_ready
