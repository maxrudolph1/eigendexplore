#!/bin/bash
# Short three-rank timing checks in a single allocated GPU node.
set -eo pipefail
umask 077
source "$WORK/eigendexplore/gym.sh"
repo=$STOCKYARD/documents/eigendexplore
cd "$repo/research/dppo"
export PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2}
root=$(mktemp -d "$ED/check-depths.XXXXXXXX")
echo "$root"
rc=0
for k in 1 20 5 2 10; do
  for arch in unet dppo_mlp; do
    name=$arch-ft$k
    echo "$(date -Is) $name"
    if torchrun --standalone --nproc_per_node=3 -m script.train_dexterous \
      --task dextreme --installation "$ED/dextreme/installation.json" \
      --bundle "$ED/allegro1024" --basis joint --seed 101 \
      --bc-checkpoint "$ED/bc-6hz-100k/$arch/best.pt" \
      --bc-source "$repo/research/diffusion_bc" \
      --ft-denoising-steps "$k" --rollout-steps 8 --iterations 2 \
      --output "$root/$name" >"$root/$name.log" 2>&1; then
      tail -1 "$root/$name/metrics.jsonl"
    else
      echo "FAILED $name"
      rc=1
    fi
  done
done
exit "$rc"
