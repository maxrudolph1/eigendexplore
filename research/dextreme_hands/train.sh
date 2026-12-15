#!/bin/bash
set -euo pipefail
r=$PWD
repo=$(cd "$(dirname "$0")/../.." && pwd)
hand=$1
method=$2
name=$3
case $hand in wuji) n=20;; sharpa) n=22;; *) exit 1;; esac
out=$r/$name
unset EIGENDEXPLORE_SETTINGS
case $method in
  eigendexplore) export EIGENDEXPLORE_SETTINGS="$r/$hand.json";;
  joint_absolute) ;;
  *) exit 1;;
esac
shift 3
test -s "$out/wandb-url.txt"
echo "PPO condition $hand $method $name"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 CXX=/usr/bin/g++ MAX_JOBS=2 PYTHONDONTWRITEBYTECODE=1
export PATH="$DEX_ENV/bin:$PATH" PYTHONPATH="$r/host-$hand:$repo/packages/eigendexplore/src:$repo/research/ls6" TORCH_EXTENSIONS_DIR="$out/ext"
export ACTION_BENCH_RUN_DIR="$out"
unset ACTION_BENCH_BUNDLE
mkdir "$TORCH_EXTENSIONS_DIR"
export TRITON_CACHE_DIR="$out/triton" TORCHINDUCTOR_CACHE_DIR="$out/inductor"
cd "$out"
nvidia-smi --query-gpu=name,memory.free --format=csv
set -x
python "$repo/research/ls6/train_measured.py" ppo task=AllegroHandDextremeADR multi_gpu=False headless=True force_render=False task.env.numEnvs=3072 task.env.numActions=$n task.env.numLatentObs=0 seed=101 experiment="$name" +full_experiment_name="$name" +train.params.config.train_dir="$r/runs" task.env.asset.assetFileName="$hand/hand.urdf" task.env.startObjectPoseDY=-0.085 task.env.startObjectPoseDZ=0.068 task.env.random_network_adversary.enable=False task.env.actionPenaltyScale=0 task.env.actionDeltaPenaltyScale=0 'task.task.adr.params.action_delay_prob.init_range=[0,0]' 'task.task.adr.params.action_delay_prob.limits=[0,0]' task.task.adr.params.action_delay_prob.delta=0.0 max_iterations=20360 train.params.config.save_frequency=400 "$@"
echo training_complete
