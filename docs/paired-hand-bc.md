# Distilling 1B vanilla PPO on Wuji and Allegro

The question is whether a single diffusion step improves recurrent behavior cloning relative to direct regression on the same demonstrations. Compare each student with its own teacher. The hands differ in geometry, controller width and teacher performance.

| Hand | Vanilla PPO teacher | Policy inputs | Commands |
| --- | --- | ---: | ---: |
| Wuji | 151078 task 0, corrected palm collisions | 58 | 20 |
| Allegro | 150974 task 0, stock pose and asset | 50 | 16 |

Both teachers use training seed 101 and the final epoch 20,360 checkpoint. The [previous Allegro study](ppo-distillation.md) used a different teacher and evaluation distribution. Collect fresh demonstrations for each hand. Use the matching host throughout, including the [Wuji exclusions](dextreme-hand-diagnostics.md). To study pre-correction Wuji separately, pair 150804 task 0 with its original host in a fresh run.

## Protocol

1. Collect clipped recurrent mean commands at 30 Hz, using the final PPO training ranges and smoothing and no exploration noise. Keep successes and failures. Use 1,024 lanes for 4,096 ticks each on seeds 810, 811 and 812 (12,582,912 training transitions per hand). Reserve seed 910 for 1,024 ticks (1,048,576 validation transitions). Check the simulator joint order and next-observation action alignment.
2. Train from scratch on each hand's data with seed 101. Both students use the PPO mean architecture, a 1,024-unit LSTM and two 512-unit hidden layers. Direct BC regresses one command. Diffusion BC predicts the clean command from one noisy sample. Replan every tick. Use 20,000 AdamW updates with 128 lanes × 16 ticks, gradient clipping at 1 and cosine decay from 0.0003 to 0.00003. Fit normalization on training data only.
3. Verify teacher replay, reset masks and student validation MAE and MSE. Evaluate each teacher and both frozen students on seeds 303, 404 and 505, with 1,024 full episodes after randomized startup per seed through native termination. Reject unfinished lanes at 26,000 ticks. Compare paired per-seed mean return, completed poses and poses per episode. One training seed cannot measure training variance.

## Launch

From the repository root, export absolute paths for the repository (BC_REPO), a new shared output directory (BC_ROOT), simulator environment (DEX_ENV), matched host checkouts (WUJI_HOST and ALLEGRO_HOST) with their resolved training YAMLs (WUJI_CONFIG and ALLEGRO_CONFIG) and final checkpoints (WUJI_TEACHER and ALLEGRO_TEACHER). The simulator Python needs the pinned rl_games and Isaac Gym installations, Ninja and einops. DEX_COMPAT can supply additional simulator dependencies.

```bash
mkdir -p "$BC_ROOT"
python3 - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ["BC_ROOT"])
wuji = json.loads(Path("research/dextreme_hands/wuji.json").read_text())["joints"]
allegro = json.loads(Path("docs/ppo-distillation/dataset.json").read_text())[0]["joint_names"]
for hand, names in [("wuji", wuji), ("allegro", allegro)]:
    (root / f"{hand}.json").write_text(json.dumps(names))
PY
sbatch --partition=allnodes --output="$BC_ROOT/%A_%a.log" research/ppo_bc/hands.slurm
```

The [launcher](../research/ppo_bc/hands.slurm) runs one GPU task per hand, Wuji first in array order. Each task runs collection, audit, both fits and scoring sequentially. Under `$BC_ROOT/<array>/<hand>/`, inspect `audit.json`, `teacher-<seed>.json` and the `lstm-d0` and `lstm-d1` folders for checkpoints, training metrics, validation errors and full scores. Require `evaluation_complete` in each task log. Data and weights stay external.
