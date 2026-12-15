# DeXtreme hand experiments

These research scripts reproduce the hand preparation and the four training conditions in [E008](../../docs/experiment_logbook.md#e008). The public DeXtreme preset still supports Allegro only. The simulator adaptations assume the release-patched IsaacGymEnvs revision `aeed298`. Wuji and Sharpa retain the host gains and effort settings. Their physical fidelity is unverified.

## Inspect the results

Run `python research/dextreme_hands/snapshot.py` from the repository root with Matplotlib to regenerate the three plots from the [training CSV](../../docs/experiments/e006-e008-training.csv) and the [probe counts](../../docs/dextreme-hand-diagnostics.md). Supplying the original artifact directory as the sole argument rebuilds the CSV from the first 850 original and 440 corrected performance windows per condition. The plots use goals summed across the last 20 windows divided by 19,660,800 transitions and multiplied by 1,000. The two panels for E008 have different vertical scales.

## Prepare a new workspace

Follow the [DeXtreme installation guide](../../docs/dextreme.md). Run these commands from the repository root in the modern core Python environment. Export absolute paths for the empty shared work directory `HAND_WORK`, the patched IsaacGymEnvs checkout `DEX_HOST` and the separate simulator environment prefix `DEX_ENV`. The latter needs the patched rl_games, Ninja and working task discovery dependencies including pysdf. The original cluster jobs isolated an incompatible pysdf binary during unrelated IndustReal imports. This launcher assumes a compatible installation.

```sh
mkdir -p "$HAND_WORK"
python research/dextreme_hands/fetch.py
python research/dextreme_hands/prepare.py
python research/dextreme_hands/corrected.py
```

The first script downloads the URDFs and meshes pinned by the retargeting recipes. The second creates the two original host copies. The per-hand JSON files here record Isaac Gym joint order and limits from the seed 202 probes. The third script checks them against the catalog and generates normalized exploration settings and new host copies under `corrected-ppo/`. It excludes the diagnosed pairs with one shared bit per pair and checks readback. Keep the original asset directories in place because the host copies reference them.

## Launch a new comparison

On Slurm, export `TRACK_PYTHON` as the absolute path to a Python executable with W&B and TensorBoard, set `WANDB_ENTITY` and `WANDB_PROJECT`, and authenticate W&B. From the same repository root submit `sbatch research/dextreme_hands/full.sh` once. The task order is Wuji vanilla, Wuji EigenDExplore, Sharpa vanilla and Sharpa EigenDExplore. Each task requires online logging before starting PPO. The simulator and tracking environments run as separate processes.

Each job saves checkpoints every 400 epochs in `corrected-ppo/runs/<hand>-<method>-<array>/nn/`. Its sibling run directory under `corrected-ppo/` contains the configuration, W&B URL, measured training windows and final evaluation. Scoring uses the recurrent actor mean, seed 202, 1,024 first episodes and a 480-tick cap. Check for `evaluation_complete` in the job log before treating a score as final.
