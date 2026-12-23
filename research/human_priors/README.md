# Allegro human exploration priors

Research adapter for the [paired exploration study](../../docs/human-priors-for-ppo-exploration.md).
Only the training policy uses the factors. All four matched arms use the
joint-absolute target bundle. IID and EigenDExplore use their native models.

## Moving to another server

Start from the repository root. Initialize the pinned submodule and follow
the [DeXtreme installation guide](../../docs/dextreme.md), including its
simulator smoke test. Install einops in the DeXtreme host for DP and DT.
Use absolute paths for the new installation record and a fresh, uniquely
named external study directory.

```bash
git submodule update --init --recursive research/dppo
export STUDY INSTALLATION
mkdir -p "${STUDY:?set STUDY first}"
export PYTHONPATH="$PWD:$PWD/research/dppo${PYTHONPATH:+:$PYTHONPATH}"
```

To reuse the December 22 priors, transfer **paired.npz**, **ema.pt** and
**validation.json** together from the original study root into STUDY through
private storage. The retrained U-Net selected update 88,000. Keep fit.json
for provenance. The four files total about 27.6 MB. With a private copy of
the study archive, extract it using `tar -xzf "$PRIOR_ARCHIVE" -C "$STUDY"`.
Fresh PPO runs do not need optimizer states, PPO checkpoints or raw recordings.
Skip the fitting section below. Regenerate the launch plans
on the destination because the saved commands embed local paths. Git contains
the research code only.

## Inputs and preflight

Run from the checkout with the core environment, including einops and the retarget extra,
and add the checkout and research/dppo to PYTHONPATH. Use a fresh external
STUDY directory. To reconstruct the E001 split from an archive containing all
408 recording IDs, supply the original CSV and the 6 Hz archive root.

```bash
python -m research.human_priors.subset "$CSV" "$ARCHIVE" "$STUDY"
python -m research.human_priors.fit "$STUDY/split.json" "$STUDY"
python -m research.human_priors.noise
python research/diffusion_bc/train.py --manifest "$STUDY/split.json" \
  --output "$STUDY/replica" --architecture unet --previous 0 --device cuda \
  --seed 42 --steps 100000 --batch 64 --eval-every 1000 --eval-count 256
python -m research.human_priors.validate "$STUDY"
```

The December 22 study uses the best validation EMA of a new replica.
Its selected update may differ from E001. The model sees normalized joints.
The first 16 actor inputs use the wider caps URDF limits. The adapter
converts observations to radians and then applies the target bundle's
joint permutation, signs and normalization. Keep the same pinned host and
rl_games patches. A change to the actor input order requires review.

## Training

Prepare the two templates once using the modern action-bench installation.

```bash
for method in joint_absolute eigendexplore; do
  action-bench config --benchmark dextreme --hand allegro --method "$method" > "$STUDY/$method.yaml"
  action-bench run "$STUDY/$method.yaml" --installation "$INSTALLATION" \
    --output "$STUDY/$method" --seed 101 --gpu 0 --num-envs 3072 --max-epochs 20360 --prepare-only
done
```

Use stage.sh under Slurm with STUDY exported and one GPU per task.
The smoke and pilot arrays use indices 0–5. Core uses 0–29, six arms per
seed. Run the following checks with the host interpreter after the corresponding
array succeeds. The gate verifies all six initial states, actor updates,
checkpoint frame counts, finite diagnostics and stored likelihoods.

```bash
python -m research.human_priors.gate "$STUDY/smoke" 2
python -m research.human_priors.gate "$STUDY/pilot" 2000
```

The pilot is separate. Core starts from scratch for each seed and saves
updates 0 through 10000 at 1000-update intervals. Each run records protocol.json,
coordinates.npz, progress.jsonl and performance.jsonl. The smoothed RMS is
the action difference in normalized coordinates after clipping and applying
the current EMA, before additional ADR perturbations. The dense Gaussian uses
full float32 matrix multiplication. Compilation is disabled across arms.
Timing starts after simulator construction and the initial checkpoint.
Training completion markers do not imply full-episode scoring.


## Running and tracking

Submit from the repository root. Set HOST_PYTHON to the DeXtreme interpreter.
Use the local partition, time and CPU requirements for each array. Create the
shared parents before dispatch to avoid simultaneous directory creation on NFS.

```bash
mkdir -p "$STUDY"/{smoke,pilot,core/{101..105}}
stage=research/human_priors/stage.sh
sbatch --wait --gres=gpu:1 --array=0-5 "$stage" smoke &&
  "$HOST_PYTHON" -m research.human_priors.gate "$STUDY/smoke" 2 &&
  sbatch --wait --gres=gpu:1 --array=0-5 "$stage" pilot &&
  "$HOST_PYTHON" -m research.human_priors.gate "$STUDY/pilot" 2000 &&
  sbatch --gres=gpu:1 --array=0-29%10 "$stage" core
```

For a single run on an allocated GPU without Slurm, use the same arm order
as [stage.sh](stage.sh). For example, run the two-update DT check with
`SLURM_ARRAY_TASK_ID=5 bash research/human_priors/stage.sh smoke`.
Each output directory must be new.

Optional W&B tracking uses a separate CPU process with wandb 0.22.3.
Authenticate locally, export WANDB_ENTITY, WANDB_PROJECT and STUDY, and run
`python -m research.human_priors.publish` from the checkout. The study
directory name determines remote IDs. Use a distinct name for each independent
study. Start after validation. The publisher backfills existing rows and
follows new runs until the full slate completes. For partial studies, stop
the publisher after all intended runs have wandb-finished markers.
