# Human exploration priors for Allegro, Wuji and Sharpa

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

For the December 22 Allegro priors, use the [pinned Hugging Face download](HANDOFF.md)
and continue at [Training](#training). The four files total about 27.6 MB.
Regenerate the launch plans locally because they embed server paths.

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

## Wuji and Sharpa inputs

Use one fresh STUDY directory per hand. Prepare the [corrected DeXtreme
hosts](../dextreme_hands/README.md#prepare-a-new-workspace) once and export
HAND_WORK. These research hosts retain the original gains and effort limits.
Physical fidelity remains unverified. Keep the public preset on Allegro.

Set HAND to wuji or sharpa. Use the same 408 EgoStand IDs, 6 Hz landmarks
and canonical MANO keypoints for each. For the EgoStand-train.csv export
with source_episode_uuid, replace recording_id below with source_episode_uuid.

```bash
export HAND=wuji
python -m research.human_priors.subset "$CSV" "$ARCHIVE" "$STUDY" "$HAND" recording_id
python scripts/retarget.py --hand "$HAND" --input "$STUDY/keypoints" --output "$STUDY/joints"
```

Continue from the fit command above through validation for each hand.
Each model predicts that hand's normalized joint angles. The corrected
host asserts its URDF joint order. The adapter permutes the observed
joints to the training layout and the exploration factors back to host order.
The structured covariance has trace half the action dimension, including
the isotropic fallback. Keep HAND exported for stage.sh. For Allegro use
HAND=allegro and the original inputs.

## Training

Prepare both Allegro templates for every study using the modern action-bench
installation. The research launcher substitutes the corrected host, asset,
cube offset, joint count and Eigen settings when HAND selects another hand.

```bash
for method in joint_absolute eigendexplore; do
  action-bench config --benchmark dextreme --hand allegro --method "$method" > "$STUDY/$method.yaml"
  action-bench run "$STUDY/$method.yaml" --installation "$INSTALLATION" \
    --output "$STUDY/$method" --seed 101 --gpu 0 --num-envs 3072 --max-epochs "${SCHEDULE_UPDATES:-40691}" --prepare-only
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

The pilot is separate. By default core starts from scratch for each seed and saves
every 1,000 updates plus updates 0 and 40,691. Each update covers 3,072 × 16
transitions. The first whole rollout at or above 2B ends at 2,000,044,032.
The final performance window covers 11 updates. Each run records protocol.json,
coordinates.npz, progress.jsonl and performance.jsonl. The smoothed RMS is
the action difference in normalized coordinates after clipping and applying
the current EMA, before additional ADR perturbations. The dense Gaussian uses
full float32 matrix multiplication. Compilation is disabled across arms.
Timing starts after simulator construction and the initial checkpoint.
Training completion markers do not imply full-episode scoring.


### Reproduce the E021 training protocol

Use a fresh study directory, the [pinned Allegro inputs](HANDOFF.md) and
the same simulator installation. Set these variables **before** preparing
the two templates and keep them exported through all three stages.

```bash
export HAND=allegro CORE_UPDATES=10000 SCHEDULE_UPDATES=20360
```

This stops core training at 491,520,000 transitions. The actor learning rate
decays toward its floor over 20,360 updates. The smoke and pilot stages
stop after 2 and 2,000 updates on that same schedule. For a direct invocation
of a single fresh run, specify the horizon on the command line too. The
launcher controls `max_iterations` even when the template has its own value.

```bash
python -m research.human_priors.launch "$STUDY/joint_absolute/launch.json" \
  "$STUDY/core/101/DP" DP 101 10000 --schedule-updates 20360 \
  --hand allegro --paired "$STUDY/paired.npz" --ema "$STUDY/ema.pt"
```

Use either the staged workflow below or a direct invocation per trial.
Verify `updates`, `schedule_updates` and `max_iterations` in `protocol.json`.
Unset `CORE_UPDATES` and `SCHEDULE_UPDATES` to restore the 40,691-update
defaults. See the [reproduction audit](../../docs/experiments/human-priors/reproduction.md)
for the checks against the original runs.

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

## Extending a saved run

Copy the matching protocol.json alongside the original update file. Use a
new output directory and specify the absolute final update. For example,
to extend the Allegro DP seed 101 run from E021, use

```bash
python -m research.human_priors.launch "$STUDY/joint_absolute/launch.json" \
  "$STUDY/continued/101/DP" DP 101 40691 --hand allegro \
  --paired "$STUDY/paired.npz" --ema "$STUDY/ema.pt" \
  --resume "$OLD_RUN/update-10000.pth"
```

The host restores the actor, critic, optimizers, normalizers, counters and
ADR state. The actor learning rate decays linearly from its saved value to
the original floor at update 40,691. Episodes, recurrent states, prior history
and sampling streams restart. Elapsed time covers the new segment.
E021 used a 20,360-update decay horizon for its first 10,000 updates.
Analyze continuations separately from fresh runs with a 40,691-update schedule.

## Deterministic evaluation of the 2B comparison

Use [evaluation_grid.py](evaluation_grid.py) to select the nearest saved update
to each 100M milestone from 0 to 2B. The last point is update 40,691. Keep
the target and actual transition counts separate. The 2B study uses four
arms in order IID, EigenDExplore, P and DP, with training seeds 101–105.

Run [evaluate.py](evaluate.py) in the pinned simulator interpreter from the
matching host root, with that host and `research/dextreme_hands` on PYTHONPATH.
Use the corrected host for Wuji or Sharpa. Set FIXED_PLAY=1 and unset
PPO_TASK_CONFIG and EIGENDEXPLORE_SETTINGS. For Allegro export
ACTION_BENCH_BUNDLE pointing to a fresh 1,024-lane DeXtreme bundle for the
appropriate method (EigenDExplore for that arm, joint absolute otherwise).
Generate it with the template commands above using `--num-envs 1024` in
a separate directory. Unset ACTION_BENCH_BUNDLE on the other hands.

The [scorer](../dextreme_hands/score.py) loads the actor and normalizers
strictly after excluding the Eigen noise parameters. It takes the recurrent
mean action without diffusion or sampled noise. Fixed play freezes ADR at
the released ranges, sets target smoothing to 0.1878, disables randomized
initial progress and retains the native 30-success limit. Each seed scores
one full episode in each of 1,024 environments. A safety limit of 12,000
ticks fails the whole seed if any episode is still active.

For example, with ROOT set to the three-hand study root and REPO set to the
checkout, run one checkpoint in a batch allocation after preparing the host.

```bash
out="$ROOT/eval/$HAND/$TRAIN_SEED/$ARM/$UPDATE"
mkdir -p "$out"
for seed in 303 404 505; do
  "$HOST_PYTHON" "$REPO/research/human_priors/evaluate.py" \
    "$ROOT/$HAND/core/$TRAIN_SEED/$ARM/update-$UPDATE.pth" "$out/$seed.json" "$seed"
done
```

From the checkout run `python3 research/human_priors/evaluation_grid.py "$ROOT"`
when no other report writer is active. Under eval/, grid.csv records the
requested and actual steps. checkpoints.csv pools the three seeds only when
all 3,072 episodes are available. methods.csv reports mean poses per episode
and the standard error across all five training seeds. Missing results stay
absent. Keep these evaluation scores separate from training performance.
