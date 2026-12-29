# Allegro actor learning-rate decay comparison

**December 29, 2026.** This study tests whether the decay horizon changes the advantage of Diffusion Posture (DP) over IID. The [earlier comparison](../allegro-comparison.md) confounded this change with independent training runs. The new runs use one training implementation for both schedules.

## Design

Each training seed receives all four conditions. We rotate their submission order across blocks. The five new seeds 106–110 form the primary sample. Seeds 103 and 105 were selected because their original fixed-play outcomes strongly favored DP in opposite studies. Their eight repeats are diagnostics for variability under the same method, schedule and seed. They stay separate from the primary estimate.

| Training method | 20,360-update decay | 40,691-update decay |
|---|---|---|
| DP | 5 new + 2 repeats | 5 new + 2 repeats |
| IID | 5 new + 2 repeats | 5 new + 2 repeats |

All 28 policies start fresh and train for **10,000 updates**, or 491,520,000 transitions at 3,072 lanes × 16 ticks. They use the same native joint-absolute template, recurrent PPO, patch set, hand, rewards, critic rate of 0.00005, action smoothing, and automatic domain randomization (ADR). DP uses the original frozen update-88,000 prior. The code snapshot uses the E022 trainer and evaluator with the [explicit horizon option](../../../../research/human_priors/launch.py). Both studies' saved prior inputs matched byte for byte. The [smoke checks](study.py) compare initial network, normalizer, optimizer and ADR states against seed 103 and verify the rates saved after two PPO updates.

The schedule change starts small. The actor rate at update *u* is `0.000001 + 0.000099 × (1 − u / horizon)`. The difference grows throughout the run.

| PPO update | Short horizon | Long horizon | Relative increase |
|---:|---:|---:|---:|
| 0 | 0.00010000 | 0.00010000 | 0% |
| 2,000 | 0.00009028 | 0.00009513 | 5.4% |
| 4,000 | 0.00008055 | 0.00009027 | 12.1% |
| 10,000 | 0.00005138 | 0.00007567 | 47.3% |

## What would explain the reversal?

**Primary comparison.** For each fresh seed, subtract the IID fixed-play mean from the DP fixed-play mean under each horizon. Then subtract the short-horizon margin from the long-horizon margin. A consistently negative change would support schedule sensitivity specific to the comparison. Also report each method's individual change so that an IID improvement can be distinguished from a DP decline. Use all five paired differences, a descriptive 95% t interval with four degrees of freedom and means leaving out each seed in turn.

**Fixed-play evaluation.** Each job scores the recurrent mean actor at update 10,000 on evaluation seeds 303, 404 and 505 with 1,024 full first episodes each. Use the same joint-absolute bundle, fixed play ranges, 0.1878 action smoothing and a 30-success limit. Require zero unfinished episodes. Pool logged `goals_per_episode` by completed episode count, including zero-pose episodes. The unit of replication is the training seed. Report mean poses per episode.

**Training diagnostics.** Use the [training window exporter](../allegro_dynamics.py) to pool completed episodes per seed over nonoverlapping 200-update windows. Report training mean poses per episode separately at 4,000 and 10,000. Track the first of two consecutive windows at one and five mean poses per episode. Missing thresholds at the stop are censored. Compare timing with the first logged ADR range change, saved optimizer rates, independent exploration scales, clipping, smoothed perturbation RMS and policy KL sampled every 20 updates. A gap that appears before the first boundary change cannot be initiated by that change. A later gap can include feedback from ADR.

**Same-seed variation.** Compare each historical repeat with the corresponding archived run under its own schedule. A large shift here or inconsistent schedule effects across fresh seeds would weaken a schedule-only explanation. GPU simulation can diverge before the first optimizer update even with identical initial networks. The runs preserve adaptation throughout, so they measure the total effect of assigning a schedule, including downstream ADR effects. They do not isolate the direct effect of ADR.

## Reproduction and handoff

Use a new private study directory on shared storage. In Bash, set `D` to this script directory, `ROOT` to the new study directory, `E021` and `E022` to the original trusted study roots and `CHECKOUT` to the current repository. Supply the same simulator installation root `H` and compatibility directory `HOST_COMPAT` as E022. Use absolute paths. The private `env.sh` sets the same thread counts, per-node extension cache and import order for each job. Sourcing it changes directory to the frozen code.

```bash
set -euo pipefail
umask 077
mkdir "$ROOT"
mkdir -p "$ROOT"/{logs,inputs,plan,core,scores,smoke/103/{DP,IID}}
cp -a "$E022/code" "$ROOT/code"
cp "$CHECKOUT/research/human_priors/launch.py" "$ROOT/code/research/human_priors/"
cp "$E022/allegro"/{ema.pt,paired.npz,fit.json,validation.json} "$ROOT/inputs/"
cp "$D"/*.py "$D"/*.sh "$D"/../{allegro_dynamics.py,allegro-training.csv,fixed-10000.csv} "$ROOT/"
cd "$ROOT"
printf 'export LR=%q O=%q S=%q H=%q HOST_COMPAT=%q\n' \
  "$ROOT" "$E021" "$E022" "$H" "$HOST_COMPAT" > env.sh
cat >> env.sh <<'ENV'
export REPO="$LR/code" PRIOR_EXT="$LR/ext-$(hostname -s)" CXX=/usr/bin/g++ MAX_JOBS=2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REPO:$REPO/src:$REPO/packages/eigendexplore/src:$REPO/research/dppo"
unset PPO_TASK_CONFIG EIGENDEXPLORE_SETTINGS ACTION_BENCH_BUNDLE CROSS_WANDB_GROUP FIXED_PLAY
cd "$REPO"
ENV
(source ./env.sh && CUDA_VISIBLE_DEVICES="" "$H/env-dextreme/bin/python" -B "$LR/study.py" plan)
sbatch --parsable --wait --partition=allnodes -J alr-smoke -c4 --mem=16G --gres=gpu:1 \
  -t 00:15:00 -o "$ROOT/logs/smoke-%j.log" smoke.sh > smoke-job &&
  ./check-smoke.sh && ./submit.sh
```

After successful submission, use the saved array ID for the CPU collector. Avoid submitting the same array twice.

```bash
sbatch --parsable --partition=allnodes -J alr-report -c2 --mem=8G -t 00:30:00 \
  --dependency=afterany:$(cat core-job) --kill-on-invalid-dep=yes \
  -o "$ROOT/logs/report-%j.log" collect.sh > collect-job
python3 -B status.py
```

The zero-based task ID indexes `plan/tasks.tsv`. Training logs are `logs/core-<array>_<task>.log`. Each `core/<seed>/<arm>/<horizon>/` contains the recorded protocol, progress, performance and checkpoints every 1,000 updates including initialization. Check `complete` and the matching `scores/<seed>/<arm>/<horizon>/verified` before counting a result. The [collector](summarize.py) writes training, evaluation, onset, paired and repeat CSVs under `results/`. A missing task leaves the comparison incomplete.

For a failed evaluation after completed training, inspect the logs and run `sbatch --array=<index> -c4 --mem=16G --gres=gpu:1 -t 01:00:00 -o "$PWD/logs/rescore-%A_%a.log" core.sh score` from the same root. For a failed training run, preserve the partial output and log, then rerun the affected task from scratch in a fresh destination with the same seed. Use the log from the successful attempt for ADR reconstruction. Recheck the task and rerun the collector after recovery.
