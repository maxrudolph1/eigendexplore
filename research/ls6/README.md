# DeXtreme cube reorientation experiments

We use the simulated Allegro hand to ask how often a diffusion policy needs fresh observations to reorient a cube. The first comparison trains DPPO from random weights. A second line of work initializes the denoiser from human hand motion. Joint-space PPO and EigenDExplore PPO provide the reference policies.

**Current evidence.** The [scratch experiment record](../../docs/experiment_logbook.md#e003) covers two short simulator checks. Both eight-target models completed 983,040 transitions and scored zero successes in 1,024 evaluation episodes each. The eight-condition sweep was staged when the record was written. Check the scheduler and run directories before submitting another copy.

## Which experiment answers which question?

| Study | What varies | Where to start |
| --- | --- | --- |
| Scratch DPPO | How many predicted targets execute before the policy sees a new observation | [Scratch array](scratch.slurm) |
| Human motion pretraining | Denoiser architecture trained on retargeted EgoStand sequences | [Pretraining workflow](../diffusion_bc/README.md) and [E001](../../docs/experiment_logbook.md#e001) |
| Pretrained DPPO | Replan after one target held for one or five ticks, updating the last five denoising transitions | [Short-horizon array](horizons.slurm) |
| Original billion-step study | Train the final 1, 2, 5, 10 or 20 denoising transitions and compare against joint-space and EigenDExplore PPO | [Historical settings and results](../../docs/experiment_logbook.md#e002) |

The original pretrained study executed eight targets at 6 Hz before replanning. That amounts to 40 control ticks. The current [launcher](compare1b.sh) defaults to a single tick for pretrained runs. Use the historical record when interpreting older curves. EigenDExplore changes the exploration noise. Both PPO controls issue one joint target per tick.

## Read the scratch array

A **prediction horizon** is the number of targets generated together. An **execution horizon** is how many of them the simulator receives before another prediction. Scratch U-Net predicts 16 targets and MLP predicts eight. Both condition on the current native policy observation and train all 20 denoising transitions. Each target lasts one 30 Hz control tick.

| U-Net task | MLP task | Executed targets | Time between decisions | Decisions per 16-tick rollout |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 1 | 33 ms | 16 |
| 2 | 3 | 2 | 67 ms | 8 |
| 4 | 5 | 4 | 133 ms | 4 |
| 6 | 7 | 8 | 267 ms | 2 |

Compare rows within one architecture first. Every task uses training seed 101, 2,000 rollouts and 98,304,000 environment transitions. Longer chunks produce fewer decisions and optimizer minibatches. Architecture comparisons also change prediction length. The older human-initialized runs use a pose-history adapter and different training settings. A direct comparison with those runs cannot isolate the effect of pretraining.

### Isolate prediction length

On a stage that includes the new prediction controls, `sbatch --array=8-9 scratch.slurm` selects two additional tasks. Task 8 predicts four U-Net targets and task 9 predicts one MLP target. Compare 8 with 0 and 9 with 1 at the same step count. All four execute one target per decision, with 320 optimizer steps per rollout. The MLP changes size when prediction length changes. No task in the original 0–7 array changes. Keep an already queued stage intact and use a fresh one for these controls.

At execution lengths 1, 2, 4 and 8, the default optimizer takes 320, 160, 80 and 40 steps per rollout respectively. Longer chunks also pad canceled commands after termination. Check the new `info/` fields in the [trainer diagnostics](../../docs/dexterous-dppo.md#train-chunked-dextreme-policies-from-scratch) before attributing a difference to planning.

## Prepare a checkout

From the EigenDExplore root, initialize the pinned [DPPO submodule](../dppo). Both repositories require read access. Historical patches are already reflected in the current source.

```bash
git submodule update --init --recursive research/dppo
git submodule status research/dppo
```

For a new cluster, follow the [DeXtreme installation guide](../../docs/dextreme.md) and [DPPO bundle export](../../docs/dexterous-dppo.md#export-the-fitted-human-priors). Use Isaac Gym Preview 4, the registered Python 3.8 environment and a joint-absolute bundle for **1,024 environments per GPU**. The scratch trainer uses the bundle alone. It does not load the human prior, MANO, demonstrations or BC weights. The [transfer guide](../../docs/cluster-transfer.md) covers private inputs for other studies.

The LS6 scripts assume a private `$WORK/eigendexplore` directory. Its local `env.sh` sets `ED` to that directory and `gym.sh` activates the simulator environment with `torchrun`. Check for `dextreme/installation.json`, `allegro1024/manifest.json` and a W&B-enabled `tracking/bin/python` under that root. Log in to W&B with that environment and check the default entity and project `dppo`. Keep credentials, simulator files and checkpoints outside Git. Adapt the account, partition and local activation scripts for another allocation.

## Stage and submit on LS6

If the prepared `$WORK/eigendexplore/submit-scratch` directory is available and matches the intended revision, use it directly. To stage a fresh snapshot from a clean checkout, run the following from the repository root. The Slurm job reads the staged files at runtime, so leave them unchanged while tasks are queued or running.

```bash
set -eo pipefail
umask 077
stage=$(mktemp -d "$WORK/eigendexplore/submit-scratch.XXXXXXXX")
mkdir -p "$stage/logs" "$stage/source/research/dppo"
cp research/ls6/{*.py,compare1b.sh,score.sh,scratch.slurm} "$stage/"
git -C research/dppo archive HEAD | tar -xf - -C "$stage/source/research/dppo"
git rev-parse HEAD > "$stage/revisions"
git -C research/dppo rev-parse HEAD >> "$stage/revisions"
echo "$stage"
```

For a local code check, run `python research/ls6/check_performance.py` with PyTorch available. In the simulator environment run `PYTHONPATH=research/dppo python research/ls6/check_horizon.py` from the project root. These checks use synthetic inputs. Reserve compute nodes for simulator work.

On the **login node**, use the prepared directory below or substitute the fresh stage path printed above. Confirm the account in the Slurm header before submission.

```bash
cd "$WORK/eigendexplore/submit-scratch"
sbatch scratch.slurm
```

One submission creates eight tasks without an array concurrency cap. Each requests one A100 node for up to 36 hours. A single launcher starts three workers, each bound to a different GPU. Gradients synchronize through NCCL across 3,072 simulator lanes. Only the final evaluation runs on GPU 0 alone. For a single-condition check, use `sbatch --array=0 scratch.slurm` in place of the full submission. This still trains the entire 98,304,000-step budget for task 0.

## Verify and compare results

1. Record the array ID and both revisions. Inspect `logs/dex-scratch-<array>_<task>.{out,err}` in the stage. Each run writes under `$WORK/eigendexplore/horizons-scratch-<array>`. Look for `Verified identical actor and critic on 3 ranks` in the condition log. Check `world_size=3` in `config.json` and execution length in `scratch_model.json`.
2. In W&B, select project `dppo` and group `horizons-scratch-<array>`. Plot against `environment_steps`. Each `performance.jsonl` row covers 983,040 global transitions. Expect 100 rows and a final `checkpoint.pt` at iteration 2,000. If W&B is missing, inspect the condition’s `.wandb.log` and the local performance file before considering a rerun.
3. Compare final success rate, goals per episode and mean return at **98,304,000 transitions** using `evaluation/comparison.csv` or group `horizons-scratch-<array>-eval`. Evaluation uses seed 202 and 1,024 first episodes capped at 480 ticks. Match the PPO checkpoint budget and evaluation protocol. Initial states can differ even with a common seed. See [metric definitions and legacy logging differences](comparison.md).
4. Report the seed, task IDs, elapsed time, completed steps and any failed tasks. Link the aggregate data and a representative plot in the [experiment logbook](../../docs/experiment_logbook.md) when recording results. Keep the short checks separate from full runs. A single seed provides preliminary evidence.
