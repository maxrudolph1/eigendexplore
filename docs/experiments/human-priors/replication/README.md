# Replicating the E021 training advantage on Allegro

**Morning decision, December 30, 2026.** Run a fresh eight-seed comparison under the original [E021](../../../experiment_logbook.md#e021) schedule. Measure the response to the longer [E022](../../../experiment_logbook.md#e022) schedule on the same seeds. The [overnight investigation](../diagnostics/README.md) explains why both a schedule control and identical repeats matter.

## What would count as replication?

The primary endpoint is **training mean poses per episode** over PPO updates 9,801–10,000. For each training run, weight the ten logged 20-update means (`goals_per_episode`) by the number of completed episodes. Count zero-pose episodes once. A window without completed episodes is unavailable. Average the eight training seeds equally. Fix this endpoint before looking at new results.

1. Compare short-schedule Diffusion Posture (DP) against both IID and EigenDExplore. Positive paired means against both reproduce the original ranking. Check the size against the E021 margins of +3.25 and +6.52 mean poses per episode, respectively. Report seed-level differences, descriptive paired 95% t intervals and means omitting each seed in turn. A ranking that depends on one seed is weak evidence.
2. Subtract the short DP − IID margin from the long DP − IID margin within each seed. A consistently negative change supports schedule sensitivity. Report DP and IID changes separately. A similar DP result under both schedules with large differences between identical repeats would favor training variability. The effect includes any downstream response of adaptive domain randomization (ADR).
3. Keep the identical repeats out of both estimates. Each is a second independent launch for one of the original short-schedule conditions. Report its difference from the designated first replicate, even if it scores better. Four repeats per method provide a check on the scale of run-to-run variation.
4. **Fixed-play evaluation is secondary.** Score each final mean actor with exploration off, smoothing 0.1878, fixed play ranges, a 30-pose cap and 1,024 full first episodes per evaluation seed (303, 404, 505). Require zero unfinished episodes. Pool by completed episode count within each policy and compare paired training seeds separately from training. The three evaluation seeds do not increase the number of independent policies.

Even with eight seeds the intervals could remain wide. Using the original five-seed paired standard deviation, a 95% interval for DP − IID here would have a half-width of about 4.1 mean poses per episode. This is a replication and diagnostic study. Avoid early stopping based on which method leads.

## One array, two waves per node

| Condition | DP | IID | EigenDExplore |
|---|---:|---:|---:|
| E021 decay over 20,360 updates | 8 | 8 | 8 |
| E022 decay over 40,691 updates | 8 | 8 | — |
| Additional identical E021 trials | 4 | 4 | — |

The [plan](plan.py) assigns one seed (126–133) per array element, one process per GPU, three GPUs per node. Four nodes run the original trio first and four run the controls first. GPU assignments rotate within and across seeds. Use the first replicate by label, independent of wave order. No checkpoint continues across conditions. These seeds are disjoint from the original studies, the [earlier A40 plan](../decay/README.md) and the earlier A100 range 106–125. Two-update smoke tests on seed 126 only check mechanics and never enter the results.

All 48 trials start from scratch with 3,072 environments, 16 ticks per update, recurrent PPO and the native Allegro ADR configuration. Each stops after 491,520,000 transitions. Use the pinned update-88,000 prior for DP, the original Eigen basis for EigenDExplore and the same gym host and patched rl_games throughout. The explicit `--schedule-updates` flag controls the actor decay independently of the stop. Leave GPU inference settings unchanged from the original studies. Keep the TensorBoard logs and the 1,000-update checkpoints.

The [batch script](run.slurm) requests eight one-node tasks on `gpu-a100` with a 30-hour cap each, at most 240 requested node-hours. Earlier one-process-per-GPU A100 pilots took about 1.82 hours for 2,000 DP updates. Two comparable waves imply roughly 18 hours of training plus startup, checkpoints and scoring. Throughput and queue delay can vary.

## Submission and monitoring

**December 30, 2026.** Slurm accepted array `3726313` at 10:40:30 CST. Task indices 0–7 correspond to seeds 126–133 in order. At 10:55 CST all eight were pending for priority with no scheduled start and no training or evaluation outputs. The [seed 101 diagnostic](../diagnostics/README.md#independent-a100-runs-and-the-overnight-check) runs separately.

Check `squeue -j 3726313` and `scontrol show job 3726313` before taking action. The cluster printed a banner before the numeric ID in `array.id`. Passing the entire receipt to the final queue check can fail after Slurm has accepted the job. Use the numeric ID directly. Do not resubmit this stage.

The private stage contains the frozen checkout, inputs, host setup, plan and preflight record. See the local machine notes for its location. For reference, the one-time login-node submission command was

```bash
cd "$ROOT"
bash submit.sh
```

[submit.sh](submit.sh) checks the plan and preflight record, locks submission and saves the array ID before checking the queue. If it fails, inspect `array.id` and the live queue before retrying. [trial.sh](trial.sh) never overwrites an interrupted training run. It can reuse complete checkpoints for scoring. Each task writes separate logs and exit statuses. No tracking upload is started. To read progress and verified results from the stage, run

```bash
source ./env.sh
python -B report.py "$OUTPUT"
```

The [checks](check.py) validate the training protocol, reporting cadence, nonfinite values, first likelihood-ratio check, fallback rate, checkpoint frames and optimizer rates. The six initial actors, normalizers and critics within each seed must match except for Eigen parameters. The [report](report.py) prints progress before completion and gates full-cohort estimates on matched, verified trials. Keep incomplete trials visible. Inspect changes to ADR in the training log via `grep -m1 -B1 '^Changing .*Queue length' "$LOG"`.

**December 30 preflight.** All 48 native commands passed the dry run. A shell test with stand-ins for GPU commands checked all eight task indices, wave ordering, output paths and 144 evaluation destinations. On one allocated A100, all three short-schedule methods passed two real updates and the common initialization checks at seed 126. A separate fixed-play test completed 1,024 first episodes with evaluation seed 303 on the independent seed 111 DP checkpoint from update 9,000. The training score reader reproduced all 30 independent runs’ update-9,000 windows. The new three-GPU array has yet to run.

## Rebuilding on a compatible installation

Use fresh shared study and output directories. Copy this directory's scripts into the study root. Export the training sources from `c81b837` and the DPPO model from `fb6c91f`, with their individual full commit IDs in `revision.txt` at the corresponding roots. Follow the [Allegro handoff](../../../../research/human_priors/HANDOFF.md) for the four frozen prior files and training templates. Use the 1,024-environment Allegro joint-absolute bundle for fixed play. The original A40 run archives are unnecessary.

A private `env.sh` activates the pinned DeXtreme Python, sets `PYTHONPATH` for the frozen source, DPPO and standalone package, and exports absolute paths for the study root (`ROOT`), checkout (`CODE`), host checkout (`HOST`), extension cache (`PRIOR_EXT`), frozen inputs (`PRIORS`), training templates (`PLAN`), scoring bundle (`PLAY_BUNDLE`) and results (`OUTPUT`). Create `logs`, `$OUTPUT/core` and `$OUTPUT/play`. Prepare the plan in the study root and check native training commands without entering the simulator.

```bash
source ./env.sh
python -B plan.py > plan.tsv
CUDA_VISIBLE_DEVICES="" python -B verify_plan.py
```

The [dry run](verify_plan.py) intercepts each native exec, checks identities, schedule, paths, GPU selection and within-seed command equivalence. Run two real updates for each short-schedule arm in separate smoke directories and a full fixed-play batch on a trusted trained checkpoint. Use `check.training(..., stop=2)`, `check.compare_start(...)` and `check.play_batch(...)` before recording the results in `preflight.passed`. The single-GPU preflight does not test scheduling or concurrent execution on a full three-GPU node.
