# Agent logbook

This log records substantive work on the benchmark and related research. Timestamps use local time with an explicit UTC offset. Paths under `research/` identify local research files.

## Table of contents

- [A034 — Diagnose saturation and two-action execution in scratch DPPO](#a034)
- [A033 — Monitor scratch MLP training through final DeXtreme evaluation](#a033)
- [A032 — Test scratch MLP actor learning rates in two interactive allocations](#a032)
- [A031 — Separate prediction length from the scratch execution sweep](#a031)
- [A030 — Record scratch DPPO validation and sweep design](#a030)
- [A029 — Stage the 30 Hz DeXtreme scratch execution comparison](#a029)
- [A028 — Match DPPO replanning to the DeXtreme control clock](#a028)
- [A027 — Align DeXtreme training performance and logging intervals](#a027)
- [A026 — Score PPO and DPPO checkpoints with the same DeXtreme metrics](#a026)
- [A025 — Start both DeXtreme PPO controls in interactive allocations](#a025)
- [A024 — Record the EgoStand and DeXtreme experiment snapshot](#a024)
- [A023 — Stream the DeXtreme array to W&B](#a023)
- [A022 — Stage the billion-step DeXtreme comparison](#a022)
- [A021 — Verify real DeXtreme fine-tuning on three A100s](#a021)
- [A020 — Integrate 6 Hz DPPO and prepare a DeXtreme pilot](#a020)
- [A019 — Train three 6 Hz human-data policies and synchronize the DPPO checkout](#a019)
- [A018 — Reconcile the 408-recording EgoStand preparation with the incoming study](#a018)
- [A017 — Prepare a private research handoff and publish upstream notices](#a017)
- [A016 — Pin DPPO as a research submodule](#a016)
- [A015 — Align DeXtreme BC prediction and execution with DPPO Transport](#a015)
- [A014 — Replace the DeXtreme jobs with synchronized DPPO and larger batches](#a014)
- [A013 — Diagnose DeXtreme DPPO throughput and unsynchronized updates](#a013)
- [A012 — Open task to reconcile demonstration and control frequencies](#a012)
- [A011 — Replace the interrupted DeXtreme sweep and resume 6 Hz fitting](#a011)
- [A010 — Adopt the upstream 6 Hz pipeline and training-only PCA](#a010)
- [A009 — Check upstream retargeting on cached MANO fits](#a009)
- [A008 — Review upstream Allegro retargeting](#a008)
- [A007 — Resume both diffusion policies to 100,000 steps](#a007)
- [A006 — Compare full EgoStand diffusion BC runs](#a006)
- [A005 — Set up repository documentation conventions](#a005)
- [A004 — Train joint-pose diffusion BC with DPPO backbones](#a004)
- [A003 — Launch full EgoStand retargeting](#a003)
- [A002 — Fit and validate the first Allegro trajectories](#a002)
- [A001 — Start the EgoSuite-to-Allegro workflow](#a001)

<a id="a034"></a>

## A034 — 2026-12-13 19:08:13 -0600 — Diagnose saturation and two-action execution in scratch DPPO

Direct prediction restored command variation after [A033](#a033), but the best observed DPPO success count was four in 5,120 episodes versus 27 for vanilla PPO and 19 for EigenDExplore. See [E004](experiment_logbook.md#e004) for the completed comparison.

Completed 12 short checks and seven 98,304,000-step scratch MLP runs in private copies on two interactive nodes, with three A100s per full run. Verified all 19 training histories and regular evaluation success rates against W&B. The [comparison and diagnostic plots](dextreme-horizons/README.md) include the earlier control checkpoints, the five additional evaluation seeds and the [W&B links](dextreme-horizons/verified.csv). Reproduce the figure with `cd docs/dextreme-horizons && python figure.py`.

With two predictions, executing both produced 72.5% of command variance from even–odd differences. Replanning every tick gave 3.9%. Averaging the pair at evaluation reduced variability with similar mean return. Successes were sparse and training used one seed. See DPPO A030 for the loss check. Array 3675198 and its staged sources were untouched.

<a id="a033"></a>

## A033 — 2026-12-13 14:03:13 -0600 — Monitor scratch MLP training through final DeXtreme evaluation

Both [A032](#a032) runs finished 98,304,000 transitions and scored zero successes in 1,024 evaluation episodes per policy, with effectively constant commands on a separate initial-state probe.

Verified the 100 W&B training rows per run against local performance windows and the final evaluation histories at seed 202. Mean evaluation returns were 14.38 for [0.0001](https://forge.coreweave.com/wandb/maxrudolph/dppo/runs/horizons-mlp.xRLfcVJk-mlp-p1-e1-lr1e-4-101-eval) and 12.50 for [0.001](https://forge.coreweave.com/wandb/maxrudolph/dppo/runs/horizons-mlp.xRLfcVJk-mlp-p1-e1-lr1e-3-101-eval). The matched joint-space and EigenDExplore PPO scores were 10 and 9 successes with returns of 27.75 and 18.02 respectively.

On 1,024 saved initial observations, all final joint targets had absolute normalized magnitude at least 0.99. Each policy returned its own fixed command even after permuting observations or changing the sampling seed. Higher-rate saturation was visible at 19.66M steps and the lower-rate policy was nearly saturated at 39.32M. The actor parameters changed between checkpoints. These tests identify a failure mode on the probe set and cannot establish its sole cause. The private run directory holds matched-training.csv, matched-evaluation.csv, inspect_policy.py, sensitivity.log and five snapshots per run. Array 3675198 remained pending and unchanged.

<a id="a032"></a>

## A032 — 2026-12-13 12:18:36 -0600 — Test scratch MLP actor learning rates in two interactive allocations

Started two independent three-A100 MLP runs after [A031](#a031) to test whether larger updates improve reorientation, leaving the [E003](experiment_logbook.md#e003) queue and stage unchanged.

The actual EigenDExplore actor includes a 1,024-unit LSTM before two 512-unit MLP layers. The scratch diffusion MLP is feedforward. Both interactive runs predict and execute one target per tick, use seed 101 and train all 20 denoising steps. A private copy of the trainer accepts an actor learning rate. The 0.001 setting had the highest mean reward in eight single-GPU rollouts at each of 0.0003, 0.001 and 0.003. Compare it against 0.0001 with the same 0.001 critic rate.

**In progress.** At 1,966,080 matched transitions, completed episodes contained 19 goals at 0.001 and six at 0.0001. In the second window the higher rate had a lower mean step reward (0.047 vs 0.104) and larger approximate KL (0.00050 vs 0.00013). Shorter episodes and sparse successes limit this comparison. No change to defaults. Each run targets 98,304,000 steps and the [shared evaluation protocol](../research/ls6/comparison.md). The private run directory contains the staged source, patches, launch commands, paired CSVs and checkpoint capture. See W&B project dppo, group `horizons-mlp.xRLfcVJk`.

<a id="a031"></a>

## A031 — 2026-12-13 12:08:11 -0600 — Separate prediction length from the scratch execution sweep

Tested the [scratch study](experiment_logbook.md#e003) on two interactive nodes and staged two supplemental prediction controls without modifying queued array 3675198.

Ran four 16-tick rollouts per single-GPU check, with 1,024 lanes. MLP predicted 1 or 8 targets and U-Net predicted 4 or 16, executing one each time. Both also executed eight at the original prediction length. Between 5.1% and 6.3% of targets in the eight-target probes were canceled after termination. The default 1,024-row minibatch gives 320 optimizer steps per rollout at execution length one and 40 at eight. Matched-count MLP probes at execution lengths 2, 4 and 8 used 512, 256 and 128 rows. At length eight the median last-minibatch approximate KL increased from 5.3e-8 to 2.5e-7. This is a short optimizer diagnostic with different minibatch noise.

Both short-prediction controls completed two synchronized three-rank rollouts (98,304 transitions per condition). At seed 202 the MLP succeeded in one of 1,024 evaluation episodes and the U-Net in zero. These are pipeline checks only. Verified all ten launch commands, action ordering, cancellation masks, gradients and simulator counts. The two additional tasks were tested in a separate stage. No submission, cancellation or changes to the original stage.

<a id="a030"></a>

## A030 — 2026-12-13 10:30:56 -0600 — Record scratch DPPO validation and sweep design

Recorded [the scratch comparison](experiment_logbook.md#e003) from saved simulator metrics, performance windows and evaluation JSON for [A029](#a029).

Verified three synchronized ranks, 1,024 environments per rank and offline W&B logging. The two eight-target checkpoints each scored zero successes. The other execution lengths have synthetic coverage. Added a [collaborator guide](../research/ls6/README.md) covering the comparison, staging, submission and matched evaluation. No new training was launched while documenting the checks.

<a id="a029"></a>

## A029 — 2026-12-13 10:23:07 -0600 — Stage the 30 Hz DeXtreme scratch execution comparison

Following [A028](#a028), prioritized scratch training over pretrained execution experiments. The [eight-task array](../research/ls6/scratch.slurm) crosses U-Net and MLP with 1, 2, 4 and 8 executed targets. Each target lasts one control tick. All 20 denoising transitions train from random weights. Seed 101, 3,072 lanes on three GPUs, 16 ticks per rollout, 100 performance windows and 98,304,000 transitions per condition. [Comparison notes](../research/ls6/comparison.md) explain the observation and trainable depth differences from the EgoStand runs.

Verified the staged commands and synthetic updates for all eight cases. Both eight-target runs completed 983,040 real simulator transitions with synchronized ranks and offline W&B checks. A shorter one-target MLP debug run ended at the incomplete logging window guard after two updates. The full-window checks satisfied that guard. No batch job submitted. The separate pretrained stage remains unchanged.

<a id="a028"></a>

## A028 — 2026-12-13 10:05:46 -0600 — Match DPPO replanning to the DeXtreme control clock

Following [A027](#a027), changed the [launcher](../research/ls6/compare1b.sh) to execute one predicted target per decision. The default replans every tick instead of every 40 ticks. A five-tick hold preserves the 6 Hz demonstration cadence. The two schedules use 16 and four decisions per rollout respectively. Both report the same performance metrics every 983,040 transitions. Tracking and scoring read each run’s saved timing.

Staged a separate [four-task pilot](../research/ls6/horizons.slurm) for both pretrained architectures and rates at seed 101 and depth five. The 98,304,000-step budget matches the first regular PPO evaluation. No submission or changes to the running billion-step sweep. Verified all four schedules on three A100s. The 30 Hz MLP and 6 Hz U-Net completed one logging window, offline W&B checks and 1,024-lane evaluations. Both scored zero successes at this early checkpoint. See [comparison details](../research/ls6/comparison.md).

<a id="a027"></a>

## A027 — 2026-12-12 18:20:30 -0600 — Align DeXtreme training performance and logging intervals

Added a shared [training recorder](../research/ls6/performance.py) to the [A022](#a022) launcher for future PPO and DPPO runs.

The [training protocol](../research/ls6/comparison.md#training-performance) uses 983,040 transitions per point, counting every completed episode in each window. Native optimization diagnostics remain separate. The initial check exposed an extra tick during ADR reset and duplicated terminal goal counts. The [wrapper](../research/ls6/train_measured.py) excludes setup steps and both algorithms count native reach bonuses. See [DPPO A025](../research/dppo/docs/agent_logbook.md#a025). Existing histories retain their original sampling windows. Use the [A026](#a026) scores for legacy comparisons.

Verified the single-process and distributed fixtures, two 983,040-step windows each from IID PPO, EigenDExplore PPO and DPPO with offline W&B replay, and a two-rank DPPO rollout with 12,710 completions and nine goals. Checked the launch commands for all twelve conditions without submitting new training jobs. The shared staged launcher applies to subsequent starts, including the queued diffusion conditions.

<a id="a026"></a>

## A026 — 2026-12-12 17:48:51 -0600 — Score PPO and DPPO checkpoints with the same DeXtreme metrics

Added a [common evaluation protocol](../research/ls6/comparison.md) for the [A022](#a022) diffusion policies and the [A025](#a025) PPO controls.

**Audit**. Both PPO launches match the staged DPPO DeXtreme task, reward and termination settings. The training logs use different episode windows and the DPPO histories lack most reward components. The original runs are unchanged. Compare frozen policies in the [dppo project](https://forge.coreweave.com/wandb/maxrudolph/dppo) under group `dex1b-3673609-eval`. The local report separates matched checkpoint scores from 983,040-step training blocks.

**Checks**. Verified both recurrent PPO mean policies against their native networks at epoch 500. Checked that all eight reward components sum to each lane's return and that goal counts agree with the native bonus. The first shared budget expected across all twelve methods is 294,912,000 steps. Earlier DPPO checkpoint files were replaced during training. GPU physics can vary slightly even with the same seed. These checks cover one training seed.

<a id="a025"></a>

## A025 — 2026-12-12 17:26:16 -0600 — Start both DeXtreme PPO controls in interactive allocations

Started the [A022](#a022) controls on separate interactive nodes with the [A023](#a023) W&B tracker.

[EigenDExplore PPO](https://forge.coreweave.com/wandb/maxrudolph/dppo/runs/dex1b-3673609-eigendexplore-101) runs in step `3673151.1` and [IID PPO](https://forge.coreweave.com/wandb/maxrudolph/dppo/runs/dex1b-3673609-joint_absolute-101) in `3673069.0`. Both passed the first epoch using one GPU each, 3,072 environments, seed 101 and a 20,360-epoch budget. The [launcher](../research/ls6/compare1b.sh) records each interactive assignment in the output directory. Verified that array index 10 skips both assigned methods in a dry run. If an interactive job stops early, review its output and marker before retrying.

<a id="a024"></a>

## A024 — 2026-12-12 17:09:42 -0600 — Record the EgoStand and DeXtreme experiment snapshot

Recorded the completed [pretraining comparison](experiment_logbook.md#e001) and [partial RL sweep](experiment_logbook.md#e002) from checkpoint evaluations, Slurm status and simulator metrics.

Verified contiguous step counts and used the same ten updates for all six active conditions. Saved aggregate learning curves and the [trainer patch](../research/ls6/compare1b-dppo.patch) from the staged run. Four DPPO conditions and both PPO baselines remained queued. See [A023](#a023) for the live histories.

<a id="a023"></a>

## A023 — 2026-12-12 17:02:29 -0600 — Stream the DeXtreme array to W&B

Connected the six running [A022](#a022) conditions to the [dppo project](https://forge.coreweave.com/wandb/maxrudolph/dppo) under group `dex1b-3673609` without restarting training.

The [tracker](../research/ls6/track_1b.py) replays DPPO metrics from iteration one and follows new rows. Compared the six remote histories against the local simulator steps and rewards. The [launcher](../research/ls6/compare1b.sh) starts one logger per condition for the five pending array tasks. Offline checks on both PPO controls verified three epochs each, including the central critic's different frame counter. The sweep has no launcher concurrency limit.

<a id="a022"></a>

## A022 — 2026-12-12 15:32:22 -0600 — Stage the billion-step DeXtreme comparison

Stopped the local 100M comparison after one U-Net update at depth five. Staged the [Slurm array](../research/ls6/compare1b.slurm) and [launcher](../research/ls6/compare1b.sh) for login-node submission. No batch jobs were submitted here.

The ten seed-101 DPPO runs pair the 6 Hz U-Net and MLP with the final 1, 2, 5, 10 or 20 denoising transitions. Each runs 1,018 updates on three GPUs. The eleventh task runs IID and EigenDExplore PPO from scratch on separate GPUs for 20,360 epochs each. All twelve budgets equal 1,000,734,720 simulator steps. The launch dry run checked all twelve configurations. Both [PPO checks](../research/ls6/check_ppo.sh) saved three-epoch checkpoints. See local DPPO log entry A024 for the single-step fix.

<a id="a021"></a>

## A021 — 2026-12-12 15:15:33 -0600 — Verify real DeXtreme fine-tuning on three A100s

Installed and registered Isaac Gym Preview 4 and verified the [A020](#a020) U-Net pilot in the real DeXtreme ADR cube simulator.

**Checks**. Ran [verify.sh](../research/ls6/verify.sh) with the 71,000-step EMA checkpoint, seed 101, five trainable denoising steps and 1,024 environments per GPU. The two short updates completed 491,520 simulator ticks. A separate check used the [pilot configuration](../research/ls6/finetune.slurm) with eight rollout decisions and one iteration, recording 983,040 ticks in 31.44 training seconds. Both runs reported matching actor and critic weights on three ranks. Actor and critic tensors were finite, and all 200 shared pretrained actor tensors changed. The optional FBX importer was unavailable. The URDF task ran without reported PhysX capacity errors.

**Scope**. Both checks started from the same BC checkpoint. Logs and checkpoints are preserved on private storage. See local DPPO log entry A023. No batch job was submitted. These checks establish execution and parameter updates only.

<a id="a020"></a>

## A020 — 2026-12-12 15:05:00 -0600 — Integrate 6 Hz DPPO and prepare a DeXtreme pilot

Applied the [6 Hz changes](../research/ls6/6hz.patch) from [A019](#a019) to the active DPPO worktree at 14b0cf7 and verified the training path with synthetic observations.

**Checks**. All three selected BC models completed two mock updates on CUDA. The U-Net also passed a three-process CPU gradient synchronization check. Checkpoints had finite actor and critic parameters, with changed actor weights. See local DPPO log entry A022 for reproduction.

**Pilot**. The [simulator check](../research/ls6/verify.sh) and [batch script](../research/ls6/finetune.slurm) use three A100s, 1,024 environments per rank, seed 101 and the final five denoising steps. Each decision executes eight targets at five ticks each. The U-Net predicts 16 positions using the eight-target pretrained weights as in [A015](#a015). The ten-iteration pilot targets 9,830,400 simulator ticks. Isaac Gym Preview 4 is missing. No simulator training or submission took place. The larger noise comparison remains separate.

<a id="a019"></a>

## A019 — 2026-12-12 13:29:13 -0600 — Train three 6 Hz human-data policies and synchronize the DPPO checkout

Three policies completed 100,000 updates each on the 408 recordings in [A018](#a018), and the two U-Nets had similar validation errors above the hold-last baseline.

**Training**. Used EigenDExplore 1bc9a83 and DPPO b97707b with the [BC training commands](../research/diffusion_bc/README.md#run-training), separate output directories and `--device cuda --seed 42 --steps 100000 --batch 64 --eval-every 1000 --eval-count 256`. The U-Net and MLP used four previous targets. A second U-Net used `--previous 0`. It could form 511,474 training windows versus 510,527 for the other models. Each run retained its last checkpoint and the checkpoint selected by lowest trajectory MAE on its fixed 256-window sample.

**Validation**. Evaluated EMA samples on the same 66,562 validation windows, using the four-previous-target loader for all three and omitting the command input for the pose-only network. Each batch used seed 70000 plus its starting index, with up to 1,024 windows per batch. These are one-sample eight-target trajectory errors in radians on validation data also used for checkpoint selection.

| Policy | Selected step | Selected MAE | Final MAE |
| --- | ---: | ---: | ---: |
| U-Net with previous targets | 71,000 | 0.20078 | 0.20017 |
| Pose-only U-Net | 82,000 | 0.20106 | 0.20125 |
| MLP with previous targets | 97,000 | 0.22155 | 0.22190 |
| Hold last pose | | 0.16802 | 0.16802 |

**Handoff**. All six checkpoints produced finite predictions within the joint limits. Adding a zero-initialized task encoder preserved predictions. Each selected checkpoint passed a gradient check for the backbone and task encoder. The private run directory contains the comparison, plots, checkpoints and a 24-frame visualization.

**Source sync**. Fast-forwarded to d7500be and initialized [the DPPO submodule](../research/dppo) at 14b0cf7 as in [A016](#a016). Kept the original training sources for resume. The [incoming adapter](../research/dppo/env/egostand_bc.py) expects 10 Hz. A separate local patch passed 6 Hz checkpoint loading, history indexing and forward checks for all three networks with five 30 Hz ticks per target. The pin remains unchanged. Archived the earlier independent trainer prototype outside the checkout. No RL jobs were submitted. The full simulator integration and comparisons remain open.

<a id="a018"></a>

## A018 — 2026-12-12 13:24:35 -0600 — Reconcile the 408-recording EgoStand preparation with the incoming study

The local run completed the 408-recording [A010](#a010) pipeline independently of the larger 1,960-recording study in [A017](#a017).

The two local setup notes originally used IDs already assigned upstream. This entry consolidates those notes from the saved pre-sync log on December 12, preserving the published IDs.

### 12:17:48 -0600 — Landmark preparation

Prepared all 408 EgoStand recordings through the landmark stage of [A010](#a010) and checked CUDA training for both diffusion backbones.

**Inputs and checks**. Used the EgoDemo revision from [A001](#a001), the EgoStand LeRobot data Parquets and each episode's bad-frame JSON. All 1,468,564 source rows matched the per-recording quality counts. The [6 Hz converter](../scripts/egostand.py) with seed 42 produced 347 training and 61 validation episodes. Both hands together contributed 522,259 training and 68,376 validation frames in 1,206 contiguous segments. All landmark coordinates and times were finite, and ticks and source times increased strictly within each hand. A private archive preserves the inputs, landmarks, audit and split.

**Environment check**. Python 3.12.13, torch 2.8.0+cu128 and DPPO b97707b ran on A100. Both CPU examples passed. In an isolated check on the three UUIDs in A010, fixed wrist rotations and left-hand reflection supplied approximate keypoints without fitting MANO. The 4,000-step Allegro solver processed 214 frames in both eager and compiled CUDA modes. The comparison rendered 24 frames. Training-only PCA and both models ran with 86 training and 56 validation windows. Each model saved checkpoints with `--device cuda --steps 1 --batch 4 --eval-count 4`. These outputs are for software validation only.

**Remaining work**. The licensed MANO files from [A002](#a002) were unavailable. Resume the [shared dataset workflow](../research/diffusion_bc/README.md#build-the-shared-6-hz-dataset) at MANO fitting before full retargeting, training-only PCA and policy training. Machine-specific commands are in the local setup notes.

### 12:35:26 -0600 — Full retargeting

Completed the staged dataset using the supplied MANO 1.2 models and verified both diffusion backbones on the resulting joint trajectories.

**Processing**. Follow the [6 Hz workflow](../research/diffusion_bc/README.md#build-the-shared-6-hz-dataset) with the [A010](#a010) settings. Three A100s processed 84 upstream MANO packs at 350 iterations and nine balanced Allegro packs at 4,000 compiled optimizer steps. All 408 recordings matched the 1,206 expected segments and 590,635 hand frames. Frame-weighted MANO error was approximately 0.30 mm from rounded episode means. Batch mean weighted Allegro landmark errors ranged from 12.0 to 13.0 mm. The private processed archive contains all 408 files at each stage and the split, basis and logs.

**Validation**. The loader checked joint limits and timing. Training-only PCA on 522,259 frames reached 90.59% variance at rank nine. Held-out posture reconstruction RMSE on 68,376 frames was 0.09688 rad at rank nine and below 1e-6 rad at full rank. The rank-nine basis loaded for both hands on CUDA. With four history poses, four previous targets and eight future poses, the loader yielded 510,527 training and 66,562 validation windows. Both [training commands](../research/diffusion_bc/README.md#run-training) completed with separate test outputs and `--device cuda --steps 1 --batch 4 --eval-count 4`. Full training and forecast comparisons remain open.

<a id="a017"></a>

## A017 — 2026-12-12 13:19:55 -0600 — Prepare a private research handoff and publish upstream notices

Prepared separate private archives for DeXtreme and the ongoing 6 Hz study, with [cluster instructions](cluster-transfer.md) and [third-party notices](../third_party/README.md) alongside the [A016](#a016) DPPO pin.

**Snapshot**. Local directory `cluster-handoff-20261212` contains `rl.tar`, `retarget-6hz.tar` and `SHA256SUMS`. The synchronized baseline checkpoint at iteration 50 represents 419,430,400 environment steps. The export includes its actor weights, both original BC checkpoints and the three- and 65,536-environment bundles. The 6 Hz archive includes 1,960 landmark archives, 1,960 keypoint archives and 1,326 completed joint archives for the seed-42 split. Inputs and licenses requiring controlled access stay outside Git. No jobs moved or cancelled.

**Checks**. Both archives passed `sha256sum -c SHA256SUMS` and all archived NPZ files passed ZIP integrity checks. Both BC checkpoints completed a mock update with three environments and two decisions. The baseline actor did not fit the synthetic observation width. The [real host smoke command](cluster-transfer.md#verify-the-new-gpu-host) completed two updates with that actor on an A40. Full-state DPPO resume, multi-node training and the destination machine remain unverified. Review asset-specific permissions before transfer.

<a id="a016"></a>

## A016 — 2026-12-12 13:14:35 -0600 — Pin DPPO as a research submodule

The [BC tools](../research/diffusion_bc/README.md#run-training) now default to the [A015](#a015) DPPO revision `14b0cf7` at `research/dppo`, with an explicit `--dppo` override for separate checkouts.

**Setup**. Run `git submodule update --init --recursive research/dppo` from the [repository root](../README.md#diffusion-policy-research). The relative URL resolves against the parent remote. Existing jobs retain their source snapshots. Training resume requires the original source hashes and revision, so keep the original checkout for older runs.

**Checks**. A clean checkout of the staged tree fetched the exact commit from GitHub. Both CPU examples passed. On the three-episode [A010](#a010) manifest, run each training command with `--steps 1 --batch 4 --eval-count 4` in a fresh directory. Both recorded the pinned revision. Default-path prediction returned finite arrays of shape (1, 8, 16) for both new checkpoints and both original 10 Hz checkpoints. The visualization CLI accepted the optional path. From the submodule, `python -m script.train_dexterous --task dextreme --installation "$install" --bundle "$eval_bundle" --basis joint --bc-checkpoint "$unet" --bc-source "$repo/research/diffusion_bc" --ft-denoising-steps 5 --rollout-steps 2 --iterations 2 --output "$fresh"` completed on an A40 using the original 10 Hz U-Net and three environments. The local verification directory is `submodule-check-20261212-131311`.

<a id="a015"></a>

## A015 — 2026-12-12 12:00:37 -0600 — Align DeXtreme BC prediction and execution with DPPO Transport

The DeXtreme BC sweep now uses DPPO Transport horizons, predicting and executing eight MLP targets or predicting 16 U-Net targets and executing the first eight.

**Timing and resets**. Each 10 Hz target spans three 30 Hz control ticks. The collector replans after 24 ticks (0.8 s), sums rewards through the first terminal or timeout and masks unused targets in the likelihood. Reset lanes receive zero normalized commands until the next decision. Metrics include these simulator ticks. The U-Net reuses the eight-target temporal convolution weights at length 16. It has no 16-target pretraining result. The adapter records both horizons in `bc_model.json`.

**Status**. Replaced all eight pending tasks of array 148498 with array 148508. Each task retains 65,536 environments, seed 101 and the 24-hour training budget. Eight decisions per rollout limit memory for the longer chains. The synchronized scratch run 148497 and separate 6 Hz pipeline are unchanged.

**Checks**. In local artifact directory `dppo-chunks-20261212`, `test.py` checks command order, duration and mixed resets, and `mask.py` checks likelihood masking and gradients. All eight mock combinations completed two iterations. The simulator checks `sim-u` (FT20) and `sim-m` (FT5) used 4,096 environments with `--rollout-steps 2 --iterations 2`, each recording 16,384 decisions and 393,216 ticks. The `cap-u.log` FT20 probe completed one 65,536-environment rollout and ten optimizer updates with 2,155 MiB free after collection. No long-run stability or learning conclusion yet. The launch used `bash production/submit.sh` followed by `scontrol release 148508`. Reproduction requires a fresh output directory and logging IDs.

The [DPPO implementation](https://github.com/maxrudolph1/dppo/commit/14b0cf7295751e7fa3db206c53b71d336d63b92c) addresses [A012](#a012) for the 10 Hz checkpoints in [A014](#a014). Deployment of future 6 Hz checkpoints remains open.

<a id="a014"></a>

## A014 — 2026-12-12 11:45:30 -0600 — Replace the DeXtreme jobs with synchronized DPPO and larger batches

The DPPO checkout now addresses the [A013](#a013) gradient synchronization and redundant inference findings while leaving [A012](#a012) action timing open.

Both ranks in CPU tests matched after each of six updates. The original and optimized samplers produced identical chains on all eight CPU test cases. The collector executes the first of eight targets at each control tick. The standard DPPO trainer uses task-specific action counts. Neither the 6 Hz pipeline nor the four-GPU job was changed. DPPO agent log A020 records the implementation and checks.

**Replacement jobs**. Preserved the old checkpoints and metrics, cancelled job 145867 and array 148452, and started fresh from seed 101. Baseline 148497 verified identical actor and critic parameters across all eight ranks after the first optimizer step. The first iteration recorded 8,388,608 steps in 141.42 seconds (59,318 aggregate steps per second, including first-iteration startup). Sweep 148498 has eight tasks (MLP and U-Net, 5/10/15/20 trainable steps) pending on priority. Each GPU uses 65,536 environments, the largest tested power of two. The baseline has 524,288 total environments and a 258,000-second training budget within the three-day allocation. The sweep retains 86,400 seconds of training per task with an hour of scheduling overhead reserved for startup and shutdown.

**Evidence and reproduction**. In local artifact directory `dppo-performance-20261212`, `m64/metrics.jsonl` records 1,048,576 steps in 130.86 seconds on one A40 at FT20. The FT20 U-Net probe in `u64.log` completed a 16-tick rollout and ten Adam updates, with 13,345 MiB free after rollout. This does not establish an exact memory ceiling or sustained throughput. For reproduction use the frozen source and inputs under `production/` with a fresh output directory and distinct logging IDs. The original launch commands were `bash submit.sh baseline` and `bash submit.sh sweep`, followed by `scontrol release` on each returned ID after validation.

<a id="a013"></a>

## A013 — 2026-12-12 11:07:29 -0600 — Diagnose DeXtreme DPPO throughput and unsynchronized updates

The [A011](#a011) sweep repeats diffusion inference every control step, and the separate eight-GPU job aggregates metrics across independently trained policies.

**Observed**. Around 11:06 local time, array 148452 tasks 0 and 1 averaged 341 and 1,136 environment steps/s (U-Net and MLP, five fine-tuned steps), compared with 335 and 1,092 before interruption. Job 145867 averaged 18,619 aggregate steps/s, 2,327 per rank. Reproduce from each run with `tail -1 train/metrics.jsonl | jq '.environment_steps / .elapsed_seconds'`. An 18-second sample with `nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv -l 1` averaged 32%, 24% and 36% GPU utilization respectively. No stage timings are available.

**Sweep**. In the frozen DPPO source, `env/egostand_bc.py` samples history every third tick, but `env/dexterous_dppo.py:collect` executes only the first of eight predictions before replanning (see [A012](#a012)). Each 128-environment batch requires 20 sequential denoising steps. In `model/diffusion/diffusion_vpg.py:p_mean_var` five steps also run the fine-tuned actor and overwrite the base output. Log probabilities repeat actor work. Both trainers construct discounts in a Python loop over CUDA indices in `model/diffusion/diffusion_ppo.py:loss` despite gamma 1. This processes 10,240 scalars per sweep iteration and 65,536 per rank per eight-GPU iteration. Profile before attributing exact costs.

**Correctness**. In the frozen `joint-72h-gpu-series-20261209/source/env/dexterous_dppo.py`, lines 231–237 define gradient averaging but training proceeds from backward through clipping to optimizer step without calling it. Each rank has its own seed. Statistics are reduced, only rank zero saves, and its policy sees one eighth of reported transitions. Treat the eight-GPU curve as pooled results. Verify matching weights across ranks after an update before using a future run as shared-policy evidence. No jobs or training settings changed.

<a id="a012"></a>

## A012 — 2026-12-12 10:26:20 -0600 — Open task to reconcile demonstration and control frequencies

Before comparing the [A011](#a011) diffusion policies, verify how the rollout code maps demonstration time to DeXtreme’s 30 Hz control loop.

The current sweep uses 10 Hz checkpoints and the new pipeline uses 6 Hz demonstrations. One demonstration interval corresponds to three or five control ticks, respectively. Eight future targets cover 0.80 s or 1.33 s. EigenDExplore uses 6 Hz samples to fit a posture basis, which does not prescribe action timing.

**Open** — Trace observation history, previous targets, action execution and replanning against simulator timestamps. Decide how to preserve the intended timing and verify it on a recorded rollout. Document the effective horizons in seconds for each comparison. No timing or run settings changed.

<a id="a011"></a>

## A011 — 2026-12-12 09:50:02 -0600 — Replace the interrupted DeXtreme sweep and resume 6 Hz fitting

Replaced the two-node sweep allocation with one GPU per task and resumed the [A010](#a010) workflow on the expanded 1,960-episode dataset.

**Sweep**. Array 146345 had three interrupted runs with about seven hours each and five unstarted tasks. Preserved all outputs and cancelled the pending retries. The frozen DPPO trainer at `b97707b` has no resume flag. Array 148452 starts fresh from the original BC checkpoints with separate W&B IDs ending in `-r20261212`. It pairs U-Net and MLP with 5, 10, 15 or 20 fine-tuned steps out of 20, seed 101, 128 environments and 86,400 training seconds. Slurm confirmed eight pending tasks with one node each. To reproduce in a fresh copy of `dextreme-dppo-10k/denoising-sweep-24h-restart-20261212` with unique logging IDs, use `sbatch --no-requeue -N1 -n1 -c2 --mem=8G --gres=gpu:1 --exclude="$incompatible_nodes" --array=0-7 -t 1-00:30:00 "$out/sweep.sbatch" "$dataset" "$out"`. Exclude hosts incompatible with PySDF.

**6 Hz**. All landmark paths matched the seed-42 split at dataset revision `4080bd9`. In the local `egodemo-4080bd9-6hz` directory, `bash restart-20261212.sh` under GPU allocation 147754 reused 1,212 completed MANO archives. The count reached 1,218 after restart. The wrapper runs `mano.sh` then `launch.sh`. Allegro retargeting, training-only PCA, both 10,000-step policies and reporting remain downstream. Check `logs/mano.log` and `logs/pipeline.log` for progress.

<a id="a010"></a>

## A010 — 2026-12-11 14:20:19 -0600 — Adopt the upstream 6 Hz pipeline and training-only PCA

Merged upstream `a89b5f9` and connected fresh EgoStand MANO fits and Allegro trajectories to both diffusion backbones and a shared posture PCA baseline.

**Workflow**. Follow the [reproduction commands](../research/diffusion_bc/README.md#build-the-shared-6-hz-dataset). The adapter supplies extracted Parquet and quality files to the upstream reader. It preserves source times and 6 Hz ticks. Both sides stay in one UUID partition. The loader validates joint limits and segment lengths before making windows. The upstream fitter receives the training directory only. The previous local solver and its launch scripts were archived outside the checkout. See [A008](#a008) and [A009](#a009) for the mapping and cadence changes.

**Checks**. Seed 42 reproduced all 408 episode assignments from [A006](#a006). All source and sidecar frame counts matched. For a CPU check, pass one `--episode` per UUID for `07002087-8969-4b3a-adb1-1d207f3fab2f`, `a6c58b69-b533-4193-b076-00978aa95240` and `b76d4a5c-4f60-4042-a3ea-5f059f52c321`. Fresh MANO fits and 4,000-step retargeting produced 134 training and 80 validation hand frames. The first five components explained 91.25% of training variance. Full-rank held-out reconstruction RMSE was below 1e-6 rad. The custom basis loaded for both sides. Each backbone ran with `--steps 1 --batch 4 --eval-count 4` on 86 training and 56 validation windows. The trajectory comparison rendered 24 frames. Both CPU examples passed. The [DeXtreme smoke run](dextreme.md#run) with the packaged Allegro EigenDExplore basis, seed 101 and `--num-envs 1024 --max-epochs 2` completed and saved a checkpoint.

**Scope**. This checks integration on three episodes. The full dataset, basis and policies still require a fresh run. Reconstruction measures posture compression and cannot establish forecasting accuracy.

<a id="a009"></a>

## A009 — 2026-12-11 14:09:29 -0600 — Check upstream retargeting on cached MANO fits

The [A008](#a008) solver accepted both pilot fits and returned finite, in-limit targets with the same 16 joint names in order.

For reproduction, load the four upstream modules from `git show a89b5f9:src/action_bench/retargeting/<module>.py` and the Allegro recipe at that revision. For each of `pilot/{kettle-right,sticker-left}-fit.npz`, select nearest timestamps to `np.arange(t[0], t[-1], 1/6)`, rebuild with `canonical_keypoints(mano_layer(models, side), pose, shape[None], side)` from saved MANO parameters and call `Retargeter(recipe)(inputs)` on CPU with 4,000 steps. Compare against the corresponding trajectory qpos at those indices.

Mean absolute joint differences were 0.268 and 0.266 rad respectively over 15 frames each. Sampling cadence and objective both changed. This checks compatibility only. The [A006](#a006) loader needs separate sampling ticks and source indices for downsampled input. No outputs saved or training performed.

<a id="a008"></a>

## A008 — 2026-12-11 14:07:03 -0600 — Review upstream Allegro retargeting

The [upstream recipe](https://github.com/hgupt3/eigendexplore/blob/a89b5f93ed5ffa3bb0e5ade3eccfa0214e8ea8bb/src/action_bench/assets/allegro/retarget.json) uses the human pinky for Allegro’s outer finger, while [A002](#a002) uses the ring finger.

Compared `git diff 895edbd...a89b5f9` with local `research/egosuite_allegro/pipeline.py` and the [A006](#a006) training loader. Upstream samples at 6 Hz and penalizes joint changes with a Huber loss. The local workflow fits at source cadence, projects velocities to 9 rad/s, then samples training windows at 10 Hz. Pilot and full-run sample archives contain 45-D MANO poses, ten shape parameters and timestamps. These support a matched comparison via upstream `canonical_keypoints` without repeating MANO optimization. Review only. No merge, retargeting or policy evaluation performed.

<a id="a007"></a>

## A007 — 2026-12-10 10:05:17 -0600 — Resume both diffusion policies to 100,000 steps

Submitted checkpoint-resumed continuation jobs for both full-data diffusion BC policies to reach 100,000 total optimizer steps.

**Configuration**. Continuations restore the model, EMA, optimizer, and sampling RNG states at step 10,000 and retain the original manifest, hyperparameters, and evaluation split. The new `diffusion-bc/full-100k/` run directory preserves the prior `full/` outputs. Verified that both checkpoint configurations match the current training files and full manifest. See [A006](#a006) for the 10,000-step comparison.

**Jobs**. U-Net `146259` and DPPO MLP `146261` use two CPUs and 4 GiB each. W&B sync jobs `146260` and `146262` depend on their respective training jobs. Job `146263` depends on both models and renders held-out trajectory comparisons. The commands are in local `research/diffusion_bc/continue.slurm`.

<a id="a006"></a>

## A006 — 2026-12-10 09:57:44 -06:00 — Compare full EgoStand diffusion BC runs

Verified full-data training for the U-Net and DPPO MLP and synchronized the recorded loss and validation metrics to W&B.

**Evidence**. The retargeting audit covered 408 source recordings and all 1,479 expected valid segments. It flagged 9,790 hand frames for quality exclusion. Both models trained for 10,000 optimizer steps on the same split with 844,492 training windows and 111,239 validation windows. Evaluation sampled 256 held-out windows.

| Model | Training noise MSE, final interval | Held-out trajectory MAE, previous targets | Held-out trajectory MAE, pose only |
| --- | ---: | ---: | ---: |
| U-Net | 0.090 | 0.176 rad | 0.176 rad |
| DPPO MLP | 0.183 | 0.237 rad | 0.235 rad |
| Hold last pose | | 0.139 rad | 0.139 rad |

**Deliverables**. W&B has 20 recorded training-loss points per run at the original optimizer steps. The trajectory viewer compares both EMA policies with the reference for three held-out motion quantiles. Local reproduction commands are in `research/diffusion_bc/README.md`. [U-Net metrics](https://forge.coreweave.com/wandb/maxrudolph/eigendexplore-diffusion-bc/runs/egostand-unet-ec4f6b0d3b8c) · [MLP metrics](https://forge.coreweave.com/wandb/maxrudolph/eigendexplore-diffusion-bc/runs/egostand-dppo_mlp-1f53cb9e9d66)

**Limitations**. The U-Net predicts held-out trajectories more accurately than the MLP, while the hold-last baseline has the lowest aggregate MAE. Previous-target conditioning makes little difference on this evaluation. The trajectories are offline kinematic predictions, and the clips illustrate different motion magnitudes.

<a id="a005"></a>

## A005 — 2026-12-10 09:16:29 -06:00 — Set up repository documentation conventions

Adopted the Research Logbooks conventions from `agent-skills` in the repository instructions and made both logbooks discoverable.

**Deliverables**. [Maintenance rules](../AGENTS.md#research-documentation), [README links](../README.md#research-logbooks), and [experiment logbook](experiment_logbook.md).

**Validation**. Checked local documentation links, stable anchors, entry IDs, and table-of-contents coverage.

<a id="a004"></a>

## A004 — 2026-12-09 23:42:31 -06:00 — Train joint-pose diffusion BC with DPPO backbones

Implemented joint-pose diffusion BC, tested both requested DPPO backbones on converted EgoStand data, and queued longer comparisons.

**Scope**. Predict eight right-Allegro target poses from four past observations at 10 Hz. Historical kinematic reference targets serve as optional previous-action proxies. The separate task adapter is reserved for later supervised conditioning. PPO and environment integration are follow-up work.

**Work and decisions**. The denoisers use the local DPPO state `Unet1D` and default `DiffusionMLP`, revision `b97707ba7ea689bd6d29cd14af12602c038c05b4`. Both use a 20-step cosine schedule, EMA, and the same source-episode split. Optional inputs add features to the existing backbone state vector. The initial frozen snapshot has 6,514 train windows from 12 recordings and 869 held-out windows from two recordings.

**Deliverables**. Training and inference commands (`research/diffusion_bc/README.md`), denoiser and conditioning adapters (`research/diffusion_bc/policy.py`), training driver (`research/diffusion_bc/train.py`), and overnight wrapper (`research/diffusion_bc/overnight.slurm`). Checkpoints and metrics are under `diffusion-bc/` in the external dataset directory.

**Validation**. Slurm smoke array `145970` completed forward/backward passes, EMA evaluation and checkpoint writes for both models. A separate 100-step check produced held-out sampled MAE of 0.615 rad for U-Net and 0.625 rad for MLP with previous-target inputs, against 0.176 rad for the hold-last baseline. The small comparison is an implementation test. Checkpoint inference returned bounded eight-step predictions, and the freshly attached task encoder preserved fixed-seed output.

**Jobs**. Snapshot training array `145971` runs 5,000 steps per backbone on two CPUs and 4 GiB RAM per job. Report job `145975` writes the model comparison when the array ends. After retarget coverage audit `145941`, job `145972` freezes the full audited manifest. Full-data training array `145973` runs 10,000 steps per backbone with report job `145976`. All job IDs and logs live in the run directory.

<a id="a003"></a>

## A003 — 2026-12-09 23:23:07 -06:00 — Launch full EgoStand retargeting

Submitted the approved full EgoStand run for all 408 recordings and both hands with the validated pilot configuration.

**Work and decisions**. Slurm smoke job `145939` processes a 156-frame recording on both hands with the production environment. After it succeeds, array `145940` runs 48 UUID-based CPU shards, at most 16 concurrently, with two CPUs, 4 GiB RAM and seven hours per task. Each worker retries once through the existing caches after a processing failure. Audit job `145941` runs after the array and compares saved trajectories and validation logs against every expected valid source-hand segment. It writes coverage and quality rejection totals to `audit.json`.

**Deliverables**. Slurm wrapper (`research/egosuite_allegro/full_run.slurm`) and coverage audit (`research/egosuite_allegro/audit_run.py`). The run uses the dataset root's `full-retarget/` directory. It holds hashes of the submitted code, the Slurm job IDs, per-shard logs and outputs. The per-shard output names follow the workflow documentation (`research/egosuite_allegro/README.md`).

**Validation**. Submission validated against the existing 408 source quality sidecars. The first smoke job, `145934`, failed because compute nodes used a different system Python. The first array was cancelled by its dependency and its audit was cancelled. The replacement jobs point to a shared Python 3.12.10 runtime and the pilot’s pinned dependencies. The replacement smoke completed both 156-frame sequences on slurm-node-011 with no frame rejections. Mean Allegro landmark errors were 6.94 mm for the right hand and 6.82 mm for the left hand. A balanced throughput estimate is roughly six to nine hours of processing once array tasks are running, plus queue time. Archive the audit result with the run before use.

<a id="a002"></a>

## A002 — 2026-12-09 17:23:40 -06:00 — Fit and validate the first Allegro trajectories

Loaded both supplied MANO 1.2 assets and ran the native EgoStand-to-Allegro workflow on right-hand and mirrored left-hand pilot sequences.

**Scope**. Fit MANO ourselves from native 3D positions, retarget with the pinned ManipTrans right Allegro URDF, and inspect cached synchronized three-panel renders. The checkout holds the research code. The private MANO archive is excluded locally from Git, and model files and outputs are on the dataset volume.

**Work and decisions**. Initialized MANO root rotation with a proper rigid palm alignment, fitted one shape per processed continuous segment, and reused the shape across pose batches. Fixed per-finger calibration maps corresponding bone lengths and finger bases for the Allegro objective. The first right-hand parcel pass had 32.0 mm mean robot landmark error with uniform scaling. The revised fit reached 9.5 mm. A configurable kinematic speed cap at 9 rad/s lowered the kettle clip's largest single-step jump from 0.94 to 0.30 rad at 30 Hz, with mean error increasing by 0.02 mm. The saved robot meshes, link landmarks, and residuals use the final joint angles. Source positions are in meters and timestamps are episode-relative seconds. [Lightwheel format specification](https://docs.lightwheel.net/egocentric_data/v1.0.0/lerobot_data/format_specification)

**Deliverables**. Reproduction commands and output schema (`research/egosuite_allegro/README.md`), fit and retarget CLI (`research/egosuite_allegro/pipeline.py`), validation and contiguous windows (`research/egosuite_allegro/validate.py`), viewer and video export (`research/egosuite_allegro/view.py`), and resumable shard processing (`research/egosuite_allegro/process_shard.py`). Cached fits, trajectories, JSON metrics, viewers, and render exports are in the local dataset's `pilot/` directory.

**Validation**. Three 72-frame clips passed the per-frame mean thresholds of 15 mm for MANO and 20 mm for Allegro.

| Clip | MANO mean | Allegro mean | Thumb tip mean | Ring tip mean |
| --- | ---: | ---: | ---: | ---: |
| Parcel label, right | 1.73 mm | 9.46 mm | 0.56 mm | 1.01 mm |
| Seal sticker, mirrored left | 1.30 mm | 9.36 mm | 0.50 mm | 0.50 mm |
| Pour water from kettle, right | 1.33 mm | 7.26 mm | 4.36 mm | 1.50 mm |

The full kettle episode also ran through the shard command with both hands, 328 frames each. The independent NumPy/SciPy FK agreed with the saved fitted landmarks within 0.1 micrometers. A Chromium smoke test exercised frame stepping, playback, the global view, camera presets, and seeking from the error plot. Render inspection showed larger differences around the thumb base and intermediate finger joints than at the fingertips. The ring finger maps to Allegro's fourth chain, and the little finger is visible as an unmapped guide.

**Unresolved work**. The full 408-recording run is pending pilot review. The measured CPU run suggests roughly 90 single-worker wall-clock hours for both hands across the full subset, excluding visualization. The three pilot tasks do not establish quality across all scenes and hand configurations.

<a id="a001"></a>

## A001 — 2026-12-09 17:01:10 -06:00 — Start the EgoSuite-to-Allegro workflow

Implemented and checked the input inspection stage for fitting MANO to native EgoStand poses and retargeting them to a right Allegro hand.

**Scope**. Use native Lightwheel annotations, preserve timestamps and gaps, and keep research code in this checkout at the user's direction. Pose data and inspection outputs live on the dataset volume.

**Work and decisions**. The future compatibility reference is ManipTrans commit `a3d08cfe3c3a5868a7f057533bcaf759c5af4705`, using `maniptrans_envs/assets/allegro_hand/allegro_hand_right.urdf`. The URDF SHA-256 is `5aeef43f918981d97c335f9b3f7f56e3898056611a6afa82fc271a6d9ab9a990`. Preserve URDF joint order and use explicit names when adapting to downstream layouts. For later fitting, map the human ring finger to the fourth Allegro chain and omit the duplicate little-finger target. The SMPL-X implementation candidate is pinned at `1265df7ba545e8b00f72e7c557c766e15c71632f`. [ManipTrans](https://github.com/ManipTrans/ManipTrans/tree/a3d08cfe3c3a5868a7f057533bcaf759c5af4705) · [SMPL-X](https://github.com/vchoutas/smplx/tree/1265df7ba545e8b00f72e7c557c766e15c71632f)

**Deliverables**. Input inspector (`research/egosuite_allegro/inspect_inputs.py`). It checks landmark order, the quaternion convention, joint limits, native bad-frame annotations, and timestamp continuity. The geometric palm transform maps palm coordinates to world coordinates. Left-hand canonicalization applies a separate local Z reflection, with the inverse using the same reflection.

**Validation**. Checked two recordings from EgoDemo revision `407b960db2fe1c91b75854848d49c5cf920f68b9`. Adjust Seal Sticker has 951 valid frames per hand. Affix Label to Courier Parcel has 2,517 valid right-hand frames and 2,502 valid left-hand frames. The native occlusion annotations split the left-hand recording into half-open intervals `[0, 1943)` and `[1958, 2517)`. Real landmark round trips had maximum absolute error below `6e-8` in source units. Synthetic checks passed for global rigid-motion invariance, mirrored-landmark equivalence, transform determinants, and segmentation across invalid rows and timestamp gaps.

```sh
dataset=/path/to/egostand/extract
recording=27cdb87c-fcae-4457-ae90-8da27e9d6fc1
python research/egosuite_allegro/inspect_inputs.py \
  --dataset "$dataset" --recording "$recording" \
  --quality "$dataset/pilot_quality/$recording.json" \
  --maniptrans ../ManipTrans
```

**Unresolved work**. Real MANO fitting requires the licensed `MANO_RIGHT.pkl` and `MANO_LEFT.pkl` assets. Native distance units and quaternion frame semantics still need verification. Geometric retargeting, visual validation, and trajectory export are pending. [Official MANO download and license](https://mano.is.tue.mpg.de/)
