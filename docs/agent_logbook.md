# Agent logbook

This log records substantive work on the benchmark and related research. Timestamps use local time with an explicit UTC offset. Paths under `research/` identify local research files.

Imported DPPO entries retain their original numbers with a `DPPO-` prefix. DPPO-A001 through DPPO-A008 were reconstructed on December 1, 2026 from Git history and documentation through `cc7234a`. Their dates mark author commits. Original prompts, agent involvement, run times and test results are unverified. In these entries `$DEX_RUNS` and `$DEX_HOSTS` refer to the run and simulator directories.

## Table of contents

- [A097 — Verify the completed Allegro repeat and prepare the eight-seed handoff](#a097)
- [A096 — Test the E021 schedule on one A100 and prepare a training replication](#a096)
- [A095 — Hand off the Allegro comparison and record the Slurm holds](#a095)
- [A094 — Retire the remaining three-hand jobs and preserve the Allegro comparison](#a094)
- [A093 — Launch the paired Allegro learning-rate comparison](#a093)
- [A092 — Verify how Allegro adapts randomization during training](#a092)
- [A091 — Stop Wuji and Sharpa training and check the Allegro reversal in fixed play](#a091)
- [A090 — Check what the remaining three-hand runs can establish](#a090)
- [A089 — Audit E021 reproducibility and restore the original PPO schedule option](#a089)
- [A088 — Reconstruct the pre-retry comparison and document Diffusion Posture](#a088)
- [A087 — Requeue the three missing Wuji seed 102 runs](#a087)
- [A086 — Backfill cross-hand training and evaluation histories in W&B](#a086)
- [A085 — Start deterministic evaluation across the 2B training grid](#a085)
- [A084 — Launch the three-hand A40 comparison and prepare the A100 handoff](#a084)
- [A083 — Extend human-prior PPO to three hands and two billion frames](#a083)
- [A082 — Verify the completed human-prior training sweep](#a082)
- [A081 — Report mean poses per episode](#a081)
- [A080 — Move three queued PPO runs to interactive GPUs](#a080)
- [A079 — Publish the frozen Allegro priors privately](#a079)
- [A078 — Prepare the human priors for another server](#a078)
- [A077 — Publish human-prior training histories to W&B](#a077)
- [A076 — Start the Allegro human exploration study](#a076)
- [A074 — Plan posture and movement priors for PPO exploration](#a074)
- [A075 — Madlad idea — Train only the final denoising step with PPO](#a075)
- [A073 — Compare diffusion BC across six hand directions](#a073)
- [A072 — Publish the DPPO handoff and experiment records](#a072)
- [A071 — Record BC controls, cross-hand transfer and interim DPPO](#a071)
- [A070 — Restore W&B tracking for recurrent DPPO](#a070)
- [A069 — Launch recurrent DPPO from cross-hand policies](#a069)
- [A068 — Finish all five cross-hand sweeps and audit rollouts](#a068)
- [A067 — Run five new cross-hand transfer sweeps](#a067)
- [A066 — Match scratch Wuji training to Ambient’s 40,000 updates](#a066)
- [A065 — Verify all 100 Wuji transfer policies in full rollouts](#a065)
- [A064 — Launch Wuji transfer across noise cutoffs and two mappings](#a064)
- [A063 — Document the Allegro to Wuji mapping and dataset](#a063)
- [A062 — Retarget ten million Allegro training labels to Wuji](#a062)
- [A061 — Build joint-only Wuji pretraining pairs from the Allegro teacher](#a061)
- [A060 — Compare three Allegro to Wuji mappings in synchronized video](#a060)
- [A059 — Map measured Allegro joint angles to Wuji using hand kinematics](#a059)
- [A058 — Verify and publish the Wuji BC learning curves](#a058)
- [A057 — Restart the Wuji BC sweep with the final PPO training distribution](#a057)
- [A056 — Compare full Wuji teacher episodes with the W&B training and evaluation metrics](#a056)
- [A054 — Move the 14 Wuji BC fits to one A40 and measure paired training time](#a054)
- [A053 — Launch a Wuji-only data sweep for four-step diffusion and Gaussian BC](#a053)
- [A055 — Prepare paired Wuji and Allegro behavior cloning from 1B vanilla PPO](#a055)
- [A051 — Queue two more three-billion-step PPO seeds for each DeXtreme hand and exploration method](#a051)
- [A050 — Backfill the Allegro distillation experiments and replay examples](#a050)
- [A049 — Reconcile the hand experiments and Allegro distillation records](#a049)
- [A043 — Archive hand training scripts and matched experiment snapshots](#a043)
- [A042 — Render the PPO teacher and all distilled policies](#a042)
- [A041 — Reevaluate all distilled policies through native termination](#a041)
- [A040 — Trace the PPO training and evaluation return gap](#a040)
- [A039 — Compare direct and diffusion BC with the PPO recurrent architecture](#a039)
- [A038 — Distill the Allegro PPO teacher into a deterministic MLP](#a038)
- [A048 — Launch paired vanilla and EigenDExplore PPO on corrected Wuji and Sharpa hosts](#a048)
- [A047 — Isolate hand self-collisions and launch a local Allegro PPO control](#a047)
- [A046 — Prepare retrieval and replay of the billion-step Allegro teacher](#a046)
- [A045 — Render Allegro, Wuji and Sharpa PPO replays near 200M steps](#a045)
- [A044 — Restart Wuji and Sharpa PPO with online W&B tracking](#a044)
- [A037 — Train billion-step DeXtreme PPO policies on Wuji and Sharpa](#a037)
- [A052 — Resume DeXtreme research after PPO distillation](#a052)
- [A036 — Collect PPO demonstrations and compare frozen diffusion students](#a036)
- [A035 — Consolidate DPPO research documentation in EigenDExplore](#a035)
- [A034 — Diagnose saturation and two-action execution in scratch DPPO](#a034)
- [DPPO-A030 — Test clean prediction and masked joint likelihoods on DeXtreme](#dppo-a030)
- [A033 — Monitor scratch MLP training through final DeXtreme evaluation](#a033)
- [A032 — Test scratch MLP actor learning rates in two interactive allocations](#a032)
- [A031 — Separate prediction length from the scratch execution sweep](#a031)
- [DPPO-A029 — Make scratch prediction length and optimizer batch size independent](#dppo-a029)
- [A030 — Record scratch DPPO validation and sweep design](#a030)
- [DPPO-A028 — Record scratch DPPO validation and sweep design](#dppo-a028)
- [A029 — Stage the 30 Hz DeXtreme scratch execution comparison](#a029)
- [DPPO-A027 — Train chunked DeXtreme denoisers directly from task observations](#dppo-a027)
- [A028 — Match DPPO replanning to the DeXtreme control clock](#a028)
- [DPPO-A026 — Separate prediction length from DeXtreme execution time](#dppo-a026)
- [A027 — Align DeXtreme training performance and logging intervals](#a027)
- [DPPO-A025 — Count native reach bonuses across rollout boundaries](#dppo-a025)
- [A026 — Score PPO and DPPO checkpoints with the same DeXtreme metrics](#a026)
- [A025 — Start both DeXtreme PPO controls in interactive allocations](#a025)
- [A024 — Record the EgoStand and DeXtreme experiment snapshot](#a024)
- [A023 — Stream the DeXtreme array to W&B](#a023)
- [A022 — Stage the billion-step DeXtreme comparison](#a022)
- [DPPO-A024 — Fix single-step clipping and track completed goals](#dppo-a024)
- [A021 — Verify real DeXtreme fine-tuning on three A100s](#a021)
- [DPPO-A023 — Validate real distributed DeXtreme updates from 6 Hz BC](#dppo-a023)
- [A020 — Integrate 6 Hz DPPO and prepare a DeXtreme pilot](#a020)
- [DPPO-A022 — Verify 6 Hz EgoStand actors in the synchronized trainer](#dppo-a022)
- [A019 — Train three 6 Hz human-data policies and synchronize the DPPO checkout](#a019)
- [A018 — Reconcile the 408-recording EgoStand preparation with the incoming study](#a018)
- [A017 — Prepare a private research handoff and publish upstream notices](#a017)
- [A016 — Pin DPPO as a research submodule](#a016)
- [A015 — Align DeXtreme BC prediction and execution with DPPO Transport](#a015)
- [DPPO-A021 — Execute Transport action chunks in the DeXtreme BC sweep](#dppo-a021)
- [A014 — Replace the DeXtreme jobs with synchronized DPPO and larger batches](#a014)
- [DPPO-A020 — Synchronize DPPO gradients and scale the DeXtreme rollout](#dppo-a020)
- [A013 — Diagnose DeXtreme DPPO throughput and unsynchronized updates](#a013)
- [A012 — Open task to reconcile demonstration and control frequencies](#a012)
- [A011 — Replace the interrupted DeXtreme sweep and resume 6 Hz fitting](#a011)
- [A010 — Adopt the upstream 6 Hz pipeline and training-only PCA](#a010)
- [A009 — Check upstream retargeting on cached MANO fits](#a009)
- [A008 — Review upstream Allegro retargeting](#a008)
- [DPPO-A019 — Submit the five-million-step DeXtreme sweep](#dppo-a019)
- [DPPO-A018 — Sweep the PPO denoising suffix length](#dppo-a018)
- [DPPO-A017 — Initialize DeXtreme DPPO from EgoStand diffusion BC](#dppo-a017)
- [A007 — Resume both diffusion policies to 100,000 steps](#a007)
- [A006 — Compare full EgoStand diffusion BC runs](#a006)
- [A005 — Set up repository documentation conventions](#a005)
- [A004 — Train joint-pose diffusion BC with DPPO backbones](#a004)
- [A003 — Launch full EgoStand retargeting](#a003)
- [A002 — Fit and validate the first Allegro trajectories](#a002)
- [A001 — Start the EgoSuite-to-Allegro workflow](#a001)
- [DPPO-A016 — Submit the 24-hour DeXtreme GPU scaling runs](#dppo-a016)
- [DPPO-A015 — Stream the DeXtreme baseline to Weights & Biases](#dppo-a015)
- [DPPO-A014 — Launch overnight joint-space DeXtreme DPPO baseline](#dppo-a014)
- [DPPO-A013 — Install Isaac Gym Preview 4 and verify DeXtreme on GPU](#dppo-a013)
- [DPPO-A012 — Set up the DeXtreme Python environment](#dppo-a012)
- [DPPO-A011 — Prepare dexterous DPPO training with human priors](#dppo-a011)
- [DPPO-A010 — Integrate DeXtreme and SimToolReal DPPO pilots](#dppo-a010)
- [DPPO-A009 — Set up research logbooks](#dppo-a009)
- [DPPO-A008 — Support pre-trained and fine-tuned checkpoint evaluation](#dppo-a008)
- [DPPO-A007 — Update training defaults and benchmark configurations](#dppo-a007)
- [DPPO-A006 — Revise D3IL and Robomimic preprocessing](#dppo-a006)
- [DPPO-A005 — Update the PPO denoising-step training loop](#dppo-a005)
- [DPPO-A004 — Expand benchmark configurations and RL baselines](#dppo-a004)
- [DPPO-A003 — Add a standalone evaluation workflow](#dppo-a003)
- [DPPO-A002 — Simplify pre-training data and support observation history](#dppo-a002)
- [DPPO-A001 — Release the initial DPPO implementation](#dppo-a001)

<a id="a097"></a>

## A097 — 2026-12-31 14:17:43 -0600 — Verify the completed Allegro repeat and prepare the eight-seed handoff

The [completed seed 101 repeat](experiments/human-priors/diagnostics/README.md#overnight-seed-101) recovered [E021](experiment_logbook.md#e021)’s training ranking at update 10,000, with 14.29 mean poses per episode for Diffusion Posture (DP) and 11.40 for IID.

Following [A096](#a096), verified both successful exits, rebuilt all 100 [training windows](experiments/human-priors/diagnostics/repeat.csv) and checked every 1,000-update checkpoint through 10,000 for frame count, finite actor weights and optimizer rates. Both runs used one shared A100, 3,072 environments each, 16 ticks per update and the original 20,360-update decay. The final 200 updates included 8,624 completed DP episodes and 9,390 IID episodes. Weighting `goals_per_episode` by completions, including zero-pose episodes, gave a +2.89 margin. The [matched curves](experiments/human-priors/diagnostics/seed101.png) show +5.13 for E021 and −11.80 for [E022](experiment_logbook.md#e022) on this seed. This selected pair cannot establish a schedule effect or an average advantage across fresh seeds. No fixed-play evaluation was run on the pair.

From the [diagnostics directory](experiments/human-priors/diagnostics/README.md#reproduce-the-checks), run `python3 -B analysis.py` and `MPLBACKEND=Agg python3 -B plot.py` to reproduce the estimates and both figures. The [new-server handoff](../research/human_priors/HANDOFF.md#expanded-replication-on-a-new-server) links the [eight-seed plan and rebuild commands](experiments/human-priors/replication/README.md#rebuilding-on-a-compatible-installation).

On LS6, an isolated export of `c81b837` and DPPO `fb6c91f` matched the submitted source, scripts and plan. Prepared both training templates and the scoring bundle from scratch using the local NumPy override described in [A096](#a096). The three bundle manifests matched. The training plans agreed after accounting for directory names and the shell search path. All 48 commands passed `CUDA_VISIBLE_DEVICES="" python -B verify_plan.py` with both the submitted and rebuilt templates.

**Before dispatch.** At 14:16 CST, `squeue -j 3726313` and `scontrol show job 3726313` showed tasks 0–7 pending for priority, eligible with no dependency or predicted start. Both output directories were empty. No task was moved, cancelled or launched. Recheck LS6 queue, accounting and outputs before assigning seeds 126–133 elsewhere. Keep the six trials for each seed together. The destination still needs local scheduler settings and real training and fixed-play smoke tests.

<a id="a096"></a>

## A096 — 2026-12-30 08:46:20 -0600 — Test the E021 schedule on one A100 and prepare a training replication

The [overnight Allegro repeat](experiments/human-priors/diagnostics/README.md) favored Diffusion Posture (DP) over IID on seed 101 at update 6,200, with 4.76 versus 2.14 training mean poses per episode.

On main at `c81b837`, reconstructed the committed [E021](experiment_logbook.md#e021) and [E022](experiment_logbook.md#e022) trainers at `b1fa686` and `c955285` with DPPO `fb6c91f`. The main checkout still pins `c205674`. The A40 archives were unavailable here. Read-only tracking histories reproduced all 2,250 stored training windows. DP first overtook IID in the five-seed mean at 4,600 updates in E021 and 17,800 in E022. A separate five-seed A100 archive with a 40,700-update horizon showed a small DP lead at 9,200. The [original comparison](experiments/human-priors/allegro-comparison.md) and [ADR audit](#a092) remain relevant.

Ten single-update GPU probes showed exact agreement in the saved rollout and post-update network and optimizer tensors when the short schedule, simulator inputs and forecast factors were matched. Native diffusion inference varied even under E021 with identical inputs. Disabling cuDNN autotuning only during forecast inference also restored agreement in this test. The training repeat kept all native inference settings. These tests do not identify how much of the historical reversal came from the longer actor schedule.

At 08:46 CST both local processes were active on one allocated A100 under MPS. Shared checkpoints through 6,000 passed frame, finiteness and optimizer-rate checks. Both stop at 10,000. The [training plot](experiments/human-priors/diagnostics/training.png), [data and reproduction commands](experiments/human-priors/diagnostics/README.md#reproduce-the-checks) separate this one seed from the historical cohorts. The CPU sampling and PPO examples passed with an isolated NumPy 2.2.6 override for the VM.

Prepared the [eight-seed replication](experiments/human-priors/replication/README.md) with a 10,000-update training endpoint and separate fixed-play scoring. All 48 commands passed dry runs, all three methods passed two native updates and the fixed-play smoke test completed 1,024 first episodes on a separate checkpoint. At 08:46 CST the array was ready for submission from a login node. Seeds 126–133 avoid the [earlier A40 plan](#a095), whose current queue could not be checked here.

**2026-12-30 10:55 -0600 update.** The user submitted the replication as array `3726313` at 10:40:30 CST. At 10:55 CST, `squeue -j 3726313` and `scontrol show job 3726313` showed tasks 0–7 pending for priority with no start time. The training and evaluation directories were empty. The submission receipt includes a cluster banner before the numeric ID. Use the ID above for queue checks and avoid resubmission.

The separate overnight IID run exited successfully at 10,000 updates with 11.40 training mean poses per episode over the last 200 updates. DP was still training. In the [shared window ending at 7,800](experiments/human-priors/diagnostics/repeat.csv), DP averaged 10.55 versus 6.60 for IID. Compare the final 200 updates when DP finishes. For the new array, check the task logs after startup and run `source ./env.sh && python -B report.py "$OUTPUT"` from the private stage identified in the machine-local notes.

<a id="a095"></a>

## A095 — 2026-12-29 13:24:53 -0600 — Hand off the Allegro comparison and record the Slurm holds

One [paired Allegro trial](#a093) was training on the original cluster, with the other 27 tasks and the report job on user hold.

At 13:24 CST, `squeue -j 166519,166520` and `python3 -B status.py` in the private study directory showed task `166519_0` at update 1,600 of 10,000 for seed 106, DP, horizon 20,360. The checkpoint at `core/106/DP/20360/update-1000.pth` had a readable ZIP directory. Tasks 1–27 and collector 166520 showed `JobHeldUser`. No paired result is available. No jobs were changed during the handoff. [A094](#a094) covers the separate E022 shutdown.

On `main` from `c955285`, checked the [launcher](../research/human_priors/launch.py) and [study scripts](experiments/human-priors/decay/README.md) against the frozen copies and verified all 28 recorded dry runs against the plan. Python and Bash syntax checks passed. Checked coverage of all 2,250 [training windows](experiments/human-priors/allegro-training.csv) and reproduced the [60 fixed-play batches](experiments/human-priors/fixed-10000.csv) byte for byte using the [comparison commands](experiments/human-priors/allegro-comparison.md#reproduction). These data cover E021 and E022.

Start with the [server handoff](../research/human_priors/HANDOFF.md) from the repository root. The repository pins DPPO `c205674`, while the archived trials used `fb6c91f`. The older local DPPO audit files and EgoSuite brief remain separate. Before scheduling any trials elsewhere, recheck the original array and decide where to run the held tasks. Keep each seed, arm and horizon assigned to one server.

<a id="a094"></a>

## A094 — 2026-12-29 11:32:12 -0600 — Retire the remaining three-hand jobs and preserve the Allegro comparison

Stopped the last two [E022](experiment_logbook.md#e022) training tasks and the old evaluation and tracking chain, freeing two GPUs while the [paired decay comparison](#a093) continued.

Wuji and Sharpa were already off the queue. The old seed 105 IID and Diffusion Posture extensions had passed the 10,000-update comparison point. Verified the archived evaluation inputs, then cancelled 164670_16 and 164670_19. Waited for the latter's 30,000-update save before cancellation. Read the final saved archives and checked epoch and frame counters for IID at 36,000 and Diffusion Posture at 30,000. E022 ends with 18 of 20 Allegro runs at 40,691 updates. Neither partial run should count as a completed long-horizon replicate.

Cancelled the held timeout check 164687, evaluation array 166047 and dispatcher 166048, and tracking successor 165425. Tracker 165424 exited cleanly through its stop flag. Verified the old jobs left the queue and confirmed both training cancellations in the logs. No outputs were deleted. Interactive allocations and unrelated jobs were untouched.

At 11:32 CST, array 166519 had one running task and 27 waiting with a limit of eight. Collector 166520 still depends on it. Run `squeue -j 166519,166520` and use `python3 -B status.py` in the [comparison directory](experiments/human-priors/decay/README.md#reproduction-and-handoff) to check progress.

<a id="a093"></a>

## A093 — 2026-12-29 11:14:52 -0600 — Launch the paired Allegro learning-rate comparison

Submitted 28 Allegro runs to test whether the change in actor decay horizon explains the [earlier reversal](#a091) between Diffusion Posture and IID.

The [design and reproduction commands](experiments/human-priors/decay/README.md) use one E022 code snapshot with the explicit schedule option from the working tree at `c955285`, DPPO `fb6c91f` and byte-matched frozen prior inputs. All conditions start fresh, keep [automatic domain randomization](#a092) and stop at 10,000 updates. The two methods and the 20,360 and 40,691 decay horizons are crossed within each seed. Use new seeds 106–110 for the primary paired change in the DP minus IID margin. Compare repeats of seeds 103 and 105 separately against their archived values. Each task scores its final mean actor on 1,024 full first episodes per evaluation seed 303, 404 and 505. Training windows and fixed play use mean poses per episode with episode-weighted pooling within each training seed.

Checked all 28 launch commands against both archives, accounting for seed, output path and horizon. GPU smoke job 166515 completed all four conditions on seed 103. Initial actors, critics, optimizers, coordinates and ADR states matched the archived runs. Verified checkpoint rates and likelihoods. The [collector](experiments/human-priors/decay/summarize.py) calculations reproduced the earlier training and fixed-play changes in margin. Rebuilt all 2,250 archived training windows byte for byte after making the exporter accept the run path.

Array 166519 tasks 0–27 request one A40, four CPUs, 16 GiB RAM and 22 hours each, with at most four concurrent tasks. No interactive allocations were used for training or scoring. CPU collector 166520 depends on the full array. Task 0 started on seed 106 with DP and horizon 20,360. Verified the live launch configuration, initial checkpoint and first 20-update log window with 13,732 completed episodes. The other 27 tasks were pending priority at 11:15 CST. No new comparison result yet.

**2026-12-29 11:21:07 -0600 update.** Raised the live concurrency limit from four to eight with `scontrol update JobId=166519 ArrayTaskThrottle=8`. Slurm confirmed the change. Task 0 continued running and 27 tasks remained queued.

Run `squeue -j 166519,166520` and `python3 -B status.py` from the private study root. Check `logs/core-166519_<task>.log`, `core/<seed>/<arm>/<horizon>/update-10000.pth` and the matching `scores/` verification marker. Inspect `results/paired.csv` and `results/repeats.csv` after collection. The [recovery instructions](experiments/human-priors/decay/README.md#reproduction-and-handoff) cover incomplete tasks. Keep the historical repeats out of the primary estimate.

<a id="a092"></a>

## A092 — 2026-12-29 10:51:27 -0600 — Verify how Allegro adapts randomization during training

All 30 [E021](experiment_logbook.md#e021) and 20 Allegro [E022](experiment_logbook.md#e022) training configurations enabled the same adaptive domain randomization (ADR) rules.

Compared `task.task.adr` in every Allegro `core/*/*/runs/*/config.yaml` and traced `recycle_envs` and `adr_update` in the pinned DeXtreme host. The host assigns a random draw below 0.4 to regular sampling and the remainder to boundary sampling. That gives a 60% chance of a boundary assignment on reset despite the name `worker_adr_boundary_fraction`. Each boundary uses its own rolling window of 256 episodes. Above 20 mean poses per episode it expands by a configured step, below 5 it contracts toward the initial range, and otherwise it stays put. The [fixed-play scorer](../research/dextreme_hands/play_env.py) freezes the ranges.

To reproduce, run `grep -m1 -B1 '^Changing .*Queue length' "$TRAIN_LOG"` on each DP training log. The first E021 change expanded the cube observation delay probability from a maximum of 0.05 to 0.06 during update 5,274. The first E022 DP change was at update 6,351. Both followed the [gap at update 4,000](experiments/human-priors/allegro-comparison.md#when-the-training-gap-appeared). Later effects remain unresolved. Compare range histories by seed before considering a controlled run with fixed training ranges. No jobs or settings changed.

<a id="a091"></a>

## A091 — 2026-12-29 00:03:45 -0600 — Stop Wuji and Sharpa training and check the Allegro reversal in fixed play

The Allegro ranking reversed in fixed play as well as training, and the original fixed-play advantage for Diffusion Posture depended on seed 103.

Following [A090](#a090), cancelled Wuji arrays 164747 and 165463, Sharpa array 164750 and their timeout checks 164751 and 164752 at the user's request. Verified that 12 running Wuji tasks, 16 running Sharpa tasks and four held Sharpa tasks left the queue. The latest saved checkpoint archives for all 28 interrupted runs had readable ZIP directories. Preserved all outputs. Allegro array 164670 has 16 finished runs and four running seed 105 tasks. Mixed evaluation jobs 166047 and 166048 remain held.

The [Allegro comparison and reproduction commands](experiments/human-priors/allegro-comparison.md) cover [E021](experiment_logbook.md#e021) and [E022](experiment_logbook.md#e022) at update 10,000. Cancelled pending score array 166293 and used only the two interactive GPUs approved for scoring. All scoring workers exited. Combined 36 new batches with 24 verified E022 batches from the raw files. The [fixed-play results](experiments/human-priors/fixed-10000.csv) cover 20 checkpoints and 61,440 completed episodes. No changes to the original evaluation grid.

**Fixed-play evaluation.** Diffusion Posture and IID averaged 1.15 and 0.74 mean poses per episode in E021, then 0.68 and 1.00 in E022. For each training seed the winner agreed with training on all three evaluation seeds. Excluding training seed 103 reverses the E021 evaluation ranking. Five-seed intervals for both margins include zero.

**Training.** Diffusion Posture reached five mean poses per episode later on all five seeds, with the gap visible before the first ADR range change. At update 20,000 it averaged 12.32 against IID's 11.93, winning two seeds. The [previous audit](#a089), CPU actor comparisons and noise-scale swaps leave schedule effects and run-to-run variation unresolved. No fresh training was launched. Recheck the four remaining runs with `squeue -u "$USER"` and `python3 status.py` in the E022 root. The next decision is whether to interleave new DP and IID replicates with a common 10,000-update stop and both actor schedules.

<a id="a090"></a>

## A090 — 2026-12-28 22:50:00 -0600 — Check what the remaining three-hand runs can establish

The four finished Allegro seeds have similar late training means across methods, while the [earlier ranking reversal](#a089) remains unexplained.

Checked [E022](experiment_logbook.md#e022) from main at `c955285`. All 56 started runs use 40,691 updates for both training and the actor schedule. Of 60 planned runs, 24 finished, 32 were training and four Sharpa seed 105 jobs were held. The remaining Allegro seed 105 is the only one where Diffusion Posture beat IID at update 10,000 in this study. Wuji and Sharpa still have large differences across seeds. Finishing these runs tests learning speed and consistency under the longer schedule.

**Training.** Using the [report's pooling rule](experiments/cross-hand-rl/README.md#snapshot-and-reproduction), weight `performance.jsonl` values of `goals_per_episode` by completed episodes within each 200-update window, then average matched seeds equally. For Allegro seeds 101–104, IID and Diffusion Posture averaged 12.56 and 5.84 mean poses per episode through update 10,000. Over updates 40,481–40,680 the four means were 11.41 for IID, 11.46 for EigenDExplore, 11.36 for Posture PCA and 11.47 for Diffusion Posture. On Wuji, Diffusion Posture seed 101 averaged 0.99 in that late window. Seeds 103–105 had already reached 6.67–11.00 at update 18,000.

**Fixed-play evaluation.** A read-only scan of 561 seed files verified 187 complete checkpoint scores against the [grid rules](../research/human_priors/evaluation_grid.py). All 164 entries in the saved CSV agreed, but 23 scores were absent. At update 10,000, Allegro IID led on each of seeds 101–104, averaging 1.10 mean poses per episode against 0.45 for Diffusion Posture. Seed 105 and final evaluations were unavailable. Evaluation jobs 166047 and 166048 were held.

No jobs or study outputs changed. Recheck with `squeue -u "$USER"` and `python3 status.py` in the study root. Before using the dashboard, reconcile the missing rows with the underlying evaluation files. The next comparison is [fixed-play scoring of the original checkpoints](experiments/human-priors/reproduction.md#deterministic-evaluation-is-still-outstanding) alongside matched current checkpoints. Testing repeatability still requires fresh training with the original schedule.

<a id="a089"></a>

## A089 — 2026-12-28 11:36:04 -0600 — Audit E021 reproducibility and restore the original PPO schedule option

Rebuilt the [E021](experiment_logbook.md#e021) training CSV byte for byte and found that the [later study](experiment_logbook.md#e022) changed the actor learning-rate horizon while using identical Allegro prior files.

The [audit and commands](experiments/human-priors/reproduction.md) cover the frozen adapters, all 20 paired initial states, a same-schedule pilot repeat and 25,000 training intervals. E021 diffusion averaged 13.61 mean poses per episode in training against 7.96 at the same point in the later study. The same seed and schedule did not reproduce the pilot trajectory. The schedule change alone cannot explain the reversal conclusively. CPU replay found no difference in the frozen sampling and likelihood paths on identical inputs. A simpler current-posture direction captures much of the structured variance offline. Its task performance is unknown.

On main at `c955285`, added [explicit stopping and schedule controls](../research/human_priors/README.md#reproduce-the-e021-training-protocol) and an E021 export guard. Regenerated both templates CPU-only and checked the commands for all 42 original smoke, pilot and core trials and the 20 later Allegro trials with simulator execution intercepted. The 2B defaults and exploration method remain unchanged. No jobs were launched or modified. The unrelated DPPO checkout and untracked audit files were left alone.

All 330 E021 checkpoint archives had readable ZIP directories, and the 30 final mean actors loaded and produced finite CPU actions. Fixed-play scoring of these policies is outstanding. After the current sweep, the next decision is whether to score the original checkpoints first and independently repeat training with the original schedule before changing the method.

<a id="a088"></a>

## A088 — 2026-12-27 13:11:36 -0600 — Reconstruct the pre-retry comparison and document Diffusion Posture

Backfilled [E022](experiment_logbook.md#e022) from the final complete publisher pass before [A087](#a087) and traced the [method](experiments/cross-hand-rl/method.md) against the frozen study code and settings.

The [report](experiments/cross-hand-rl/README.md) separates adaptive training from deterministic evaluation, checks 123 checkpoint summaries against their seed files and restricts the plot to matched Allegro seeds. [E021](experiment_logbook.md#e021) already covered the earlier six-arm results. No new jobs were launched for this reconstruction.

Next, check Wuji diffusion seed 101 against the other seeds and compare all five paired seeds at common deterministic milestones before drawing conclusions about hand transfer. The snapshot cannot resolve the cause of the training and evaluation gap.

<a id="a087"></a>

## A087 — 2026-12-27 12:59:48 -0600 — Requeue the three missing Wuji seed 102 runs

Requeued Wuji seed 102 EigenDExplore, posture PCA and diffusion posture after verifying these were the only missing [A084](#a084) runs.

The original tasks failed creating a shared seed directory before writing any checkpoints. Pre-created the shared parents for all three hands and retained exclusive creation of each run directory. The retries use the frozen launcher and existing 40,691-update settings with indices 5–7. They wait for four original Wuji tasks to end, allowing for one other queued task under the limit of 16 per hand. Updated the status and timeout checks to include the new array.

Verified 35 running and 25 pending production tasks. The three retries are pending dependencies. Check for the first progress rows and [W&B](#a086) histories when they start.

<a id="a086"></a>

## A086 — 2026-12-27 12:11:50 -0600 — Backfill cross-hand training and evaluation histories in W&B

Published the [A084](#a084) training histories and [A085](#a085) deterministic evaluations to [human-priors](https://wandb.ai/maxrudolph/human-priors) with both group and tag `cross_hand_rl_12262026`.

A separate CPU publisher follows per-run JSONL files and the completed checkpoint CSV every 45 seconds. Stable run IDs append the hand, arm and training seed to the group. Use `train/goals_per_episode` against `environment_steps` and `eval/goals_per_episode` against `eval/environment_steps` for mean poses per episode. Evaluation may arrive late. The two series have separate frame axes.

The W&B API audit matched 28,316 training rows and 123 evaluation scores across 34 active runs. A second read of Allegro DP seed 101 advanced from update 17,060 to 17,080. New runs are discovered automatically. The publisher handoff after the scheduler time limit is queued and remains untested. Check the private notes for the audit command and job list. Wuji seed 102 EigenDExplore, P and DP failed before training started and had no histories to publish. Confirm their queue status before retrying.

<a id="a085"></a>

## A085 — 2026-12-26 17:38:32 -0600 — Start deterministic evaluation across the 2B training grid

Started [fixed-play evaluation](../research/human_priors/README.md#deterministic-evaluation-of-the-2b-comparison) of the [A084](#a084) training runs and verified the first complete checkpoint.

**Evaluation.** At each 100M milestone from zero through 2B use the nearest scheduled checkpoint, including update 40,691. Record actual steps. The [scorer](../research/human_priors/evaluate.py) uses the recurrent actor mean, frozen ADR ranges, smoothing 0.1878 and a 30-success limit. It disables exploration and randomized initial progress. Seeds 303, 404 and 505 each supply 1,024 complete episodes including zero-pose episodes. The [grid exporter](../research/human_priors/evaluation_grid.py) pools only complete seed sets. Run `python3 research/human_priors/evaluation_grid.py "$ROOT"` between dispatches to refresh the CSVs. Checked 21 unique nearest points, incomplete-set handling, zero-valued means and CPU actor inference.

**First result.** Batch job 164757 scored Allegro diffusion posture, training seed 101, update 2,000 (98,304,000 transitions). Deterministic evaluation averaged 0.000651 poses per episode across 3,072 episodes. This is one early checkpoint. No method comparison is available yet.

**Recovery and follow-up.** Both new priors completed 100,000 updates and validation. The original Wuji and Sharpa training arrays never started after a shared gymtorch binary failed to load on a different host. Retried only missing checks with node-specific builds and replaced the dependent arrays with 164747 and 164750. Wuji passed and began training. Sharpa passed its gate and is queued. Check the replacement arrays before moving work to another cluster.

The first dispatcher (164758) found 42 ready checkpoints after the pilot. It queued 32 distinct checkpoints in array 164763 with follow-up dispatcher 164764. It schedules up to four batch GPU workers per wave, skips unfinished checkpoint files and checks again when new snapshots arrive. Inspect failures, missing checkpoints and the 21-day dispatch deadline before interpreting coverage. The full plan spans 1,260 checkpoint scores and 3,870,720 episodes. Verify all five training seeds per method before comparing evaluation curves. See the local notes for the private run location and scheduler controls.

<a id="a084"></a>

## A084 — 2026-12-26 13:24:01 -0600 — Launch the three-hand A40 comparison and prepare the A100 handoff

Submitted 60 fresh 2B-frame training runs using [A083](#a083), with five paired seeds per hand and IID, EigenDExplore, posture PCA and diffusion posture.

Use the [research instructions](../research/human_priors/README.md) with the four selected arms, seeds 101–105, 3,072 environments and 40,691 updates. For example, from the frozen source run `python3 -m research.human_priors.launch "$PLAN" "$OUT" DP 101 40691 --hand "$HAND" --paired "$STUDY/paired.npz" --ema "$STUDY/ema.pt"`. Each array uses task index 4 × (seed − 101) plus the zero-based arm index in the order above. The launch snapshot includes the uncommitted A083 changes and DPPO fb6c91f.

Interactive preparation steps stopped before writing any joint files. All active work uses batch allocations. Allegro passed all four 20-update checks and the paired initialization and checkpoint checks. The final throttle is 16 per hand. Three early seed 105 tasks were requeued after lowering it and their startup files were preserved. Allegro has 16 running and four pending. Wuji and Sharpa are retargeting. Each hand's production runs depend on its fitted inputs and checks.

For updates 3–20 on Allegro, single-run IID and posture PCA measured about 11,959 and 12,034 transitions/s. Concurrent runs on one A40 measured 6,898 and 6,876 each. At those rates sharing would take about 81 hours per run, beyond the 72-hour limit. Kept one run per GPU. These short measurements are scheduling estimates. Check each hand's progress, GPU logs and timeout collector. A collector can launch one continuation per explicit time-limit failure with a saved checkpoint. This recovery path has not been exercised end to end. No performance comparison is available yet.

### A100 handoff · 2026-12-26 14:01:41 -0600

All 60 planned combinations already have A40 submissions. Before adding A100 jobs, decide whether to extend the seed set or move specific pending tasks. Check the live queue and run directories first. Confirm a moved task has left the original queue before launching its replacement. Keep interactive GPUs free and account for the 16 concurrent production slots per hand across sites. No A100 jobs have been submitted for this study.

| Hand | Preparation | Checks and gate | Production array | Verified status at handoff |
| --- | --- | --- | --- | --- |
| Allegro | [E021](experiment_logbook.md#e021) frozen inputs | 164668, 164669 | 164670 | Seeds 101–104 running, seed 105 queued. Latest progress rows spanned updates 480–760. Only update 0 research snapshots existed. |
| Wuji | 164666 | 164671, 164672 | 164673 | 94 of 408 recordings retargeted. All 20 production tasks waiting. |
| Sharpa | 164667 | 164674, 164675 | 164676 | 94 of 408 recordings retargeted. All 20 production tasks waiting. |

**Recreate the runnable checkout.** Apply the study's saved `changes.patch` once to clean parent revision `c6ddf22` and check out DPPO `fb6c91f`. The parent commit alone lacks the three-hand changes. See the machine-local notes for the study root. The [earlier A100 check](#a021) verified distributed DPPO. This study uses single-GPU recurrent PPO with a frozen exploration prior. Its A100 throughput remains unmeasured.

**Prepare each hand.** Follow the [server setup](../research/human_priors/README.md#moving-to-another-server) and regenerate both local launch plans with 3,072 environments. For Wuji and Sharpa prepare the [corrected hosts](../research/dextreme_hands/README.md#prepare-a-new-workspace) and export `HAND_WORK`. Transfer each hand's own `paired.npz`, `ema.pt`, `fit.json` and `validation.json` after validation. Only Allegro's four files were ready at handoff. For continuation also copy the matching full `update-N.pth` and adjacent `protocol.json` and follow the [resume instructions](../research/human_priors/README.md#extending-a-saved-run).

**First A100 batch check.** Use one 40 GB A100 per task with indices 0–3. Set `STUDY` to the prepared hand directory and `HAND` to `allegro`, `wuji` or `sharpa`. The repository's six-arm stage script uses different indices.

```bash
set -euo pipefail
arms=(IID EigenDExplore P DP)
arm=${arms[SLURM_ARRAY_TASK_ID]}
method=joint_absolute
if [[ $arm == EigenDExplore ]]; then method=eigendexplore; fi
python3 -m research.human_priors.launch "$STUDY/$method/launch.json" \
  "$STUDY/a100-smoke/$arm" "$arm" 101 20 --hand "$HAND" \
  --paired "$STUDY/paired.npz" --ema "$STUDY/ema.pt"
```

Run the study's saved four-arm `gate.py` with the simulator interpreter and arguments `"$STUDY/a100-smoke" 20`. Compare end-to-end transitions/s over updates 3–20 using `18 * 49152 / (seconds_20 - seconds_2)` from `progress.jsonl`. Record GPU utilization and peak device memory. Confirm wall time and available queue capacity before choosing production tasks. For a fresh production run use the assigned seed, a new directory and 40,691 updates.

<a id="a083"></a>

## A083 — 2026-12-26 13:10:20 -0600 — Extend human-prior PPO to three hands and two billion frames

Extended the [research launcher](../research/human_priors/README.md) to the corrected Wuji and Sharpa hosts, with 40,691 updates of 49,152 transitions and checkpoint continuation.

The [E021](experiment_logbook.md#e021) Allegro Eigen settings matched a regenerated upstream export byte for byte. The release package and assets match upstream a89b5f9. E021 trained fresh policies with 3,072 environments under a 20,360-update schedule. The released DeXtreme preset uses 16,384 environments. Keep E021 continuations separate from fresh 2B comparisons.

Both CPU examples and `python -m research.human_priors.noise` passed. The two new keypoint splits matched the Allegro 511,474 training and 66,710 validation windows. Two-update A40 DP checks passed for all hands after fixing a missing reset callback on Wuji. Only Allegro used a fitted diffusion prior. Wuji and Sharpa used randomly initialized U-Nets and temporary factors to check integration. Wuji EigenDExplore also passed. The maximum observed rollout likelihood ratio error was below 0.000012. The documented Allegro DP resume command with final update 10002 restored seed 101 at update 10000 and saved frame 491,618,304 with continuous learning-rate decay. Sampling and episode state restart.

Next, retarget and train the two hand-specific priors, run all six smoke arms per hand and time matched single-GPU pilots before choosing hardware. No production sweep or A100 benchmark was launched.

<a id="a082"></a>

## A082 — 2026-12-24 14:37:07 -0600 — Verify the completed human-prior training sweep

Verified the local training records for all 30 runs and published the [E021 training analysis](experiment_logbook.md#e021).

Each run had a 10,000-update completion marker, 500 consecutive performance windows and 11 checkpoint files with readable ZIP signatures. This checks file presence and format only. All 30 W&B finish markers were present and the publisher reported 43 finished runs including the replica, smoke tests and pilots. Slurm controller access failed and W&B API authentication verification failed during this audit. The analysis uses local logs.

Rebuild the figure from the checkout with `python3 docs/experiments/human-priors/report.py`. The [report](experiments/human-priors/README.md) describes the inputs and the next step, full-episode deterministic evaluation. No new training or evaluation was launched.

<a id="a081"></a>

## A081 — 2026-12-23 22:16:42 -0600 — Report mean poses per episode

The user requested that all cube reorientation performance reports use mean poses per episode and never use total poses reached as a score.

Recorded the rule in [AGENTS.md](../AGENTS.md) and the [Allegro study plan](human-priors-for-ppo-exploration.md). Verified that the [training summarizer](../research/ls6/performance.py) computes `goals_per_episode` over completed episodes, including zero-pose episodes. Keep training and evaluation separate and weight pooled means by episode count. Historical records and raw telemetry remain unchanged. Documentation complete.

<a id="a080"></a>

## A080 — 2026-12-23 22:12:48 -0600 — Move three queued PPO runs to interactive GPUs

Moved P seed 102 and DP and DT seed 105 to three idle interactive GPUs in the [Allegro sweep](#a076).

Removed only their pending Slurm tasks, then ran the frozen [core stage](../research/human_priors/stage.sh) with task indices 8, 28 and 29 on distinct A40s. The first launch failed before Python because the shell resolved an unexecutable env file. Calling /usr/bin/env explicitly fixed it. All three passed the first PPO update and the [publisher](#a077) registered 13 live runs. Ten core runs finished and seven remained pending. Verify completion markers before full-episode scoring.

<a id="a079"></a>

## A079 — 2026-12-23 11:49:38 -0600 — Publish the frozen Allegro priors privately

Published the [A078](#a078) inputs to a private Hugging Face model repository and pinned the verified revision in the [server handoff](../research/human_priors/HANDOFF.md).

Downloaded all four files with the handoff command into an empty directory and compared each byte-for-byte with the local original. The host CPU history check passed using the downloaded EMA. The bundle supports fresh PPO runs. It excludes training data, optimizer states and PPO checkpoints. Verify the destination simulator separately before training.

<a id="a078"></a>

## A078 — 2026-12-23 11:31:23 -0600 — Prepare the human priors for another server

Packaged the selected update-88,000 replica EMA, paired bases and fit and validation reports privately for fresh PPO runs following the [transfer guide](../research/human_priors/README.md).

The [A076](#a076) replica completed 100k updates. The launch scripts now prepare shared parents, preserve exclusive per-run creation and resolve input paths before changing directories. The [publisher](#a077) skips absent pretraining history on a new server. The pinned DPPO revision and the local checkout have identical model sources.

Verified the archive against the original files, ran the Gaussian and history checks with the selected EMA, checked shell syntax and built all six seed-102 commands with simulator execution mocked. The destination server still needs its own pinned installation, regenerated plans and smoke tests. No new training was launched for this handoff.

<a id="a077"></a>

## A077 — 2026-12-23 11:17:41 -0600 — Publish human-prior training histories to W&B

Backfilled [the human-prior study](#a076) and started live publication to [Weights & Biases](https://wandb.ai/maxrudolph/human-priors) without restarting PPO.

The host had tracking disabled. The [publisher](../research/human_priors/publish.py) joins performance and PPO diagnostics by update, polls every 30 seconds and discovers newly dispatched arms. Run `python -m research.human_priors.publish` with STUDY, WANDB_ENTITY and WANDB_PROJECT set in an authenticated W&B 0.22.3 environment. A file lock protects the active writer. The intended scope is one retrained U-Net, six smoke tests, six pilots and 30 core runs. Diagnostic retries and model files are excluded.

The first remote audit matched 3,702 rows across 23 runs, including all 724 completed-run rows. Live histories can lag the local files. Recheck the remaining 20 core runs as they start, including the seed-102 P retry. These curves report training metrics. Full-episode evaluation remains outstanding.

<a id="a076"></a>

## A076 — 2026-12-22 23:22:01 -0600 — Start the Allegro human exploration study

Launched a pose-only replica and queued conditional PPO training for the [six-arm study](human-priors-for-ppo-exploration.md) after numerical and simulator checks.

The [research adapter and commands](../research/human_priors/README.md) use the 408 original recording IDs from a larger retargeting archive. The seed-42 split recovered 347/61 recordings and 511,474/66,710 pose-only windows. The original [E001](experiment_logbook.md#e001) 82k EMA was unavailable locally. The user authorized retraining. Select the best validation EMA over 100k updates and record its actual step. Window counts do not establish identical retargeted angles.

Rank-four P/T retained 66.44%/61.23% of variance and scored 2.049/2.330 on held-out displacement alignment (IID 1, shuffled T 2.049, zero exclusions). Shuffling preserved posture covariance. True and shuffled T had mean squared subspace overlap 0.738. These are offline diagnostics.

The first IID check exposed different observation and target limits. Convert through radians. A provisional DT and the packaged EigenDExplore each ran two updates on 3,072 lanes. Initial actor tensors matched exactly. TF32 gave a 0.00325 EigenDExplore ratio error. Full float32 matrix multiplication reduced it to 0.00000763. The CPU Gaussian checks passed within 0.000002. The two debug runs shared the replica GPU and do not count toward the sweep.

At 23:24 CST the standalone P run completed two updates with ratio error 0.00000382. The [history check](../research/human_priors/check_history.py) passed with a provisional EMA, including staggered resets, five-tick cadence and common forecast draws. Replica training reached 13k updates. Validation, six smoke tests, a separate 2k seed-101 pilot and 30 fresh 10k runs are dependency-gated. Check each stage and its logs before retrying. Full-episode evaluation, paired analysis, compute comparison and follow-ups remain outstanding. No PPO performance conclusion yet.

<a id="a074"></a>

## A074 — 2026-12-22 23:06:11 -0600 — Plan posture and movement priors for PPO exploration

Added the [Allegro PPO exploration protocol](human-priors-for-ppo-exploration.md) to compare posture and displacement priors using matched PCA bases and the frozen [E001](experiment_logbook.md#e001) denoiser.

The design separates early stopping at inference from high-noise pretraining, motivated by [E020](experiment_logbook.md#e020). Verified the document links and checked covariance centering, trace normalization and zero-displacement handling on synthetic inputs. No training jobs were launched. Next verify the pose-only checkpoint and fit both bases on the same EgoStand windows.

<a id="a075"></a>

## A075 — 2026-12-22 16:26:27 -0600 — Madlad idea — Train only the final denoising step with PPO

Pretrain a diffusion policy with behavior cloning through the penultimate denoising step, then use PPO to learn the final step conditioned on the almost-denoised action.

In the four-step setup from [E020](experiment_logbook.md#e020), train steps 3, 2 and 1 with BC. One implementation would freeze those steps and give a separate stochastic PPO actor the observation and the resulting action proposal. The actor produces the action sent to the environment. Store the proposal with each rollout transition so PPO evaluates the old and new action probabilities against the same input.

The hypothesis is that PPO can learn the final correction while preserving the behavior learned from demonstrations. A useful first comparison would start from the same BC checkpoint and compare final-step PPO with updating all four steps as in [E019](experiment_logbook.md#e019), holding environment steps and evaluation seeds fixed. Should the actor predict the action directly or a residual around the proposal?

**Proposed only.** No training or evaluation was run.

<a id="a073"></a>

## A073 — 2026-12-22 10:58:00 -0600 — Compare diffusion BC across six hand directions

Recorded [E020](experiment_logbook.md#e020) by combining [E016–E018](experiment_logbook.md#e016) in a [pre-RL diffusion BC report](experiments/cross-hand/diffusion-bc.md) covering 600 transfers and shared target controls.

Ran `python3 docs/experiments/cross-hand/compare_bc.py` to verify three seed totals per policy and rebuild the figure and CSV. All eight quarter-split comparisons into Allegro or Wuji beat all four controls at 100k target examples. Sharpa target scores remain near zero. One training seed limits inference. Report complete. No jobs launched or resumed.

<a id="a072"></a>

## A072 — 2026-12-20 13:12:00 -0600 — Publish the DPPO handoff and experiment records

Pushed [E017–E019](experiment_logbook.md#e019), DPPO code and the seven-policy snapshot to main at `ec3747c`, then wrote the [next-agent handoff](experiments/cross-rl/HANDOFF.md).

At 13:11 CST, array 157665 had two active tasks and 36 pending. Tasks 5 and 6 reached updates 4,500 and 5,060. Seven complete evaluations remain in the report. The interactive reporting allocation had under four hours left. Next verify the refresh loop and live publishers, check native W&B logging on dispatch, and follow the handoff for the final audit. No new jobs were submitted. The existing submodule mismatch and unrelated audit and retargeting drafts remain local.

<a id="a071"></a>

## A071 — 2026-12-20 12:32:31 -0600 — Record BC controls, cross-hand transfer and interim DPPO

Added [E017](experiment_logbook.md#e017), [E018](experiment_logbook.md#e018) and [E019](experiment_logbook.md#e019) on main at `154c9c7` from the saved BC comparisons and seven complete DPPO evaluations.

The [paired plot](experiments/cross-rl/paired.png) compares the same three BC initializations before and after RL. All declined. Two tasks on 157665 were running and 36 pending. The snapshot and log changes are uncommitted. Next follow [A070](#a070) for live tracking, then refresh the snapshot and append a dated E019 update after the final audit.

<a id="a070"></a>

## A070 — 2026-12-20 12:29:11 -0600 — Restore W&B tracking for recurrent DPPO

All seven completed [A069](#a069) runs and both active runs are now visible in the [cross-rl-20261219 group](https://wandb.ai/maxrudolph/dppo/groups/cross-rl-20261219).

On main at `154c9c7`, the uncommitted [publisher](../research/ppo_bc/cross_rl_track.py) replays saved metrics with stable run IDs. The W&B API confirmed 311 training rows per finished run and matching three-seed pose totals. Live tasks 6 and 5 on array 157665 advanced remotely to updates 3180 and 2860. The 36 pending jobs retain queue position and source the updated environment. The [trainer](../research/ppo_bc/cross_rl.py) now logs directly when CROSS_WANDB_GROUP is set, and the [scorer](../research/dextreme_hands/score.py) resumes the same ID for evaluation after seed 505. Tested the SDK offline in the simulator environment with 311 rows and one evaluation. Training budgets and checkpoints are unchanged.

Next verify the first queued job online after dispatch. From the study root with its environment loaded, use `"$DEX_ENV/bin/python" code/research/ppo_bc/cross_rl_track.py runs/NAME` to replay a missing history only after confirming there is no active writer. The final rollout audit from A069 remains pending.

<a id="a069"></a>

## A069 — 2026-12-19 23:01:27 -0600 — Launch recurrent DPPO from cross-hand policies

Three production runs reached the first DPPO updates and 42 more entered Slurm for a six-direction test of retargeted pretraining.

The uncommitted [trainer](../research/ppo_bc/cross_rl.py) on main at `154c9c7` uses the [A068](#a068) actors and original [Allegro → Wuji](experiment_logbook.md#e016) models with DPPO at `fb6c91f`. For each direction and both mappings, compare direct initialization from 10M labels at full noise range or indices 1–3, and initialization after indices 1–3 plus 100k native samples at index 0. Random and 100k native-only BC for 20k or 40k updates are shared by target. Each of 45 runs uses seed 101, 6,144 updates of 16 ticks × 1,024 lanes (100,663,296 RL steps), two epochs, a fresh privileged critic, and all four DPPO transitions. All arms also receive 64 random-action calibration ticks. Direct transfer fills missing task-channel statistics from these observations. No target expert actions enter direct pretraining or RL. The simulator uses frozen final teacher ADR ranges and EMA. One training seed and the weak Sharpa teacher limit inference.

All three GPU pilots passed initial likelihood replay and gradient checks. A pilot checkpoint completed 1,024 post-startup episodes without censoring. The 42 input configurations matched their intended arms. The [launch script](../research/ppo_bc/cross_rl.slurm) uses a fresh study root and local environment notes. Array 157665 used `sbatch --array=0-1,3-8,10-18,20-44%13 code/research/ppo_bc/cross_rl.slurm`. Tasks 9, 19 and 2 run on existing allocations 152788, 152789 and 154266 respectively. Each job evaluates the final policy on 1,024 full episodes for each of 303, 404 and 505. No production rollout results yet.

Next inspect `squeue -j157665`, worker logs and `runs/*/metrics.jsonl`. Check for 45 complete markers and run `python3 code/research/ppo_bc/cross_rl_report.py . --final` from the study root. The [report](../research/ppo_bc/cross_rl_report.py) checks seed counts and returns paired differences in completed poses. No design decision is pending.

<a id="a068"></a>

## A068 — 2026-12-19 18:42:33 -0600 — Finish all five cross-hand sweeps and audit rollouts

All 500 transfers passed the rollout audit, with gains over both 40k scratch controls in all six quarter-split comparisons targeting Allegro or Wuji at each of 50k and 100k samples.

The [final report](experiments/cross-hand/README.md) completes [A067](#a067) on main after interim commit `56a6c6b`. Full-range pretraining followed by the same low-noise fine-tuning also won all twelve comparisons. Neither quarter-split mapping beat the stronger scratch model at 500k or 1M in these directions. Sharpa-target scores remained near zero.

The [batch worker](../research/ppo_bc/cross_worker.slurm) now requests 10 GB and 90 minutes instead of 16 GB and 135 minutes. Short array 157017 ran 24 Sharpa-target transfers with `--time=00:20:00 --array=0-23%4` and `--sharpa-transfer`. All passed. After it finished, array 156248 increased from 12 to 16 concurrent jobs. Training and evaluation settings stayed fixed.

From the run root in the local notes, `source ./env.sh` and `python3 code/research/ppo_bc/cross_report.py audited --final` reproduce the audit. All 588 tasks completed (40 source checkpoints, 48 new scratch and 500 transfers). With 24 reused Wuji controls and three teachers, all 1,725 seed records matched 575 totals and all 2,000 paired differences checked out. No study tasks remain.

<a id="a067"></a>

## A067 — 2026-12-19 01:03:36 -0600 — Run five new cross-hand transfer sweeps

All 40 source checkpoints completed for the five additional directions, with scratch and transfer rollouts still in progress.

Starting from main at `156fd9e`, the [queue](../research/ppo_bc/cross_study.py) extends [A065](#a065) and [A066](#a066) to Sharpa → Allegro, Sharpa → Wuji, Wuji → Allegro, Wuji → Sharpa and Allegro → Sharpa. The [mapper](../research/dextreme_hands/cross_hand.py) fits fingertips with continuity, optionally adding a shared joint-angle penalty. Array 156220 produced ten datasets of 10M usable pairs each. The first 512 original Allegro → Wuji rows agreed to within 1.2e-7 for both mappings.

With four DDPM steps numbered 0 through 3 from clean to noisy, pretrain on steps p through 3 and fine-tune on 0 through f−1. Use p=0 with f=1,2,3,4 and each p=1,2,3 with f=p or 4. Each stage has 20k updates at seed 101. The five target budgets are 25k, 50k, 100k, 500k and 1M. Compare against Gaussian and diffusion scratch at 20k and 40k updates, plus 5M and 10M at 20k only. Reuse all 24 Wuji controls. Score completed poses over 1,024 episodes per seed for 303, 404 and 505. The teachers scored 69,493 for Allegro, 98,773 for Wuji and only 5 for Sharpa. The Sharpa floor and single training seed limit interpretation.

At 01:03 CST, 31 of 48 new scratch tasks passed. Precreating shared directories resolved a failed Allegro 50k Gaussian 40k run on retry. Array 156248 and workers on 152788, 152789 and 154266 share claims. From the study root in the local notes, run `source ./env.sh`, `python3 monitor.py 0 588` and inspect `audit-loop.log`. Checkpoints live under `<source>-<target>/<mapping>/pre-<p>/` and `p<p>-f<f>/<samples>/lstm-d4/` within the same mapping directory. Next check worker failures and review the 500 transfer rows and 50 quarter splits after `python3 code/research/ppo_bc/cross_report.py audited --final` passes.

**2026-12-19 12:04:38 -0600 update.** The [interim report](experiments/cross-hand/README.md) includes 233/500 transfers, all 40 new scratch comparisons through 1M and 24 prior Wuji controls. Per-host extension caches resolved two incompatible simulator builds and both retries passed. All 900 seed records sum to the 300 reported totals including teachers. Both low-noise quarter fine-tuning conditions beat both matched controls at 50k and 100k for all six comparisons targeting Allegro and Wuji. Continue monitoring the remaining schedules and eight large scratch runs, then run the final audit.

<a id="a066"></a>

## A066 — 2026-12-18 12:32:08 -0600 — Match scratch Wuji training to Ambient’s 40,000 updates

Both 0.25-split Ambient mappings beat both 40k scratch methods at 50k and 100k target samples, and neither did at 25k, 500k or 1M.

On main at f462024 I trained ten new policies from scratch with the [E014](experiment_logbook.md#e014) configuration and one cosine decay over 40,000 updates. The [E016](experiment_logbook.md#e016) comparison uses 20k source and 20k target updates, with the three noisiest steps on Allegro and only the cleanest on Wuji. This matches update counts and nominal batch size. Scratch has twice the Wuji updates. Optimizer resets, per-update cost, shared source checkpoints and concurrent GPU use make elapsed times different. The [totals and training times](experiments/wuji-scratch40/comparison.csv) give training loop seconds per stage. The [chart](experiments/wuji-scratch40/rollouts.png) shows the 20k scratch baselines too. Eight of ten scratch scores fell with longer training. At 50k, 20k Gaussian still beat Ambient. At 100k, angle-penalized Ambient completed 6,486 poses against 4,252 for 40k diffusion and 5,344 for 40k Gaussian. Training seed 101 alone limits inference.

Ran one diffusion and one Gaussian process together per A40 in interactive allocations 152788 (100k, 50k, 25k), 152789 (500k) and 154266 (1M), each step using four CPUs and 22 GB. All six processes exited zero. With the E014 hand environment, BC_ROOT pointing at the completed scratch sweep, BC_REPO at the checkout and OUT a fresh shared directory, reproduce from the repository root for each method. TRANSFER points to the E016 sweep and REPORT to a results directory.

```bash
for method in diffusion gaussian; do
  bash research/ppo_bc/wuji_scratch40.sh "$method" 100000 50000 25000 500000 1000000
done
python3 research/ppo_bc/wuji_scratch40_report.py "$BC_ROOT" "$OUT" "$TRANSFER" "$REPORT"
python3 research/ppo_bc/wuji_scratch40_plot.py "$REPORT"
```

Verified all ten final checkpoints and finite actor tensors, exact subset intervals and configs differing only in step count. Checked the [seed scores](experiments/wuji-scratch40/per-seed.csv) against reward bonuses and simulator settings. All 30,720 new episodes across seeds 303, 404 and 505 finished before the cap. Study complete.

<a id="a065"></a>

## A065 — 2026-12-18 10:38:53 -0600 — Verify all 100 Wuji transfer policies in full rollouts

The 0.25 split with the joint-angle penalty beat scratch diffusion by 26.2% at 100k target pairs, while none of the 40 transfer runs at 500k or 1M beat scratch diffusion.

Completed [A064](#a064) and [E016](experiment_logbook.md#e016) on main based on b950a08. The second mapping verified all 10M labels, with mean pose and command spacing errors of 7.52 and 20.42 mm. Added idle interactive allocation 154266 for the final budget and canceled unused pending backfill tasks. The [study](experiments/wuji-transfer/README.md) gives reproduction commands, both mapping protocols, the [rollout matrix](experiments/wuji-transfer/rollouts.png), [totals](experiments/wuji-transfer/comparison.csv) and [per-seed scores](experiments/wuji-transfer/per-seed.csv). The [scratch sweep](experiment_logbook.md#e014) and [original mapping](experiment_logbook.md#e015) were reused.

Checked eight source checkpoints and 100 target checkpoints at update 20,000, matched the 100 sets of training intervals to scratch, and compared the 300 score files with their reach bonuses and CSV totals. All 307,200 evaluation episodes finished before the cap. Some workers repeated validation after a completed task, reusing existing seed files. Counted each configuration and seed once. Added a completion record inside the worker lock and tested duplicate claims and failure propagation with stubbed subprocesses. The frozen training, scoring and mapping code used for the runs is unchanged. One training seed per condition limits conclusions. A useful follow-up would compare matched 0.25 splits and low-noise-only scratch runs over independent training seeds at 50k and 100k.

<a id="a064"></a>

## A064 — 2026-12-18 00:00:38 -0600 — Launch Wuji transfer across noise cutoffs and two mappings

Launched a 100-policy diffusion transfer study with matched scratch comparisons from [E014](experiment_logbook.md#e014).

On main at b950a08, reused [E015](experiment_logbook.md#e015) and launched a second mapping of the same trajectories with a 12 mm/rad penalty toward reordered, limit-clipped Allegro angles in both fits. The original joint-origin, fingertip and continuity terms remain. Held-out command spacing MAE changed from 23.44 to 20.98 mm. Large jumps remain. Rebuild with the [A061](#a061) converter and [A062](#a062) builder using --angle-penalty 12 on both, a fresh output root and the same raw source directory. Job 155145 uses eight CPU workers and 12 GB.

The [source trainer](../research/ppo_bc/wuji_source.py) uses ten million labels, carries lane history, masks invalid times and the four missing action targets, and keeps absent task inputs zero. [Fine-tuning](../research/ppo_bc/recurrent.py) transfers actor weights, recomputes target statistics, restores all inputs and outputs, and starts a new optimizer. Each stage uses the E014 budget of 20,000 updates, seed 101. Four equally spaced bin centers represent diffusion time. Train source indices k through 3 for k in 0, 1, 2, 3. For each positive k train target indices 0 through k−1 or all four. For k=0 test all four possible prefix lengths. Each mapping uses the same five nested target sets from 25k through 1M. Test all four reverse steps on 1,024 complete post-startup episodes per seed 303, 404, 505. One training seed limits generalization claims. Transfer adds 20,000 updates relative to scratch.

CPU test 155146 passed two updates per stage and matched 25k intervals. The GPU pilot passed 40 updates per stage and one full 1,024-lane rollout. Replaced queued copies 155147 and 155149–155152 with interactive allocations 152788 and 152789 and backfill array 155158 (72 tasks, throttle 8, one GPU, two CPUs, 14 GB, 105 minutes per task). Four original-mapping source fits reached 20k. The first four 100k target fits started. Check mapping completion, worker exits and rollout counts next.

From the sweep root with the frozen code tree and env.sh defining the E014 environment, OUT, SOURCE and BC_ROOT, run python3 code/research/ppo_bc/wuji_worker.py --once to claim one pending task. The [worker](../research/ppo_bc/wuji_worker.py) locks each task and retries interruptions up to three attempts. See work/*.log and [the launcher](../research/ppo_bc/wuji_transfer.sh). Refresh comparison.csv and per-seed.csv with python3 code/research/ppo_bc/wuji_transfer_report.py "$OUT" "$BC_ROOT". The [report](../research/ppo_bc/wuji_transfer_report.py) reproduced zero differences when comparing scratch scores with themselves at all five sizes.

<a id="a063"></a>

## A063 — 2026-12-17 13:33:53 -0600 — Document the Allegro to Wuji mapping and dataset

Recorded [E015](experiment_logbook.md#e015) and the [joint-only retargeting protocol](experiments/allegro-wuji/README.md) covering [A059](#a059) through [A062](#a062).

On main based on `693fde0`, compared the collector, solver, converter and builder with the source snapshot from the 10M run. Checked the scripts for Python 3.8 syntax, verified the ten-file label total and weighted metrics, and checked logbook navigation and links. Reproduce the aggregate for each spacing metric by summing each file's mean times its usable count and dividing by the total in the [manifest](experiments/allegro-wuji/manifest.json). The [pilot measurements](experiments/allegro-wuji/comparison.jsonl) provide the other panel of the plot. Documentation is complete. Raw data and videos remain external.

<a id="a062"></a>

## A062 — 2026-12-17 13:10:06 -0600 — Retarget ten million Allegro training labels to Wuji

Verified exactly 10,000,000 usable Wuji training pairs across ten files with 32,652 separate validation labels from [A061](#a061).

On main at `693fde0` interactive allocation 151151, collected 1,024 ticks × 1,024 lanes on each seed 810–819 using the same frozen 1B Allegro training distribution and palm IK as the pilot. Excluded pilot training data because seed 810 overlaps. The [builder](../research/dextreme_hands/wuji_10m.py) partitions lanes across ten CPU workers and preserves temporal order. A 3,101-label validation slice matched the original states, commands and terminal flags exactly. Reopened all training tensors and counted the combined time and joint loss mask. The 10,014,720 retained rows include 14,720 masked rows for recurrent context or surplus final labels. Mean spacing errors were 7.90 mm for states and 22.82 mm for commands. Abrupt joint jumps persist.

Outputs and loading instructions are in `eigendexplore/allegro-wuji-10m-20261217` under the cluster artifact root. Use `train/manifest.json` and `valid.pt`. From the repository root with the A061 setup, PILOT set to the A061 directory and OUT a fresh path, reproduce with the following commands.

```bash
mkdir -p "$OUT"/{ext,source,train}
cp "$PILOT"/valid.{pt,json} "$OUT/"
source research/ppo_bc/hand_env.sh allegro "$OUT"
scripts="$BC_REPO/research/dextreme_hands"
for i in {0..9}; do
  python "$scripts/allegro_pairs.py" "$OUT/source" train --shard "$i" && touch "$OUT/source/train-$i.ready"
done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python "$scripts/wuji_10m.py" "$ALLEGRO_HOST/assets/urdf/kuka_allegro_description/allegro_v4_caps.urdf" "$WUJI_HOST/assets/wuji/hand.urdf" "$ALLEGRO_TEACHER" "$OUT" "$OUT/valid.pt"
```

Dataset preparation is complete. The scripts and log entry are uncommitted. No pretraining ran.

<a id="a061"></a>

## A061 — 2026-12-17 12:50:50 -0600 — Build joint-only Wuji pretraining pairs from the Allegro teacher

Generated 130,778 usable training labels and 32,652 held-out labels from Allegro under its own final PPO training distribution.

On main at `693fde0` on interactive allocation 151151, excluded the [fixed-play smoke data](#a055). The [kinematics pilot](#a059) matched all 27 checkpoint ranges and EMA 0.167425, but lacked commands. Fresh [collection](../research/dextreme_hands/allegro_pairs.py) used the vanilla 150974_0 teacher, the [training environment](../research/dextreme_hands/training_env.py), 1,024 simulator lanes at 30 Hz, and clipped recurrent mean commands. Saved the first 256 lanes × 512 ticks on seed 810 and 128 × 256 on seed 910. Both captures had zero discrepancy against the next observation's previous command.

The [converter](../research/dextreme_hands/wuji_pretrain.py) validates the source distribution against the checkpoint. It converts normalized actions to desired angles using Allegro simulator limits. Palm IK fits measured poses with a previous-pose penalty of 18 mm/rad and desired angles with a current-pose penalty of 12 mm/rad. Only joint data enter IK. Output uses Wuji joint order. The [A060](#a060) discontinuities remain a limitation. On training data 208 valid transitions had a mapped joint step above one radian, including 102 with a source step above 0.5 radians. Mean absolute scaled fingertip spacing errors were 7.87 mm for measured poses and 23.11 mm for command targets. Validation errors were 7.90 and 23.44 mm.

From the repository root with [A059](#a059) environment variables, point OUT to a fresh directory. Existing outputs are under `eigendexplore/allegro-wuji-pretrain-20261217`.

```bash
mkdir -p "$OUT/ext"
source research/ppo_bc/hand_env.sh allegro "$OUT"
scripts="$BC_REPO/research/dextreme_hands"
for split in train valid; do
  python "$scripts/allegro_pairs.py" "$OUT" "$split"
  OPENBLAS_NUM_THREADS=1 python "$scripts/wuji_pretrain.py" "$ALLEGRO_HOST/assets/urdf/kuka_allegro_description/allegro_v4_caps.urdf" "$WUJI_HOST/assets/wuji/hand.urdf" "$ALLEGRO_TEACHER" "$OUT/$split.npz" "$OUT/$split.pt"
done
```

The time-major tensor shards contain 58 inputs and 20 labels. Use `input_mask` to keep the 18 absent task fields zero, `valid` to omit post-terminal labels and `action_mask` to exclude the neutral little finger from the loss. The native [E014](experiment_logbook.md#e014) trainer needs a masked data path before fitting. Verified target order, ranges, previous-action alignment, masks and finite forward passes for both architectures. The pilot is complete and uncommitted. No optimizer steps ran.

<a id="a060"></a>

## A060 — 2026-12-17 10:18:36 -0600 — Compare three Allegro to Wuji mappings in synchronized video

Rendered the [A059](#a059) trajectories alongside direct joint transfer in two synchronized views using the simulator meshes and [offline renderer](../research/dextreme_hands/compare_hands.py).

On main at `693fde0` in interactive allocation 151151, used high-motion lanes 8 and 30 with no large source resets. The source panel uses a smaller display scale to fit the larger hand. All three Wuji panels share one scale. Per-frame errors compare six fingertip distances after hand-size scaling. At 4.00 s of lane 30 playback, the palm fit moves the last thumb joint by 2.0267 rad in one step. The finger fit does the same at 4.07 s. These are raw independent poses without smoothing or physics.

From the repository root with the A059 paths and simulator Python, set `OUT` to the pilot output directory and `VIDEO` to a fresh output directory. Use EGL, pyrender, trimesh, Pillow, Lato fonts and imageio-ffmpeg.

```bash
mkdir -p "$VIDEO"
args=(research/dextreme_hands/compare_hands.py "$ALLEGRO_HOST/assets/urdf/kuka_allegro_description/allegro_v4_caps.urdf" "$WUJI_HOST/assets/wuji/hand.urdf" "$OUT")
"$DEX_ENV/bin/python" "${args[@]}" "$VIDEO/lane08.mp4" --lane 8
"$DEX_ENV/bin/python" "${args[@]}" "$VIDEO/lane30-slow.mp4" --lane 30 --slow
```

Both H.264 files in `eigendexplore/allegro-wuji-fk-20261217/videos` decoded through all 256 frames at 1920×1080, at 30 and 15 fps respectively. Rendering is complete. The renderer and log entry are uncommitted.

<a id="a059"></a>

## A059 — 2026-12-17 09:40:05 -0600 — Map measured Allegro joint angles to Wuji using hand kinematics

A palm frame shared across four fingers preserved scaled fingertip spacing better than separate finger bases on 8,192 measured Allegro poses.

From the repository root on main at `693fde0`, used interactive allocation 151151 and the Allegro 150974_0 vanilla PPO checkpoint from [A055](#a055). The [capture script](../research/dextreme_hands/allegro_qpos.py) ran the frozen teacher with its training distribution and seed 810. Only joint names and measured angles from the first 32 lanes over 256 ticks went into the source file. The [offline mapping](../research/dextreme_hands/allegro_to_wuji.py) uses the two simulator URDFs and those joint angles. It has no object, goal, reward, action or contact input.

Both hands use a frame defined by the extended middle finger and index-to-ring knuckle line. The palm variant measures from the middle knuckle and scales by the ratio of middle finger lengths. The finger variant uses each finger's own base and length. Damped inverse kinematics fits two intermediate joint positions and the tip on each digit within Wuji joint limits. The little finger stays at zero. Direct transfer reorders the fingers and swaps the first two non-thumb joints before clipping.

Across the six fingertip pairs, mean absolute distance error relative to the scaled Allegro distances was 27.75 mm for direct transfer, 14.91 mm for separate anchors and 8.50 mm for the shared palm frame. At least one thumb joint reached a limit in 99.9% of palm fits. These correlated samples from one seed measure geometry only. No temporal smoothing, collision checks or policy evaluation were performed.

For reproduction set `BC_REPO`, `DEX_ENV`, `ALLEGRO_HOST`, `ALLEGRO_CONFIG`, `ALLEGRO_TEACHER` and `WUJI_HOST` per the [hand setup](paired-hand-bc.md#launch). Use a fresh absolute `OUT` directory. The original outputs are in the cluster artifact directory `eigendexplore/allegro-wuji-fk-20261217`.

```bash
mkdir -p "$OUT/ext"
source research/ppo_bc/hand_env.sh allegro "$OUT"
scripts="$BC_REPO/research/dextreme_hands"
python "$scripts/allegro_qpos.py" "$OUT/angles.npz"
for anchor in finger palm; do
  python "$scripts/allegro_to_wuji.py" \
    "$ALLEGRO_HOST/assets/urdf/kuka_allegro_description/allegro_v4_caps.urdf" \
    "$WUJI_HOST/assets/wuji/hand.urdf" "$OUT/angles.npz" "$OUT/$anchor.npz" --anchor "$anchor"
done | tee "$OUT/comparison.jsonl"
```

Verified both output shapes, joint order, all angle limits and neutral little finger. Sampled tip positions agreed with independent homogeneous transforms to 1e-6 mm. Pilot complete. The two new scripts and this entry are uncommitted.

<a id="a058"></a>

## A058 — 2026-12-16 19:03:17 -0600 — Verify and publish the Wuji BC learning curves

Compiled [14 students and the teacher across 45 seed evaluations](experiments/wuji-bc/README.md) from [A057](#a057) into [E014](experiment_logbook.md#e014).

The local run on allocation 151151 used the working copy based on `1a2d85b`. Verified 20,000 updates per policy, matched training intervals, finite scores, zero unfinished lanes and agreement between per-seed metrics and their means. The vanilla Wuji PPO teacher completed 98,773 poses across 3,072 full episodes (32.153 per episode). Diffusion BC completed the most poses at 10,000,000 training pairs (89,986 total, 29.292 per episode). Gaussian BC completed the most poses at 10,000,000 training pairs (94,801 total, 30.860 per episode). 0 of the 14 BC policies exceeded the teacher total.

From the repository root use `python3 research/ppo_bc/wuji_compare.py "$BC_ROOT"` with BC_ROOT pointing to the cluster artifact directory `eigendexplore/wuji-bc-training-20261216`. Checkpoints remain under `<method>/<samples>/lstm-d<depth>/checkpoint.pt`. The [single-GPU instructions](wuji-bc-data.md#single-gpu-execution) describe reproduction. Evaluation and compilation are complete.

<a id="a057"></a>

## A057 — 2026-12-16 13:22:31 -0600 — Restart the Wuji BC sweep with the final PPO training distribution

Restarted Wuji demonstration collection and teacher evaluation on interactive allocation 151151 after finding the distribution mismatch in [A056](#a056).

Stopped the earlier evaluator and publication watcher from [A054](#a054). Preserved their outputs separately. The new run uses the resolved task from 151078_0 and fixes all 27 ADR ranges and smoothing at the 1B checkpoint values while retaining boundary sampling and recurrent memory across resets. The 64-tick pilot on 1,024 lanes passed the recurrent stream check with mean absolute replay error 3.56e-8. The teacher uses mean commands, so W&B training scores with sampled actions remain a different measurement.

The [interactive protocol](wuji-bc-data.md#reproduction) runs all 14 new fits after data preparation in `eigendexplore/wuji-bc-training-20261216`. Run `bash research/ppo_bc/wuji_teacher.sh 303 404 505` in the same allocation. Collection, scoring and the local queue are active. Final results are pending.

<a id="a056"></a>

## A056 — 2026-12-16 13:10:23 -0600 — Compare full Wuji teacher episodes with the W&B training and evaluation metrics

The Wuji teacher completed 1,759 poses in 3,072 full first episodes (0.573 per episode), well below 9.033 per episode in the final training window of [151078 task 0](https://forge.coreweave.com/wandb/maxrudolph/dppo/runs/dex1b-corrected-151078-wuji-joint_absolute-101).

On main at `1a2d85b` with the ongoing [A054](#a054) changes, ran the [teacher comparison](wuji-bc-data.md#vanilla-ppo-comparison) in allocation 151151. Seeds 303, 404 and 505 completed 675, 579 and 505 poses with no unfinished lanes. W&B history steps 1018 and 1019 separate training from capped seed 202 evaluation (0.420 poses). Both log positive reach bonuses. Unlike [A040](#a040), lifting the cap cannot account for the gap. For each training shard, find the first terminated or timeout row per lane and sum goal labels through that row, then repeat through at most 480 ticks. Across seeds 810–812 the same first episodes completed 948 poses by 480 ticks and 1,413 by native termination.

Compared checkpoint `env_state` with the fixed play preset. Action smoothing was 0.167425 in training versus 0.1878 at play. Fixed play uses broader randomization, including action latency up to 2.337 versus 0.3. Training samples Gaussian commands and keeps actor memory across resets. Evaluation scores the clipped mean from fresh recurrent state and limits consecutive goals to 30 versus 50. These effects have not been isolated. The publication watcher includes the full teacher results alongside the students. Next check the remaining 5M and 10M evaluations.

<a id="a054"></a>

## A054 — 2026-12-16 11:36:30 -0600 — Move the 14 Wuji BC fits to one A40 and measure paired training time

Started the [A053 sweep](#a053) in pairs on allocation 151151 with the [local launcher](../research/ppo_bc/wuji_local.sh), keeping the original data and training protocol.

The pending jobs 152723, 152726 and 152727 were cancelled before starting. The local run uses the working copy snapshot from main at `5a44692` with uncommitted BC changes. The collector finished all three training shards and the validation shard with zero maximum last-action error. The separate 40-update 10M smoke run and all seven nesting checks passed. The 25k fits started together at 11:36:16 with identical interval files. The first 1,000 updates took 10.63 s for diffusion and 10.13 s for Gaussian, projecting about 3.5 minutes per pair before loading, saving and evaluation. This is a timing estimate only.

From the private `eigendexplore/wuji-bc-scale-20261216` directory run `bash check.sh` for all 14 states and latest metrics. The tmux session is `tmux -L wuji-bc-local attach -t scale`. The [single-GPU protocol](wuji-bc-data.md#single-gpu-execution) runs all fits before evaluation. The next check is for 14 trained markers, then 14 complete markers and both CSVs and the plot. Check `local.log` and `local/<method>-<samples>.log` if a stage fails.

<a id="a053"></a>

## A053 — 2026-12-16 11:24:29 -0600 — Launch a Wuji-only data sweep for four-step diffusion and Gaussian BC

Submitted a [14-policy comparison](wuji-bc-data.md) using only demonstrations from the corrected [Wuji PPO teacher](#a048) on main at `5a44692` with uncommitted [A055](#a055) and sweep changes.

Interactive allocation 151151 started collection. Slurm 152723 checks data and the 10M path, 152726 trains and evaluates with at most seven simultaneous tasks, and 152727 aggregates results. Each GPU task requests one A40, four CPUs and 20 GiB, with one hour for preparation and two hours per student. Pending diffusion-only jobs 152724 and 152725 were replaced before starting. Tasks 0–6 use four-step diffusion and 7–13 use diagonal Gaussian likelihood. Both use the same nested 25k, 50k, 100k, 500k, 1M, 5M and 10M labels, 20,000 updates and training seed 101.

Both 100-update sampler checks covered all 25,000 usable labels on the short Wuji shard. The Gaussian loss matched PyTorch Normal, all 20 log scales changed and deterministic mean restoration passed. The first production shard contained 4,194,304 transitions and had zero action alignment error. A 1M subset contained 3,885 additional context rows. Temporary test inputs verified both report series, 14 summary rows and 42 seed rows. No production scores yet.

In the private artifact directory `eigendexplore/wuji-bc-scale-20261216`, run `bash check.sh`. The code snapshot, `env.sh`, `collect.log`, `train-152726_<index>.log` and per-method checkpoints are there. For a fresh repeat source the environment, export a new BC_ROOT and follow the [reproduction steps](wuji-bc-data.md#reproduction). Next verify `subsets.json`, all 14 completion markers and the generated comparison.

<a id="a055"></a>

## A055 — 2026-12-16 10:59:24 -0600 — Prepare paired Wuji and Allegro behavior cloning from 1B vanilla PPO

Prepared a [four-student comparison](paired-hand-bc.md) of direct recurrent BC and one-step recurrent diffusion BC using the corrected [Wuji 151078 task 0](#a048) and stock [Allegro 150974](#a047) vanilla teachers.

On main at `5a44692`, working tree changes adapt the collector, recurrent widths, reset checks and scorer to both hands. The [launcher](../research/ppo_bc/hands.slurm) keeps fixed play settings throughout and uses separate datasets. Both final seed 101 teachers have 1,000,734,720 frames. The prior [Allegro distillation](ppo-distillation.md) used different weights.

On allocation 151151, collected 64 ticks on 1,024 lanes per hand with seed 810. Both shards had zero next-action discrepancy. Teacher replay mean absolute errors were 4.37e-8 for Wuji and 6.40e-8 for Allegro. Both students per hand ran two optimizer steps and passed reconstruction and stream checks. The diffusion smoke checkpoints completed seed 303 first-episode scoring. The replay check reused the smoke data, so none of these checks estimates generalization.

The cluster artifact directory `eigendexplore/bc-hands-20261216` contains the local environment, joint orders and smoke logs. No production jobs were submitted. For a full comparison run `bash submit.sh` in that directory, then check the audit, held-out metrics and three evaluation seeds per policy.

<a id="a051"></a>

## A051 — 2026-12-15 22:50:04 -0600 — Queue two more three-billion-step PPO seeds for each DeXtreme hand and exploration method

Submitted 12 fresh policies on main at `12d00c1`, pairing seeds 102 and 103 across both exploration methods and all three hands.

Slurm array `152074` runs indices 0–5 for seed 102 and 6–11 for 103. Each block pairs Wuji, Sharpa and Allegro in that order, even indices joint_absolute and odd indices eigendexplore. Reused the corrected [A048](#a048) hosts and settings from [E008](experiment_logbook.md#e008) and the original [A047](#a047) Allegro pose and asset. Allegro uses ten EgoSuite directions scaled by the simulator URDF half ranges, Wuji and Sharpa nine each. Each stage requests one A40, four CPUs, 12 GiB and 60 hours, with at most 12 concurrent policies.

The 72-hour partition limit can be shorter than training. Each task in array `152075` depends on its matching first task succeeding and resumes the 1,500,119,040-frame checkpoint with saved ADR parameters. Both stages use the full 61,040-epoch linear schedule, 3,072 environments and 16 ticks per rollout for 3,000,238,080 total transitions. The second host offsets its simulation clock by 976,640 physics frames. Episodes and partial return statistics restart at the boundary.

In the private cluster artifact directory `eigendexplore/dex3b-20261215`, run `bash check.sh online` to inspect Slurm, performance rows and W&B group `dex3b-152074`. Logs use `<array>_<index>.log`, checkpoints use `runs/<hand>-<method>-<seed>-152074-<a or b>/nn/`. For a fresh replacement of one failed policy run `bash submit.sh INDEX` with the numeric index. The launcher and settings are local to that directory. Existing unrelated DPPO and audit changes were left alone.

The unused pilot job 152071 was cancelled while pending. On allocation 151151 the Allegro EigenDExplore pilot restored the epoch 2 checkpoint including ADR, advanced to epoch 4 and passed seed 202 evaluation on 1,024 lanes at 196,608 frames. This short check used the unshifted host. At 22:51 CST all 12 first stages awaited priority and all 12 continuations awaited dependencies. Next check the first production windows and verify final `evaluation_complete` markers after training.

<a id="a050"></a>

## A050 — 2026-12-15 11:30:52 -0600 — Backfill the Allegro distillation experiments and replay examples

Recorded [E009](experiment_logbook.md#e009) through [E013](experiment_logbook.md#e013) using the original A038–A042 timestamps and preserved the [E005](experiment_logbook.md#e005) screen with a dated follow-up.

Recomputed the means from the score tables and extracted goal counts through first termination or 600 ticks from the seed-303 captures. Run `python research/ppo_bc/plot_logbook.py` to rebuild the five figures. The [full evaluation](experiment_logbook.md#e012) is the comparison for sustained performance. Further training seeds would help assess the rankings. No new training or evaluation runs were needed.

<a id="a049"></a>

## A049 — 2026-12-15 11:23:23 -0600 — Reconcile the hand experiments and Allegro distillation records

Merged the hand experiments from `56b6d69` with the Allegro distillation and replay records from `69f715c` on main.

The remote entries kept A038 through A042. The five overlapping hand entries moved to A044 through A048 in chronological order. A037, A043 and [E006](experiment_logbook.md#e006) through [E008](experiment_logbook.md#e008) kept their IDs. The [local retrieval attempt](#a046) predates the [teacher and student videos](#a042). Checked both parent histories, timestamps, tables of contents, local links and plots. No training jobs changed.

<a id="a043"></a>

## A043 — 2026-12-15 11:16:17 -0600 — Archive hand training scripts and matched experiment snapshots

Archived the [research scripts](../research/dextreme_hands/README.md) and logged [original contacts](experiment_logbook.md#e006), [frozen probes](experiment_logbook.md#e007) and [paired training](experiment_logbook.md#e008) on main from `c6b1171`.

Rebuilt from cached pinned assets in a temporary workspace. Both URDFs, four simulator task files, exported Eigen settings and metadata matched the running copies byte for byte. Reproduced all plots from the CSV, checked Python and Bash syntax and validated logbook links. The portable launcher requires a compatible pysdf installation. The cluster jobs used an isolated import workaround. No new GPU runs were launched for this archive. The pre-existing DPPO checkout, audit files and retargeting handoff remain separate.

At the December 15 snapshot all seven jobs were active. Check `sacct -X -j 150804,150974,151078 -o JobID,State,Elapsed` and the evaluation files described in [A044](#a044), [A047](#a047) and [A048](#a048) before reporting final results.

<a id="a042"></a>

## A042 — 2026-12-15 11:15:15 -0600 — Render the PPO teacher and all distilled policies

The [video index](ppo-distillation/videos/README.md) contains a synchronized six-policy comparison and 27 individual clips for the teacher and every [A041](#a041) student setting.

The recording script replayed the frozen policies with simulator seed 303, capturing the first 64 lanes for 600 control ticks. The renderer uses measured poses and scales at 30 Hz. The comparison shows two selected lanes, including early terminations. The individual videos also show a long example. Use the [complete scores](ppo-distillation/full.md) for quantitative comparisons. FFmpeg decoded all 17,400 frames, and visual checks covered target placement, goal counters and held terminal frames. See the [recording commands](ppo-distillation/videos/README.md#reproduction) to repeat the capture.

<a id="a041"></a>

## A041 — 2026-12-15 11:01:28 -0600 — Reevaluate all distilled policies through native termination

All 17 BC checkpoints completed 26 execution settings across three simulator seeds with 79,872 student episodes and zero truncations.

The [results and reproduction commands](ppo-distillation/full.md) use the [A040 teacher audit](#a040) as reference. The highest mean return came from recurrent one-step diffusion (4,561.37), followed by recurrent four-step diffusion (4,359.92). The teacher averaged 4,326.56, recurrent two-step diffusion 4,106.06 and recurrent direct BC 4,072.24. The best feedforward student averaged 1,785.36. Replanning each tick gave the highest return for all five multi-target checkpoints. The [per-seed scores](ppo-distillation/full-seeds.csv) show substantial variation. More training seeds are needed to assess the ranking.

The shared scorer and student CLI support `--full` and retain their historical defaults. All 78 student scores and three teacher scores passed the [report checks](../research/ppo_bc/report_full.py), including reward decomposition, native termination and goal counts. The original capped outputs remain separate. No weights changed.

<a id="a040"></a>

## A040 — 2026-12-15 10:30:07 -0600 — Trace the PPO training and evaluation return gap

The 480-tick cutoff explains the low teacher return in [A039](#a039), with [the same trajectories](ppo-distillation/teacher-duration.csv) averaging 1,276.73 at the cutoff and 4,326.56 through termination.

Verified the final TensorBoard reward (4,241.04), episode length (1,154.03), teacher identity and saved action smoothing (0.167425). For the [audit](ppo-distillation.md#interpreting-episode-return), run the teacher branch of [repeat.sh](../research/ppo_bc/repeat.sh) in a fresh directory with a private copy of [score_1b.py](../research/ls6/score_1b.py) setting the cap to 12,000 and recording cumulative totals every 480 ticks and at completion. All lanes finished by 3,840 ticks and reward component checks passed. The original scorer and student evaluations are unchanged. Full-episode student comparisons remain open.

<a id="a039"></a>

## A039 — 2026-12-15 10:21:35 -0600 — Compare direct and diffusion BC with the PPO recurrent architecture

Direct BC reached 67.15% success and diffusion students reached 66.80–67.19% using the PPO teacher’s recurrent action architecture on the [original demonstration split](experiment_logbook.md#e005).

The [matched comparison and commands](ppo-distillation.md#matched-recurrent-policies) extend [A038](#a038) with four 5,205,008-parameter actors trained from identical initialization on the same 40,415,546 targets over 20,000 updates. Teacher replay MAE was 5.58e-8. Recurrent reset checks passed and all checkpoints completed validation on 1,047,558 commands. The [scores](ppo-distillation/recurrent.csv) cover seeds 303, 404 and 505 and reuse the teacher evaluations. Diffusion conditions the same layers with fixed additive action and time inputs. One training seed and simulator variation limit ranking. Additional paired training seeds would help distinguish small differences.

<a id="a038"></a>

## A038 — 2026-12-15 10:11:34 -0600 — Distill the Allegro PPO teacher into a deterministic MLP

Direct BC achieved 55.27% success across 3,072 follow-up episodes using the [same PPO demonstrations](experiment_logbook.md#e005) as the one-step diffusion student (54.52%).

The [training and evaluation commands](ppo-distillation.md#direct-behavior-cloning) reproduce the 16-frame, single-target MLP with 20,000 updates and training seed 101. The [four simulator results](ppo-distillation/direct.csv) include a separate seed-202 screen (545/1,024). The saved model matched the diffusion run's normalization exactly, produced deterministic bounded commands after reload and reached validation MAE 0.1896. Run `bash run.sh 0 check` from `research/ppo_bc` to repeat the passing window, gradient, actor and suffix checks. Initial observations varied slightly across runs at common seeds. Additional training seeds would help resolve the small success difference. This feedforward baseline leaves the teacher's recurrent architecture untested as a BC student.

<a id="a048"></a>

## A048 — 2026-12-14 23:02:06 -0600 — Launch paired vanilla and EigenDExplore PPO on corrected Wuji and Sharpa hosts

Started four fresh recurrent PPO runs with the targeted palm exclusions from [A047](#a047), leaving the previous policies and hosts unchanged.

Slurm array `151078` in task order runs [Wuji joint_absolute](https://forge.coreweave.com/wandb/maxrudolph/dppo/runs/dex1b-corrected-151078-wuji-joint_absolute-101), [Wuji eigendexplore](https://forge.coreweave.com/wandb/maxrudolph/dppo/runs/dex1b-corrected-151078-wuji-eigendexplore-101), [Sharpa joint_absolute](https://forge.coreweave.com/wandb/maxrudolph/dppo/runs/dex1b-corrected-151078-sharpa-joint_absolute-101), [Sharpa eigendexplore](https://forge.coreweave.com/wandb/maxrudolph/dppo/runs/dex1b-corrected-151078-sharpa-eigendexplore-101). Both arms use absolute joint targets, seed 101, 3,072 environments, 16 ticks per rollout and 20,360 epochs (1,000,734,720 steps per policy). The saved simulator configs match within each pair except for run names. Each isolated host excludes only the [diagnosed pairs](dextreme-hand-diagnostics.md), four on Wuji and one on Sharpa.

Exported nine EgoSuite directions per hand in simulator joint order and half-range units, including the Sharpa permutation. EigenDExplore uses spectrum power 1, initial IID sigma and Eigen RMS of sqrt(0.5), and zero temporal correlation. On allocation 147754 both 98,304-step pilots saved matching bases, updated all nine log scales and loaded for deterministic evaluation on 1,024 lanes with seed 202. These checks establish integration only.

In the private `eigendexplore/embodiments-20261214/corrected-ppo` directory, use `bash check.sh 151078` for status and `bash submit.sh` for a fresh replicate. The directory contains `prepare.py`, the isolated hosts, settings and evaluation scripts. Checkpoints are scheduled every 400 epochs in `runs/<hand>-<method>-151078/nn/`. At 23:05:40 -0600 all four were running. The first 983,040-step W&B rows matched local performance measurements and included finite actor loss, critic loss and KL. No performance conclusion yet.

<a id="a047"></a>

## A047 — 2026-12-14 17:53:47 -0600 — Isolate hand self-collisions and launch a local Allegro PPO control

Isolated palm contacts that block Wuji finger flexion and Sharpa thumb motion, and started a fresh [Allegro PPO control](https://forge.coreweave.com/wandb/maxrudolph/dppo/runs/dex1b-150974-allegro-joint-absolute-101) for [A044](#a044).

See the [diagnostic report and rerun instructions](dextreme-hand-diagnostics.md). Allocation 147754 ran the frozen-policy and scripted probes on private host copies using the [A045](#a045) checkpoints. Two seeds showed better Wuji retention with four collision exclusions but no consistent improvement in goal progress. Sharpa thumb tracking improved in isolation without a clear retention gain. The 203 selective probe failed saving its output and was replaced with corrected runs. A broad source substitution in the first cube probe was caught before analysis and corrected for 206b and 207. No training job received collision changes.

At main `c6b1171` launched `150974_0` with the original Allegro asset and pose, native absolute mapping, 3,072 lanes, 16 ticks, seed 101, 20,360 epochs and the same tracker group as Wuji and Sharpa. Verified the saved training configurations and matched the first 983,040-step W&B row to local metrics. Use `bash check.sh` and `tracking/bin/python verify_wandb.py 150974` in the private `eigendexplore/embodiments-20261214/allegro-control` directory. Checkpoints will appear in `runs/allegro-150974/nn/` every 400 epochs. Only use `bash submit.sh` for an independent rerun. All three jobs remain active. Compare the new control at epoch 4,000 when available.

<a id="a046"></a>

## A046 — 2026-12-14 17:44:33 -0600 — Prepare retrieval and replay of the billion-step Allegro teacher

Prepared a replay launcher for the [A036](#a036) Allegro teacher, pending authenticated access to its LS6 checkpoint.

The [collection manifest](ppo-distillation/dataset.json) identifies epoch 20,360, 1,000,734,720 frames and the expected SHA-256. The original W&B run retains history only. No matching checkpoint was found in the local run directories or on Drive. In the private [A045](#a045) artifact directory, run `bash teacher/run.sh` in an authenticated terminal or pass the checkpoint path as the first argument. The launcher tries the shared LS6 work directory via Vista, verifies the file and renders four lanes at seed 202. Checked syntax, rejection of an incorrect file and the renderer with a local 199M trajectory. TACC requires interactive authentication. The download and the 1B replay remain unverified.

<a id="a045"></a>

## A045 — 2026-12-14 17:39:26 -0600 — Render Allegro, Wuji and Sharpa PPO replays near 200M steps

Rendered a comparison and three individual videos from simulator states for the [Wuji and Sharpa runs](#a044) and a local Allegro PPO control.

Used the two epoch 4,000 checkpoints from array 150804 (196,608,000 steps) and epoch 3,040 from the local 4,096-lane Allegro run `long-20261213` (199,229,440 steps). The original LS6 teacher checkpoint from [A036](#a036) was unavailable locally. Ran frozen recurrent PPO at seed 202 with fixed play ADR and EMA 0.1878. Saved 360 ticks from 384 lanes per hand. Selected lanes 4, 375, 1 and 3 for examples of rotation, goal changes and drops. These selections cannot estimate success rates. The simulation stops contributing frames at each lane's first terminal event.

In the private artifact folder `eigendexplore/embodiments-20261214/videos`, see `README.md` for environment variables, `comparison.mp4` and the three hand-named MP4s. With the saved trajectories, run `env/bin/python movie.py` followed by `env/bin/python verify.py` in a copy of the folder. Verified pose finiteness, unit quaternions and decoding of all four 842-frame videos at 30 Hz. Completed without modifying either trainer.

<a id="a044"></a>

## A044 — 2026-12-14 12:27:02 -0600 — Restart Wuji and Sharpa PPO with online W&B tracking

Stopped the local-only [A037](#a037) jobs at the user's request and restarted both policies from zero with online W&B tracking required before PPO starts.

Slurm cancelled array 150801 after 6 minutes 23 seconds. The original performance and TensorBoard logs remain in the private `eigendexplore/embodiments-20261214` directory. Array 150804 uses the same seed, settings and step budget. Both tasks started on separate A40s on node 002. The private `logged.py` launcher creates [Wuji 150804_0](https://forge.coreweave.com/wandb/maxrudolph/dppo/runs/dex1b-150804-wuji-joint-absolute-101) and [Sharpa 150804_1](https://forge.coreweave.com/wandb/maxrudolph/dppo/runs/dex1b-150804-sharpa-joint-absolute-101) under `maxrudolph/dppo`, group `dex1b-150804`. It uses [the shared tracker](../research/ls6/track_1b.py) to join training statistics with PPO diagnostics every 983,040 transitions. Final fixed-play metrics go under `eval/`. Checkpoints stay on the cluster.

From the artifact directory run `bash check.sh` and `tracking/bin/python verify_wandb.py 150804`. Use `runs/<hand>-150804/nn/` for checkpoints and `<hand>-150804/evaluation.json` for final scores. At 12:32 CST the W&B API returned both 983,040-step rows. All shared performance fields matched the local files within numerical tolerance. Actor loss, central critic loss and KL were finite. The local trackers reached three windows for Wuji and two for Sharpa. Explicit W&B steps can buffer the latest row until the next log call. Training continues and final scoring is pending.

<a id="a037"></a>

## A037 — 2026-12-14 12:19:52 -0600 — Train billion-step DeXtreme PPO policies on Wuji and Sharpa

Launched two recurrent joint-absolute PPO runs from scratch on the DeXtreme cube task, matching the [Allegro teacher](#a036) budget of 20,360 epochs × 3,072 lanes × 16 ticks = 1,000,734,720 transitions per hand.

Used main at `c6b1171`, seed 101 and private copies of the release-patched IsaacGymEnvs `aeed298` host in the cluster artifact directory `eigendexplore/embodiments-20261214`. The public preset remains Allegro-only. Used the right-hand URDF revisions from the [Wuji](../src/action_bench/assets/wuji/retarget.json) and [Sharpa](../src/action_bench/assets/sharpa/retarget.json) recipes. Adapted native joint scaling, ADR noise dimensions, palm and five fingertip handles, and wrist orientation. The cube starts 85 mm along negative world Y and 68 mm above the wrist before randomization. Clamped the zero reference to joint limits and retained the host actuator gains and effort setting. These settings have no hardware calibration. The simulator orders in `host-*/joint_order.json` govern actions and joint observations. No Eigen basis or DPPO initialization is involved.

Cancelled pending pilot array 150800 and ran the checks in interactive allocation 147754. A shared Triton cache required a newer glibc, so each run now compiles in its own directory. Both simulators loaded 26 collision shapes and five distal sensors. Wuji has 20 actions and 58 actor inputs. Sharpa has 22 and 62.

Both 983,040-step pilots saved checkpoints. After adding the simulator environment’s Ninja executable to the scoring path, strict restore and reward checks passed. In 1,024 fixed-play episodes each, Wuji reached a goal twice and Sharpa once. These are pipeline checks only.

Production array `150801_0` (Wuji) and `150801_1` (Sharpa) started on separate A40s. Both wrote finite metrics through at least 983,040 transitions by 12:22 CST. From the artifact directory use `bash check.sh` for status and `bash submit.sh` only for a fresh reproduction. The launcher, source revisions, simulator adaptations, logs and scoring scripts are archived there. Each job saves every 400 epochs under `runs/<hand>-150801/nn/` and scores epoch 20,360 using seed 202, fixed play settings and 1,024 first episodes capped at 480 ticks. Check `<hand>-150801/evaluation.json` and the `evaluation_complete` marker before claiming completion. Training metrics retain repeated terminal flags. The pre-existing DPPO checkout at `fb6c91f`, audit files and retargeting handoff were untouched.

<a id="a052"></a>

## A052 — 2026-12-14 11:48:39 -0600 — Resume DeXtreme research after PPO distillation

The [PPO distillation study](experiment_logbook.md#e005) is complete through frozen evaluation, and integrating its students into RL training remains open.

**Where to resume.** Commit `c6b1171` contains the [guide](ppo-distillation.md), scoring code and [results on fresh simulator seeds](ppo-distillation/followup.csv). See [A036](#a036) for validation. Verified that four demonstration files and 12 student checkpoints remain on cluster storage. See the local instructions for the artifact lookup. The existing scratch horizon and Slurm edits remain separate from that commit.

**Proposed next comparison.** Use `h16-d2-p1` (50.49% frozen success) to compare training only the final transition with training both, starting from the same checkpoint. The one-step student scored 54.52% and provides a control. No student has received RL updates. The [loader](../research/ppo_bc/student.py) reconstructs the actors. The RL collector still needs the same normalized 16-frame history, per-lane reset handling and 30 Hz replanning. Before training, reproduce the frozen score through the integrated path, verify rollout likelihoods with [check_saved.py](../research/ppo_bc/check_saved.py), and retain shared evaluation metrics and logging cadence.

**Other embodiments.** Wuji and Shadow Hand were discussed as possible extensions. No port or new training run was started. The current expert data and actor dimensions are specific to Allegro.

<a id="a036"></a>

## A036 — 2026-12-14 11:34:59 -0600 — Collect PPO demonstrations and compare frozen diffusion students

Distilled the final vanilla PPO checkpoint into 12 diffusion MLPs and scored 21 execution settings on DeXtreme after [A034](#a034). See [E005](experiment_logbook.md#e005) for the results.

Collected 12,582,912 training transitions and 1,048,576 held-out transitions in allocation 3673069. Each action matched the next observation’s command field. Ran four groups of three students, one per A100, for 20,000 BC updates each. See the [guide, results and reproduction commands](ppo-distillation.md) and [per-run W&B links](ppo-distillation/scores.csv). Verified 12 training histories and 33 evaluations against W&B. The repeat wrapper stopped during a logging edit. Completed the remaining four-step evaluations separately and checked every result.

On [three fresh evaluation seeds](ppo-distillation/followup.csv) with 3,072 episodes per policy, the teacher reached 66.76% success. With 16 frames and 30 Hz replanning, one, two and four denoising steps reached 54.52%, 50.49% and 44.79% respectively. A single training seed limits generalization. The two-step actor supports a final-step versus full-chain comparison. All saved policies passed action equivalence and rollout likelihood checks under the tested suffixes. No RL fine-tuning or batch submissions were performed.

<a id="a035"></a>

## A035 — 2026-12-14 10:44:02 -0600 — Consolidate DPPO research documentation in EigenDExplore

Moved the [dexterous training guide](dexterous-dppo.md) and all 30 DPPO agent records into this documentation tree.

The [scratch experiment](experiment_logbook.md#e003) and [horizon comparison](experiment_logbook.md#e004) already contained the two DPPO studies. Verified identical plot and scratch data files, preserved the historical identifiers and redirected submodule documentation links. Future entries use the shared sequence. The migration leaves training and submission code unchanged.

<a id="a034"></a>

## A034 — 2026-12-13 19:08:13 -0600 — Diagnose saturation and two-action execution in scratch DPPO

Direct prediction restored command variation after [A033](#a033), but the best observed DPPO success count was four in 5,120 episodes versus 27 for vanilla PPO and 19 for EigenDExplore. See [E004](experiment_logbook.md#e004) for the completed comparison.

Completed 12 short checks and seven 98,304,000-step scratch MLP runs in private copies on two interactive nodes, with three A100s per full run. Verified all 19 training histories and regular evaluation success rates against W&B. The [comparison and diagnostic plots](dextreme-horizons/README.md) include the earlier control checkpoints, the five additional evaluation seeds and the [W&B links](dextreme-horizons/verified.csv). Reproduce the figure with `cd docs/dextreme-horizons && python figure.py`.

With two predictions, executing both produced 72.5% of command variance from even–odd differences. Replanning every tick gave 3.9%. Averaging the pair at evaluation reduced variability with similar mean return. Successes were sparse and training used one seed. See [DPPO A030](#dppo-a030) for the loss check. Array 3675198 and its staged sources were untouched.

<a id="dppo-a030"></a>

## DPPO-A030 — 2026-12-13 19:08:13 -0600 — Test clean prediction and masked joint likelihoods on DeXtreme

Private scratch MLP trials following [DPPO-A029](#dppo-a029) restored observation-dependent commands while leaving a large gap in reorientation success. See [E004](experiment_logbook.md#e004) for the completed comparison.

Compared noise, direct and velocity predictions with hard and smooth limiting. The final comparison used four denoising steps, direct prediction, normalized actor observations, a noise floor of 1, simulator clipping and a joint likelihood ratio over executed targets. The private diagnostic `PYTHONPATH=chunks/source/research/dppo python verify-chunks.py` matched rollout likelihoods and checked that changing a cancelled target density left the ratio unchanged. The two-action run used eight decisions and a minibatch of 512 per rank versus 16 and 1,024 for one action. Both used 64 updates per 49,152 simulator steps.

At 98,304,000 steps, predicting two and executing one scored four successes in 5,120 fresh episodes. Executing both scored two and 72.5% of command variance was associated with tick parity. A single training seed limits inference. See [A034](#a034) and its companion report for replay tests and run links. No changes were promoted to the queued trainer.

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

<a id="dppo-a029"></a>

## DPPO-A029 — 2026-12-13 12:08:11 -0600 — Make scratch prediction length and optimizer batch size independent

Extended [DPPO-A028](#dppo-a028) with separate prediction and execution settings, rollout diagnostics and distributed checks.

The locally modified [scratch trainer](dexterous-dppo.md#train-chunked-dextreme-policies-from-scratch) rejects execution beyond prediction length and U-Net lengths incompatible with its downsampling. Tested a one-target MLP and four-target U-Net at one executed target per 30 Hz tick. Each completed 98,304 transitions across three A100s in two rollouts, with 640 optimizer steps and zero skipped targets. Approximate KL was much smaller for MLP than U-Net. Two rollouts do not establish which policy learns better. A synthetic test verified that canceled targets receive zero direct likelihood gradient.

<a id="a030"></a>

## A030 — 2026-12-13 10:30:56 -0600 — Record scratch DPPO validation and sweep design

Recorded [the scratch comparison](experiment_logbook.md#e003) from saved simulator metrics, performance windows and evaluation JSON for [A029](#a029).

Verified three synchronized ranks, 1,024 environments per rank and offline W&B logging. The two eight-target checkpoints each scored zero successes. The other execution lengths have synthetic coverage. Added a [collaborator guide](../research/ls6/README.md) covering the comparison, staging, submission and matched evaluation. No new training was launched while documenting the checks.

<a id="dppo-a028"></a>

## DPPO-A028 — 2026-12-13 10:30:56 -0600 — Record scratch DPPO validation and sweep design

Recorded [the scratch comparison](experiment_logbook.md#e003) from saved simulator metrics, performance windows and evaluation JSON for [DPPO-A027](#dppo-a027).

Verified three synchronized ranks, 1,024 environments per rank and offline W&B logging. The two eight-target checkpoints each scored zero successes. The other execution lengths have synthetic coverage. No new training was launched while documenting the checks.

<a id="a029"></a>

## A029 — 2026-12-13 10:23:07 -0600 — Stage the 30 Hz DeXtreme scratch execution comparison

Following [A028](#a028), prioritized scratch training over pretrained execution experiments. The [eight-task array](../research/ls6/scratch.slurm) crosses U-Net and MLP with 1, 2, 4 and 8 executed targets. Each target lasts one control tick. All 20 denoising transitions train from random weights. Seed 101, 3,072 lanes on three GPUs, 16 ticks per rollout, 100 performance windows and 98,304,000 transitions per condition. [Comparison notes](../research/ls6/comparison.md) explain the observation and trainable depth differences from the EgoStand runs.

Verified the staged commands and synthetic updates for all eight cases. Both eight-target runs completed 983,040 real simulator transitions with synchronized ranks and offline W&B checks. A shorter one-target MLP debug run ended at the incomplete logging window guard after two updates. The full-window checks satisfied that guard. No batch job submitted. The separate pretrained stage remains unchanged.

<a id="dppo-a027"></a>

## DPPO-A027 — 2026-12-13 10:23:07 -0600 — Train chunked DeXtreme denoisers directly from task observations

Extended [DPPO-A026](#dppo-a026) with [scratch training](dexterous-dppo.md) for a 16-target U-Net and eight-target MLP. Both use the current native policy observation, a privileged critic, normalized joint targets and 20 trainable denoising transitions. The [CLI](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/script/train_dexterous.py) rejects external weights, demonstrations, human priors, invalid lengths and holds longer than one tick. Saved timing and model metadata in scratch_model.json for evaluation.

Verified the rejection cases and one synthetic update for each architecture at 1, 2, 4 and 8 executed targets. Both eight-target policies completed 20 distributed updates on three GPUs with finite checkpoints, matched environment-step totals and synchronized parameters after the first minibatch.

<a id="a028"></a>

## A028 — 2026-12-13 10:05:46 -0600 — Match DPPO replanning to the DeXtreme control clock

Following [A027](#a027), changed the [launcher](../research/ls6/compare1b.sh) to execute one predicted target per decision. The default replans every tick instead of every 40 ticks. A five-tick hold preserves the 6 Hz demonstration cadence. The two schedules use 16 and four decisions per rollout respectively. Both report the same performance metrics every 983,040 transitions. Tracking and scoring read each run’s saved timing.

Staged a separate [four-task pilot](../research/ls6/horizons.slurm) for both pretrained architectures and rates at seed 101 and depth five. The 98,304,000-step budget matches the first regular PPO evaluation. No submission or changes to the running billion-step sweep. Verified all four schedules on three A100s. The 30 Hz MLP and 6 Hz U-Net completed one logging window, offline W&B checks and 1,024-lane evaluations. Both scored zero successes at this early checkpoint. See [comparison details](../research/ls6/comparison.md).

<a id="dppo-a026"></a>

## DPPO-A026 — 2026-12-13 10:05:46 -0600 — Separate prediction length from DeXtreme execution time

Following [DPPO-A025](#dppo-a025), preserved the pretrained prediction lengths and 6 Hz pose history while changing the default BC execution to one target for one 30 Hz tick. The [trainer](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/script/train_dexterous.py) accepts a five-tick hold and checks multi-target timing against the pretrained spacing. The [collector](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/env/dexterous_dppo.py) clears stale commands after termination within a hold and discounts rewards and GAE using 0.998 and 0.95 per control tick. Raw performance totals remain undiscounted.

Checked reset masking and discounting with synthetic lanes and trained both architectures at both rates on three GPUs. The 30 Hz MLP and 6 Hz U-Net reached 983,040 transitions in 20 and 16 updates respectively. Both checkpoints loaded and ran through evaluation. See [timing notes](dexterous-dppo.md).

<a id="a027"></a>

## A027 — 2026-12-12 18:20:30 -0600 — Align DeXtreme training performance and logging intervals

Added a shared [training recorder](../research/ls6/performance.py) to the [A022](#a022) launcher for future PPO and DPPO runs.

The [training protocol](../research/ls6/comparison.md#training-performance) uses 983,040 transitions per point, counting every completed episode in each window. Native optimization diagnostics remain separate. The initial check exposed an extra tick during ADR reset and duplicated terminal goal counts. The [wrapper](../research/ls6/train_measured.py) excludes setup steps and both algorithms count native reach bonuses. See [DPPO A025](#dppo-a025). Existing histories retain their original sampling windows. Use the [A026](#a026) scores for legacy comparisons.

Verified the single-process and distributed fixtures, two 983,040-step windows each from IID PPO, EigenDExplore PPO and DPPO with offline W&B replay, and a two-rank DPPO rollout with 12,710 completions and nine goals. Checked the launch commands for all twelve conditions without submitting new training jobs. The shared staged launcher applies to subsequent starts, including the queued diffusion conditions.

<a id="dppo-a025"></a>

## DPPO-A025 — 2026-12-12 18:20:30 -0600 — Count native reach bonuses across rollout boundaries

Corrected the [DPPO-A024](#dppo-a024) goal counter after a simulator check exposed duplicate cumulative objectives during deferred ADR resets.

The [collector](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/env/dexterous_dppo.py) now carries per-lane reach bonus counts across updates and clears them after recording a completion. An initial single-GPU check recorded 18 cumulative goals for nine actual bonuses. A fresh two-rank check with two 1,024-environment shards and 12 decisions per rank matched the shared training observer on 12,710 completed episodes and nine goals in 983,040 environment steps. Training rewards and loss calculations are unchanged. Historical metrics were left intact.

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

The ten seed-101 DPPO runs pair the 6 Hz U-Net and MLP with the final 1, 2, 5, 10 or 20 denoising transitions. Each runs 1,018 updates on three GPUs. The eleventh task runs IID and EigenDExplore PPO from scratch on separate GPUs for 20,360 epochs each. All twelve budgets equal 1,000,734,720 simulator steps. The launch dry run checked all twelve configurations. Both [PPO checks](../research/ls6/check_ppo.sh) saved three-epoch checkpoints. See [DPPO-A024](#dppo-a024) for the single-step fix.

<a id="dppo-a024"></a>

## DPPO-A024 — 2026-12-12 15:32:22 -0600 — Fix single-step clipping and track completed goals

The one-step U-Net check produced a nonfinite loss. The [PPO loss](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/model/diffusion/diffusion_ppo.py) now uses the configured clip coefficient directly for one transition and interpolates only for longer chains. The [collector](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/env/dexterous_dppo.py) aggregates the terminal objective across ranks and reports goals per completed episode.

Short DeXtreme checks passed at depths one and twenty for both 6 Hz architectures and five for the U-Net. The single-GPU U-Net depth-one rerun finished two updates at 163,840 simulator steps with finite weights and all 200 matched actor tensors changed from the EMA. The staged comparison uses the patched source. No full run was submitted.

<a id="a021"></a>

## A021 — 2026-12-12 15:15:33 -0600 — Verify real DeXtreme fine-tuning on three A100s

Installed and registered Isaac Gym Preview 4 and verified the [A020](#a020) U-Net pilot in the real DeXtreme ADR cube simulator.

**Checks**. Ran [verify.sh](../research/ls6/verify.sh) with the 71,000-step EMA checkpoint, seed 101, five trainable denoising steps and 1,024 environments per GPU. The two short updates completed 491,520 simulator ticks. A separate check used the [pilot configuration](../research/ls6/finetune.slurm) with eight rollout decisions and one iteration, recording 983,040 ticks in 31.44 training seconds. Both runs reported matching actor and critic weights on three ranks. Actor and critic tensors were finite, and all 200 shared pretrained actor tensors changed. The optional FBX importer was unavailable. The URDF task ran without reported PhysX capacity errors.

**Scope**. Both checks started from the same BC checkpoint. Logs and checkpoints are preserved on private storage. See [DPPO-A023](#dppo-a023). No batch job was submitted. These checks establish execution and parameter updates only.

<a id="dppo-a023"></a>

## DPPO-A023 — 2026-12-12 15:15:33 -0600 — Validate real distributed DeXtreme updates from 6 Hz BC

Verified the [DPPO-A022](#dppo-a022) adapter with GPU PhysX and NCCL on three 40 GB A100s using the 6 Hz U-Net.

**Replay**. Use the [distributed launcher](dexterous-dppo.md#size-a-dextreme-run) with three ranks, a joint-absolute bundle for 1,024 environments per rank and the 71,000-step EMA. Pass `--task dextreme --basis joint --seed 101 --ft-denoising-steps 5 --rollout-steps 2 --iterations 2` with the installation record, bundle, BC checkpoint, BC source and fresh output. Repeat in a separate directory with eight rollout steps and one iteration. The runs completed 491,520 and 983,040 simulator ticks respectively. Both passed cross-rank verification, saved finite actor and critic parameters, and changed every shared pretrained actor tensor. These brief checks do not measure learning progress.

<a id="a020"></a>

## A020 — 2026-12-12 15:05:00 -0600 — Integrate 6 Hz DPPO and prepare a DeXtreme pilot

Applied the [6 Hz changes](../research/ls6/6hz.patch) from [A019](#a019) to the active DPPO worktree at 14b0cf7 and verified the training path with synthetic observations.

**Checks**. All three selected BC models completed two mock updates on CUDA. The U-Net also passed a three-process CPU gradient synchronization check. Checkpoints had finite actor and critic parameters, with changed actor weights. See [DPPO-A022](#dppo-a022) for reproduction.

**Pilot**. The [simulator check](../research/ls6/verify.sh) and [batch script](../research/ls6/finetune.slurm) use three A100s, 1,024 environments per rank, seed 101 and the final five denoising steps. Each decision executes eight targets at five ticks each. The U-Net predicts 16 positions using the eight-target pretrained weights as in [A015](#a015). The ten-iteration pilot targets 9,830,400 simulator ticks. Isaac Gym Preview 4 is missing. No simulator training or submission took place. The larger noise comparison remains separate.

<a id="dppo-a022"></a>

## DPPO-A022 — 2026-12-12 15:05:00 -0600 — Verify 6 Hz EgoStand actors in the synchronized trainer

The local DeXtreme adapter now accepts 6 Hz and 10 Hz BC checkpoints with four poses and either zero or four previous targets.

**Timing**. For [DPPO-A021](#dppo-a021) the 30 Hz controller now holds a target for five ticks at 6 Hz or three ticks at 10 Hz. Derive history sizes and spacing from this stride and omit previous commands for pose-only policies. The checkpoint source checks and prediction and execution horizons remain in place.

**Verification**. With Python 3.8 and torch 2.4.1, run `python -m script.train_dexterous --task dextreme --mock --device cuda:0 --basis joint --bc-source "$bc_source" --bc-checkpoint "$checkpoint" --ft-denoising-steps 5 --num-envs 8 --rollout-steps 2 --iterations 2 --output "$fresh"` separately for the U-Net, pose-only U-Net and MLP. Each completed 1,280 synthetic ticks, changed actor weights and saved finite parameters. Repeating the U-Net check on CPU with three torchrun processes verified shared actor and critic weights. Real simulator and NCCL checks remain outstanding.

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

**Source sync**. Fast-forwarded to d7500be and initialized [the DPPO submodule](../research/dppo) at 14b0cf7 as in [A016](#a016). Kept the original training sources for resume. The [incoming adapter](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/env/egostand_bc.py) expects 10 Hz. A separate local patch passed 6 Hz checkpoint loading, history indexing and forward checks for all three networks with five 30 Hz ticks per target. The pin remains unchanged. Archived the earlier independent trainer prototype outside the checkout. No RL jobs were submitted. The full simulator integration and comparisons remain open.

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

<a id="dppo-a021"></a>

## DPPO-A021 — 2026-12-12 12:00:37 -0600 — Execute Transport action chunks in the DeXtreme BC sweep

The DeXtreme BC sweep now uses DPPO Transport horizons, predicting and executing eight MLP targets or predicting 16 U-Net targets and executing the first eight.

**Timing and resets**. Each 10 Hz target spans three 30 Hz control ticks. The collector replans after 24 ticks (0.8 s), sums rewards through the first terminal or timeout and masks unused targets in the likelihood. Reset lanes receive zero normalized commands until the next decision. Metrics include these simulator ticks. The U-Net reuses the eight-target temporal convolution weights at length 16. It has no 16-target pretraining result. The adapter records both horizons in `bc_model.json`.

**Status**. Replaced all eight pending tasks of array 148498 with array 148508. Each task retains 65,536 environments, seed 101 and the 24-hour training budget. Eight decisions per rollout limit memory for the longer chains. The synchronized scratch run 148497 and separate 6 Hz pipeline are unchanged.

**Checks**. In local artifact directory `dppo-chunks-20261212`, `test.py` checks command order, duration and mixed resets, and `mask.py` checks likelihood masking and gradients. All eight mock combinations completed two iterations. The simulator checks `sim-u` (FT20) and `sim-m` (FT5) used 4,096 environments with `--rollout-steps 2 --iterations 2`, each recording 16,384 decisions and 393,216 ticks. The `cap-u.log` FT20 probe completed one 65,536-environment rollout and ten optimizer updates with 2,155 MiB free after collection. No long-run stability or learning conclusion yet. The launch used `bash production/submit.sh` followed by `scontrol release 148508`. Reproduction requires a fresh output directory and logging IDs.

See [DPPO-A020](#dppo-a020) for distributed training and the [adapter documentation](dexterous-dppo.md#initialize-dextreme-from-egostand-joint-pose-bc) for the preset links.

<a id="a014"></a>

## A014 — 2026-12-12 11:45:30 -0600 — Replace the DeXtreme jobs with synchronized DPPO and larger batches

The DPPO checkout now addresses the [A013](#a013) gradient synchronization and redundant inference findings while leaving [A012](#a012) action timing open.

Both ranks in CPU tests matched after each of six updates. The original and optimized samplers produced identical chains on all eight CPU test cases. The collector executes the first of eight targets at each control tick. The standard DPPO trainer uses task-specific action counts. Neither the 6 Hz pipeline nor the four-GPU job was changed. [DPPO-A020](#dppo-a020) records the implementation and checks.

**Replacement jobs**. Preserved the old checkpoints and metrics, cancelled job 145867 and array 148452, and started fresh from seed 101. Baseline 148497 verified identical actor and critic parameters across all eight ranks after the first optimizer step. The first iteration recorded 8,388,608 steps in 141.42 seconds (59,318 aggregate steps per second, including first-iteration startup). Sweep 148498 has eight tasks (MLP and U-Net, 5/10/15/20 trainable steps) pending on priority. Each GPU uses 65,536 environments, the largest tested power of two. The baseline has 524,288 total environments and a 258,000-second training budget within the three-day allocation. The sweep retains 86,400 seconds of training per task with an hour of scheduling overhead reserved for startup and shutdown.

**Evidence and reproduction**. In local artifact directory `dppo-performance-20261212`, `m64/metrics.jsonl` records 1,048,576 steps in 130.86 seconds on one A40 at FT20. The FT20 U-Net probe in `u64.log` completed a 16-tick rollout and ten Adam updates, with 13,345 MiB free after rollout. This does not establish an exact memory ceiling or sustained throughput. For reproduction use the frozen source and inputs under `production/` with a fresh output directory and distinct logging IDs. The original launch commands were `bash submit.sh baseline` and `bash submit.sh sweep`, followed by `scontrol release` on each returned ID after validation.

<a id="dppo-a020"></a>

## DPPO-A020 — 2026-12-12 11:45:30 -0600 — Synchronize DPPO gradients and scale the DeXtreme rollout

Fixed distributed actor and critic updates and reduced diffusion inference and rollout memory for the [DPPO-A019](#dppo-a019) sweep.

**Correction to [DPPO-A016](#dppo-a016)**. The eight-GPU snapshot used by job 145867 defined gradient averaging without invoking it. Its metrics pool independent policies and only rank zero saved weights. The updated [trainer](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/env/dexterous_dppo.py) averages gradients before clipping and verifies identical weights across ranks after the first update.

**Rollouts**. The [sampler](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/model/diffusion/diffusion_vpg.py) selects one actor per timestep and returns likelihoods for the executed action from the same evaluation. Preallocated buffers avoid full-chain concatenation. The [PPO loss](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/model/diffusion/diffusion_ppo.py) skips the unit discount and computes other discounts on device. Action execution stays at one of eight targets for the BC sweep. The launcher reads the environment count from the bundle. See [sizing instructions](dexterous-dppo.md#size-a-dextreme-run).

**Verification**. Two Gloo ranks with distinct rollout seeds matched actor and critic weights exactly across six Adam steps for baseline, MLP and U-Net mock runs. Reproduce the baseline with `OMP_NUM_THREADS=1 python -m torch.distributed.run --standalone --nproc_per_node=2 -m script.train_dexterous --mock --task dextreme --basis joint --iterations 3 --output "$fresh"`. In local artifact directory `dppo-performance-20261212`, use `test_sync.py` in place of `-m script.train_dexterous` for every-step checks. With DPPO and the prior sweep's bc-source on PYTHONPATH, run `python check.py "$old_sweep"` and `python extra.py "$old_sweep"`. All eight configurations matched original chains exactly on CPU. Maximum absolute likelihood difference in log space was 3.34e-6. DDIM and DDPM losses and actor gradients matched for discounts 1 and 0.9.

**Capacity**. On separate A40s, 16,384-environment FT20 probes with 16 rollout steps and 1,024-row minibatches completed one iteration in 34.39 s (MLP) and 204.76 s (U-Net) before the final rollout storage changes. These are single-iteration capacity checks. The large batch changes PPO updates per rollout. No conclusions about learning quality.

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

<a id="dppo-a019"></a>

## DPPO-A019 — 2026-12-10 13:28:53 -0600 — Submit the five-million-step DeXtreme sweep

Replaced the queued DeXtreme pilot retries with a full eight-configuration sweep targeting just over five million environment steps per run.

**Configuration**. Both architectures start from their 10,000-step BC checkpoints with all 20 denoising steps sampled and PPO updates on the final 5, 10, 15, or 20. Each run uses 128 environments, 16 control ticks per rollout, and 2,442 PPO iterations, totaling 5,001,216 environment steps. Checkpoints are saved every 50 iterations. The completed 204,800-step pilots in [DPPO-A018](#dppo-a018) remain available separately.

**Jobs**. Array `146340` requests one GPU, two CPUs, 8 GiB RAM, and a 16-hour limit per task. It has no array throttle and is restricted to the two nodes known to load the installed PySDF. All eight tasks have live W&B logging configured in the `dppo` project. Metrics and job logs use the dataset directory's `dextreme-dppo-10k/denoising-sweep-5m/` path.

**2026-12-10 13:36:27 -0600 update**. The user requested a 24-hour GPU training budget instead of a fixed environment-step target. All eight pending tasks in array `146340` were superseded by array `146345`. Each new task uses one GPU and live W&B logging. The trainer uses a wall-clock stop of 86,400 seconds with no iteration limit. Slurm allows 30 additional minutes for setup and final checkpointing and sync. The wall-clock-only stop was verified in a CPU mock run. Outputs use `denoising-sweep-24h/`.

<a id="dppo-a018"></a>

## DPPO-A018 — 2026-12-10 10:28:01 -0600 — Sweep the PPO denoising suffix length

Submitted eight DeXtreme jobs that preserve the 20-step EgoStand BC schedule and vary which final denoising steps PPO updates.

**Design**. Both the U-Net and MLP initialize from their 10,000-step EMA checkpoints. The suffix lengths are 5, 10, 15, and 20. Earlier reverse steps run through the frozen actor. Each configuration uses seed 101, 128 environments, 16 control ticks per rollout, and 100 PPO iterations. All runs use the joint-absolute hand controller.

**Jobs and validation**. Array `146276` is throttled to one task, which requests one GPU, two CPUs, 16 GiB RAM and 2.5 hours. Each task rebuilds the Isaac Gym extension in node-local scratch and must pass a three-environment smoke test before starting its main run. CPU mock updates passed for U-Net with 5 and MLP with 15 fine-tuned steps. The array uses a snapshot of the code and writes checkpoints and metrics under the local `dextreme-dppo-10k/denoising-sweep/` artifact directory. This sweep supersedes the held two-arm launch in [DPPO-A017](#dppo-a017).

**2026-12-10 10:29:44 -0600 update**. Removed the array concurrency throttle at the user’s direction. Each task still requests one GPU.

**2026-12-10 10:41:12 -0600 update**. Six tasks failed before training because their nodes' glibc was older than the installed PySDF requires. Retry array `146286` runs those configurations on the two compatible nodes, Slurm nodes 001 and 003. Each retry streams its training JSONL to the W&B `dppo` project using a separate Python environment. Each run writes its URL to `wandb-url.txt`. Tested the logger offline with a recorded metrics row.

<a id="dppo-a017"></a>

## DPPO-A017 — 2026-12-10 10:21:01 -0600 — Initialize DeXtreme DPPO from EgoStand diffusion BC

Added an opt-in DeXtreme warm start for both 10,000-step EgoStand diffusion BC checkpoints and queued sequential one-GPU fine-tuning.

**Implementation**. The adapter loads EMA weights and preserves the eight-target chunk and 20-step cosine schedule. Measured hand poses and previous commands are converted between the two Allegro layouts and limit conventions through radians. PPO executes the first joint target and fine-tunes all denoising steps. A zero-initialized task adapter accepts native actor observations. The from-scratch pilot still uses four denoising steps. See [DeXtreme setup](dexterous-dppo.md#initialize-dextreme-from-egostand-joint-pose-bc).

**Validation**. Both CPU mock runs completed an update. Initial GPU attempts exposed a cached Isaac Gym C++ runtime mismatch and a GPU likelihood comparison discrepancy for U-Net. The serial smoke rebuilds the Isaac Gym extension on the compute node and uses FP32 for warm-start likelihood comparisons.

**Jobs**. Serial smoke `146271` precedes serial fine-tuning `146272`. Each job requests one GPU total. Fine-tuning uses 128 environments, 16 environment steps per rollout, 100 PPO iterations per checkpoint, and seed 101. The local EgoStand artifact directory holds the `dextreme-dppo-10k/` job scripts, logs, and checkpoints.

<a id="a007"></a>

## A007 — 2026-12-10 10:05:17 -0600 — Resume both diffusion policies to 100,000 steps

Submitted checkpoint-resumed continuation jobs for both full-data diffusion BC policies to reach 100,000 total optimizer steps.

**Configuration**. Continuations restore the model, EMA, optimizer, and sampling RNG states at step 10,000 and retain the original manifest, hyperparameters, and evaluation split. The new `diffusion-bc/full-100k/` run directory preserves the prior `full/` outputs. Verified that both checkpoint configurations match the current training files and full manifest. See [A006](#a006) for the 10,000-step comparison.

**Jobs**. U-Net `146259` and DPPO MLP `146261` use two CPUs and 4 GiB each. W&B sync jobs `146260` and `146262` depend on their respective training jobs. Job `146263` depends on both models and renders held-out trajectory comparisons. The commands are in local `research/diffusion_bc/continue.slurm`.

<a id="a006"></a>

## A006 — 2026-12-10 09:57:44 -0600 — Compare full EgoStand diffusion BC runs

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

## A005 — 2026-12-10 09:16:29 -0600 — Set up repository documentation conventions

Adopted the Research Logbooks conventions from `agent-skills` in the repository instructions and made both logbooks discoverable.

**Deliverables**. [Maintenance rules](../AGENTS.md#research-documentation), [README links](../README.md#research-logbooks), and [experiment logbook](experiment_logbook.md).

**Validation**. Checked local documentation links, stable anchors, entry IDs, and table-of-contents coverage.

<a id="a004"></a>

## A004 — 2026-12-09 23:42:31 -0600 — Train joint-pose diffusion BC with DPPO backbones

Implemented joint-pose diffusion BC, tested both requested DPPO backbones on converted EgoStand data, and queued longer comparisons.

**Scope**. Predict eight right-Allegro target poses from four past observations at 10 Hz. Historical kinematic reference targets serve as optional previous-action proxies. The separate task adapter is reserved for later supervised conditioning. PPO and environment integration are follow-up work.

**Work and decisions**. The denoisers use the local DPPO state `Unet1D` and default `DiffusionMLP`, revision `b97707ba7ea689bd6d29cd14af12602c038c05b4`. Both use a 20-step cosine schedule, EMA, and the same source-episode split. Optional inputs add features to the existing backbone state vector. The initial frozen snapshot has 6,514 train windows from 12 recordings and 869 held-out windows from two recordings.

**Deliverables**. Training and inference commands (`research/diffusion_bc/README.md`), denoiser and conditioning adapters (`research/diffusion_bc/policy.py`), training driver (`research/diffusion_bc/train.py`), and overnight wrapper (`research/diffusion_bc/overnight.slurm`). Checkpoints and metrics are under `diffusion-bc/` in the external dataset directory.

**Validation**. Slurm smoke array `145970` completed forward/backward passes, EMA evaluation and checkpoint writes for both models. A separate 100-step check produced held-out sampled MAE of 0.615 rad for U-Net and 0.625 rad for MLP with previous-target inputs, against 0.176 rad for the hold-last baseline. The small comparison is an implementation test. Checkpoint inference returned bounded eight-step predictions, and the freshly attached task encoder preserved fixed-seed output.

**Jobs**. Snapshot training array `145971` runs 5,000 steps per backbone on two CPUs and 4 GiB RAM per job. Report job `145975` writes the model comparison when the array ends. After retarget coverage audit `145941`, job `145972` freezes the full audited manifest. Full-data training array `145973` runs 10,000 steps per backbone with report job `145976`. All job IDs and logs live in the run directory.

<a id="a003"></a>

## A003 — 2026-12-09 23:23:07 -0600 — Launch full EgoStand retargeting

Submitted the approved full EgoStand run for all 408 recordings and both hands with the validated pilot configuration.

**Work and decisions**. Slurm smoke job `145939` processes a 156-frame recording on both hands with the production environment. After it succeeds, array `145940` runs 48 UUID-based CPU shards, at most 16 concurrently, with two CPUs, 4 GiB RAM and seven hours per task. Each worker retries once through the existing caches after a processing failure. Audit job `145941` runs after the array and compares saved trajectories and validation logs against every expected valid source-hand segment. It writes coverage and quality rejection totals to `audit.json`.

**Deliverables**. Slurm wrapper (`research/egosuite_allegro/full_run.slurm`) and coverage audit (`research/egosuite_allegro/audit_run.py`). The run uses the dataset root's `full-retarget/` directory. It holds hashes of the submitted code, the Slurm job IDs, per-shard logs and outputs. The per-shard output names follow the workflow documentation (`research/egosuite_allegro/README.md`).

**Validation**. Submission validated against the existing 408 source quality sidecars. The first smoke job, `145934`, failed because compute nodes used a different system Python. The first array was cancelled by its dependency and its audit was cancelled. The replacement jobs point to a shared Python 3.12.10 runtime and the pilot’s pinned dependencies. The replacement smoke completed both 156-frame sequences on slurm-node-011 with no frame rejections. Mean Allegro landmark errors were 6.94 mm for the right hand and 6.82 mm for the left hand. A balanced throughput estimate is roughly six to nine hours of processing once array tasks are running, plus queue time. Archive the audit result with the run before use.

<a id="a002"></a>

## A002 — 2026-12-09 17:23:40 -0600 — Fit and validate the first Allegro trajectories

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

## A001 — 2026-12-09 17:01:10 -0600 — Start the EgoSuite-to-Allegro workflow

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

<a id="dppo-a016"></a>

## DPPO-A016 — 2026-12-04 08:59:24 -0600 — Submit the 24-hour DeXtreme GPU scaling runs

Submitted no-prior DeXtreme DPPO jobs on one, two, four, and eight A40s for a 24-hour training budget each.

The jobs are `142986`, `142987`, `142988`, and `142989` in ascending GPU order. They were pending on priority at submission. Each reserves 25 Slurm hours for simulator start, training, and reporting. The [DPPO-A014](#dppo-a014) task settings carry forward with fresh actor and critic weights, seed 101, and 1,024 environments per GPU. Multi-GPU runs average actor and critic gradients before clipping and share one policy. Rank-local PPO advantage normalization is retained, so the effective minibatch increases with GPU count.

A two-process CPU run completed two optimizer updates with aggregate environment counts. A one-A40 simulator preflight completed 16,384 transitions and wrote a checkpoint. Multi-GPU Isaac Gym and NCCL await the first scheduled allocation.

The source snapshot, submission script, Slurm logs, checkpoints, and reports live under `$DEX_RUNS/joint-24h-gpu-series-20261204/`. Each job streams aggregate metrics to a separate W&B run and prepares the training plot and three checkpoint videos on exit.

<a id="dppo-a015"></a>

## DPPO-A015 — 2026-12-03 23:20:37 -0600 — Stream the DeXtreme baseline to Weights & Biases

Connected the running joint-space baseline from [DPPO-A014](#dppo-a014) to [Weights & Biases](https://wandb.ai/maxrudolph/dppo/runs/dextreme-joint-101-20261203).

A separate sync process backfilled the local metrics from iteration 1 and tails the existing JSONL without restarting training. The W&B API acknowledged both the first 175 history rows and a subsequent live update. The older W&B client failed initialization. The sync uses the installed W&B 0.30 client with the explicit `maxrudolph/dppo` destination. It will upload the plot and videos after the report workflow finishes.

**Update 2026-12-04 08:15:39-06:00.** The training and report completed after 4,747 updates and 77,774,848 environment transitions. Mean step reward was -0.606 over the first 100 updates and -0.594 over the final 100. Mean return per completed episode moved from -24.76 to -7.18 as mean episode length fell from 40.55 to 12.16 steps. The final checkpoint reached zero goals across the three recorded environments over 450 steps each. Eighteen of the 36 reported completed episodes were one-step episodes, which limits interpretation of the episode statistics. The plot and three videos were saved locally. The W&B media upload initially lacked Pillow and succeeded after retrying with the existing Pillow installation.

<a id="dppo-a014"></a>

## DPPO-A014 — 2026-12-03 23:08:30 -0600 — Launch overnight joint-space DeXtreme DPPO baseline

Launched an eight-hour DPPO training run from random initialization in normalized Allegro joint coordinates.

The run uses 1,024 environments, 16 steps per rollout, seed 101, and the same pinned DeXtreme installation as [DPPO-A013](#dppo-a013). The human transform, demonstration pretraining, and actor initialization weights are absent. The active Slurm step is `141993.2` on `slurm-node-001`, supervised by the `dextreme-joint` tmux session on socket `dppo-overnight`.

The run directory is `$DEX_RUNS/joint-101-20261203/`. The trainer flushes step rewards and completed-episode statistics to `train/metrics.jsonl` and atomically refreshes `train/checkpoint.pt` every 25 updates and at a normal stop. The workflow generates `training.png` and three MP4 rollouts plus evaluation episode returns and goal counts from the final checkpoint. The plot includes undiscounted episodic return and running return summed across completed episodes.

Training was running at handoff. The early checkpoint, PNG, and camera recording were verified. Camera setup required explicitly enabling the graphics device and fetching GPU PhysX results before each render. Final artifacts are pending the overnight run.

<a id="dppo-a013"></a>

## DPPO-A013 — 2026-12-03 17:51:51 -0600 — Install Isaac Gym Preview 4 and verify DeXtreme on GPU

Installed Isaac Gym Preview 4 from the supplied NVIDIA URL and completed a real DeXtreme human-prior smoke run.

The 192 MiB archive and extracted runtime are in `$DEX_HOSTS/nvidia-preview4/`. The Action-Bench installer wrote `$DEX_HOSTS/dextreme/installation.json` and `pip check` passed. The first launch could not find Ninja. Prepending the DeXtreme environment's `bin` directory to `PATH` allowed `gymtorch` to build and load.

The retry ran GPU PhysX on an A40 with 1,024 environments, seed 101, and the Allegro Eigen prior from [DPPO-A011](#dppo-a011). It completed two PPO updates and wrote `checkpoint.pt` under `$DEX_RUNS/20261203/dextreme-human-101-gpu/`. The adjacent run log records mean step rewards of -0.51615 and -0.56671. This was an infrastructure smoke run.

<a id="dppo-a012"></a>

## DPPO-A012 — 2026-12-03 17:32:52 -0600 — Set up the DeXtreme Python environment

Installed the pinned DeXtreme task and Python dependencies in a dedicated environment under `$DEX_HOSTS`.

`$DEX_HOSTS/env-dextreme/bin/python` uses Python 3.8.13, PyTorch 2.4.1+cu121, NumPy 1.23.5, and rl-games 1.6.5. The environment includes the pinned editable DeXtreme host and EigenDExplore 0.3.0. `pip check` passed for the host dependencies, and PyTorch allocated a CUDA tensor on the A40.

The [EigenDExplore guide](https://github.com/maxrudolph1/eigendexplore/blob/e1942eb88fd8accf165b50225833f3be67a5292e/docs/dextreme.md) requires the separate NVIDIA Isaac Gym Preview 4 package. The Python environment has no `isaacgym` module. The runtime install, Action-Bench installation record, and simulator smoke run are pending. See [DPPO-A011](#dppo-a011) for the exported human prior and bundle.

<a id="dppo-a011"></a>

## DPPO-A011 — 2026-12-03 17:16:58 -0600 — Prepare dexterous DPPO training with human priors

Pulled DPPO and prepared both human-prior pilots for simulator bring-up.

`git pull --ff-only` reported that `main` was already current at `b97707b`. Using Action-Bench `e1942eb`, `script.prepare_dexterous` exported the Allegro and Sharpa Eigen priors and the 1,024-environment DeXtreme bundle to `log/dexterous-human/pilot-20261203/`.

Both `script.train_dexterous --mock --basis human` runs completed two PPO iterations with four environments, 16 rollout steps, and seed 101. Each wrote `checkpoint.pt`, `config.json`, and `prior.json` under `mock-allegro/` or `mock-sharpa/`. Rewards and checkpoints came from synthetic mock rollouts.

Action-Bench's `scripts/setup_benchmark.py --prepare-only` prepared the pinned DeXtreme (`aeed298`) and SimToolReal (`84058661`) sources under `$DEX_HOSTS/`. Simulator training is pending installation of the licensed runtime. The [pilot guide](dexterous-dppo.md) gives the launch commands.

<a id="dppo-a010"></a>

## DPPO-A010 — 2026-12-02 09:27:45 -0600 — Integrate DeXtreme and SimToolReal DPPO pilots

Added DPPO pilots for both Action-Bench dexterous training tasks and an exporter for the shipped Allegro and Sharpa Eigen priors.

The [pilot guide](dexterous-dppo.md) documents CPU checks, simulator launch commands, and conversion of aligned retargeted trajectories to demonstration commands. DeXtreme reads a tensor bundle and prior exported from the modern Action-Bench environment.

Both coordinate conditions completed mock PPO updates for both tasks. Synthetic demonstration conversion and behavior cloning, the Allegro bundle export, and the DeXtreme adapter against a mocked host passed. Simulator training remains unverified.

<a id="dppo-a009"></a>

## DPPO-A009 — 2026-12-01 11:00:31 -0600 — Set up research logbooks

Created the two research logbooks, linked them from the README, and documented their maintenance rules.

**Scope.** Applied the local research-logbooks skill and reconstructed historical development milestones from Git. The experiment log starts with an empty table of contents.

**Deliverables.** [README](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/README.md), [maintenance instructions](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/AGENTS.md), and [experiment logbook](experiment_logbook.md).

**Validation.** Checked the new documentation links, entry anchors, ID order, table of contents coverage, and historical commit references. This was a documentation-only task.

<a id="dppo-a008"></a>

## DPPO-A008 — 2025-02-04 10:50:53 -0600 — Support pre-trained and fine-tuned checkpoint evaluation

Added a diffusion evaluation model that can use the pre-trained policy for early denoising steps and load pre-trained checkpoints directly.

**Work.** Evaluation configs now default to `ft_denoising_steps=0` for pre-trained policies. The README tells users to match the fine-tuning configuration's value when evaluating fine-tuned checkpoints.

**Evidence.** Commits `ace2bbd`, `169a16d`, `a746220`, `fc42865`, `9032d02`, `b8086ed`, and `cc7234a`. See [DiffusionEval](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/model/diffusion/diffusion_eval.py) and the [evaluation instructions](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/README.md#usage---evaluation). This extends the workflow in [DPPO-A003](#dppo-a003).

<a id="dppo-a007"></a>

## DPPO-A007 — 2024-12-24 01:06:17 -0600 — Update training defaults and benchmark configurations

The v0.7 update revised pre-training EMA settings and fine-tuning hyperparameters, followed by a D3IL batch size adjustment for the PPO update in [DPPO-A005](#dppo-a005).

**Evidence.** Commits `e1ef4ca`, `c0921a1`, `0bdae94`, `1d04211`, and `e7f73df`. The [pre-training guide](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/cfg/pretraining.md) and [fine-tuning guide](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/cfg/finetuning.md) point to v0.6 for the paper's configurations.

<a id="dppo-a006"></a>

## DPPO-A006 — 2024-11-08 17:40:42 -0600 — Revise D3IL and Robomimic preprocessing

Updated D3IL avoidance-data preprocessing and corrected a normalization bug in the Robomimic dataset processor.

**Evidence.** Commit `7d1b3a2` and the [dataset preparation guide](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/script/dataset/README.md). This follows the dataset format work in [DPPO-A002](#dppo-a002).

<a id="dppo-a005"></a>

## DPPO-A005 — 2024-10-30 18:58:06 -0500 — Update the PPO denoising-step training loop

The v0.6 release changed PPO batching to sample across environment transitions and diffusion denoising steps.

**Evidence.** Commit `dc8e0c9`, the [PPO diffusion training agent](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/agent/finetune/train_ppo_diffusion_agent.py), and the [README's key configurations](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/README.md#key-configurations). The later D3IL batch size update is recorded in [DPPO-A007](#dppo-a007).

<a id="dppo-a004"></a>

## DPPO-A004 — 2024-10-07 15:35:13 -0500 — Expand benchmark configurations and RL baselines

The v0.5 merge expanded the baseline implementations and reorganized benchmark configuration and dataset preparation files.

**Evidence.** Commit `e0842e7` added implementations including [Cal-QL](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/model/rl/gaussian_calql.py), [IBRL](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/model/rl/gaussian_ibrl.py), and [RLPD](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/model/rl/gaussian_rlpd.py). See the [dataset preparation guide](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/script/dataset/README.md).

<a id="dppo-a003"></a>

## DPPO-A003 — 2024-09-26 00:15:10 -0500 — Add a standalone evaluation workflow

Added evaluation agents and example configs, renamed the common launcher to `script/run.py`, and requested deterministic sampling in diffusion evaluation.

**Evidence.** Commits `c9f24ba`, `4962bbc`, and `dd14c58`. See the [launcher](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/script/run.py) and [diffusion evaluation agent](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/agent/eval/eval_diffusion_agent.py). Checkpoint support was extended in [DPPO-A008](#dppo-a008).

<a id="dppo-a002"></a>

## DPPO-A002 — 2024-09-17 11:43:15 -0500 — Simplify pre-training data and support observation history

Simplified pre-training data to NumPy archives and added observation history support with a follow-up indexing fix.

**Evidence.** Commits `8ce0aa1`, `f13eb20`, and `ef5b14f`. See the [sequence dataset loader](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/agent/dataset/sequence.py) and the [observation history instructions](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/README.md#observation-history).

<a id="dppo-a001"></a>

## DPPO-A001 — 2024-09-03 20:03:27 -0500 — Release the initial DPPO implementation

Published the initial DPPO source, benchmark configs, and user documentation in the repository's first commit.

**Evidence.** Commit `8293b09` and the current [implementation overview](https://github.com/maxrudolph1/dppo/blob/d801fb1d6b14c8dbefff78915f515a524fa94f87/README.md#dppo-implementation).
