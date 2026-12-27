# Experiment logbook

This log records studies explicitly designated as experiments. Timestamps use local time with an explicit UTC offset.

The former DPPO entries E001 and E002 correspond to [E003](#e003) and [E004](#e004) here.

## Table of contents

- [E022 — Compare four exploration methods before the Wuji retries](#e022)
- [E021 — Compare six exploration methods across five Allegro seeds](#e021)
- [E020 — Compare diffusion BC across six hand directions](#e020)
- [E019 — Fine-tune retargeted diffusion policies with recurrent DPPO](#e019)
- [E018 — Test diffusion BC transfer in five additional hand directions](#e018)
- [E017 — Match Wuji scratch BC to 40k total transfer updates](#e017)
- [E016 — Transfer Allegro demonstrations to Wuji across denoising cutoffs](#e016)
- [E015 — Retarget Allegro joint configurations and commands to Wuji](#e015)
- [E014 — Compare Wuji diffusion and Gaussian BC across seven data budgets](#e014)
- [E013 — Replay selected DeXtreme episodes across policy architectures](#e013)
- [E012 — Score all 17 distilled policies through natural termination](#e012)
- [E011 — Measure the effect of truncating PPO evaluation at 480 ticks](#e011)
- [E010 — Match the recurrent PPO action network across BC students](#e010)
- [E009 — Distill PPO into a direct feedforward policy](#e009)
- [E008 — Compare vanilla and EigenDExplore PPO after selective exclusions](#e008)
- [E007 — Test palm contacts with scripted motion and frozen PPO](#e007)
- [E006 — Compare recurrent PPO on Allegro, Wuji and Sharpa](#e006)
- [E005 — Distill a recurrent DeXtreme PPO expert into diffusion MLPs](#e005)
- [E004 — Scratch MLP saturation and execution horizons on DeXtreme](#e004)
- [E003 — DeXtreme scratch DPPO at four execution horizons](#e003)
- [E002 — DeXtreme cube reorientation at one billion steps per condition](#e002)
- [E001 — EgoStand 6 Hz diffusion pretraining for Allegro](#e001)

<a id="e022"></a>

## E022 — 2026-12-27 12:58:52 -0600 — Compare four exploration methods before the Wuji retries

IID led Allegro deterministic evaluation at the last checkpoint shared by all four methods and training seeds 101–104.

Historical reconstruction on 2026-12-27 from the publisher log, training histories and evaluation JSON before the [Wuji retries](agent_logbook.md#a087). The A40 study planned 60 fresh runs across Allegro, Wuji and Sharpa with 3,072 environments and 40,691 PPO updates each. The snapshot covered 35 training runs and 123 checkpoint evaluations. No training run had finished.

![Paired Allegro training and deterministic evaluation curves through their respective shared checkpoints](experiments/cross-hand-rl/allegro.png)

At update 8,000, deterministic evaluation averaged 0.856 mean poses per episode for IID, 0.340 for EigenDExplore, 0.368 for Posture PCA and 0.260 for Diffusion Posture. In training, Posture PCA led at update 17,600 with 13.113 mean poses per episode. Wuji diffusion training barely progressed on seed 101. Neither Wuji nor Sharpa had a trained four-way deterministic comparison.

See the [implemented method](experiments/cross-hand-rl/method.md) and [paired results, data and reproduction commands](experiments/cross-hand-rl/README.md). [E021](#e021) used a shorter schedule and reported training only.

<a id="e021"></a>

## E021 — 2026-12-24 14:37:07 -0600 — Compare six exploration methods across five Allegro seeds

Diffusion posture averaged 13.61 poses per episode in the final 200 training updates, beating EigenDExplore (7.09) on five of five seeds and IID (10.36) on three of five.

![Paired training differences in mean poses per episode against EigenDExplore and IID](experiments/human-priors/baselines.png)

Only diffusion posture averaged above both baselines. Its paired gain was +6.52 poses per episode against EigenDExplore (95% t interval 1.84 to 11.20) and +3.25 against IID (−2.87 to 9.38). The latter interval crosses zero, so a consistent win over both remains unproven.

![Mean poses per episode during Allegro PPO training, with five seed curves and their mean for each method](experiments/human-priors/training.png)

Diffusion posture finished ahead of diffusion movement on four seeds. Movement PCA beat posture PCA on three, with most of the gain coming from seed 101. Both paired 95% intervals include zero. These curves include exploration. Deterministic checkpoint scores and the planned sample-efficiency comparison remain pending.

Each run trained for 10,000 updates of 3,072 environments × 16 ticks, using seeds 101–105. The [full results and reproduction commands](experiments/human-priors/README.md) include the per-seed table, training times, paired intervals and failed launch history. See the [study plan](human-priors-for-ppo-exploration.md), [frozen inputs](../research/human_priors/HANDOFF.md), [W&B project](https://wandb.ai/maxrudolph/human-priors) and [completion audit](agent_logbook.md#a082).

<a id="e020"></a>

## E020 — 2026-12-22 11:03:32 -0600 — Compare diffusion BC across six hand directions

At 100k target examples, both quarter-split mappings beat all four target-only controls in every transfer into Allegro or Wuji, with Sharpa the strongest source for both hands.

![Joint-matched transfer gains over 40k target-only diffusion BC across five data budgets](experiments/cross-hand/bc-gains.png)

Joint matching with the quarter split gained 53–127% at 100k and lost in all four directions at 500k and 1M. Transfers into Sharpa scored 0–10 poses and its teacher scored five, limiting interpretation.

This December 22 analysis combines [E016](#e016), [E017](#e017) and [E018](#e018) without new training. Each transfer used 20k updates on 10M retargeted pairs followed by 20k native updates. The quarter split used the three noisiest steps then the cleanest. Target-only diffusion and Gaussian controls used 20k or 40k updates. Each score sums poses across 3,072 episodes (seeds 303, 404 and 505). Shared controls, one training seed (101) and no cleanest-step-only scratch control limit causal claims.

See the [report](experiments/cross-hand/diffusion-bc.md), [600 comparisons](experiments/cross-hand/six-directions.csv) and [verification notes](agent_logbook.md#a073). Run `MPLBACKEND=Agg python3 docs/experiments/cross-hand/compare_bc.py` from the repository root to verify the per-seed totals and rebuild the chart and table.

<a id="e019"></a>

## E019 — 2026-12-20 12:32:30 -0600 — Fine-tune retargeted diffusion policies with recurrent DPPO

In the first seven of 45 evaluations, all three policies with matching pre-RL scores completed fewer poses after DPPO.

![Before and after DPPO, Allegro BC fell from 2,921 to 1,163 poses, Wuji BC from 5,141 to 1,443 and adapted Allegro to Wuji from 6,486 to 1,017](experiments/cross-rl/paired.png)

**Interim snapshot, December 20 at 12:32 CST.** Two runs were training and 36 queued. The adapted Allegro → Wuji policy beat random initialization (1,017 vs 3) but trailed target-only 20k BC followed by the same RL budget (1,443). Both used 100k Wuji examples. The adapted policy started higher and finished lower. This comparison cannot establish why performance declined.

Only one of 24 direct-transfer conditions has finished. Full-range Wuji → Allegro with joint matching scored one pose versus four from random initialization. Random Sharpa scored two. **The evidence is insufficient to judge direct transfer without native demonstrations.** Only one training seed is planned.

Across all six directions and both [mappings](#e018), initialize directly from 10M retargeted labels using either all four noise steps or the three noisiest. A third arm uses the latter followed by BC on the cleanest step with 100k target examples. Each hand shares random and 20k/40k target-only diffusion BC controls. All arms receive 64 random-action calibration ticks. Direct models use these observations for the 18 missing task channels. No native expert actions enter the direct arms.

The [trainer](../research/ppo_bc/cross_rl.py) updates all four denoising transitions with a new privileged critic, two epochs per update, seed 101 and 6,144 updates × 16 ticks × 1,024 lanes (100,663,296 RL steps). Evaluation uses the frozen teacher distribution and three full post-startup rollouts per lane, one per seed 303, 404 and 505. Scores count completed poses, including multiple poses within an episode.

See [seven scored policies and per-seed totals](experiments/cross-rl/rollouts.csv), [paired plot script](experiments/cross-rl/plot.py), [W&B](https://wandb.ai/maxrudolph/dppo/groups/cross-rl-20261219) and [launch and checkpoint notes](agent_logbook.md#a069). From a fresh configured study root, run `sbatch code/research/ppo_bc/cross_rl.slurm` for the complete array. Use `python3 code/research/ppo_bc/cross_rl_report.py .` for interim results and add `--final` after all 45 finish. The committed BC inputs are [E016](#e016) and [E018](#e018).

<a id="e018"></a>

## E018 — 2026-12-20 12:32:12 -0600 — Test diffusion BC transfer in five additional hand directions

At 50k and 100k target samples the quarter split beat both 40k scratch controls for both mappings in every new direction targeting Allegro or Wuji.

![Both transfer mappings and matched scratch controls at five target budgets for Wuji to Allegro, Sharpa to Allegro, Sharpa to Wuji and both transfers to Sharpa](experiments/cross-hand/quarter.png)

**December 20 backfill** from the December 19 [final audit](agent_logbook.md#a068) and commit `154c9c7`. At 500k and 1M the stronger scratch control won all six comparisons at each budget. The 200 transfers targeting Sharpa scored 0–10 poses each and its teacher scored five. This floor limits inference about transfer to Sharpa.

For each direction fit fingertips with continuity, with or without the 12 mm/rad shared joint-angle penalty. Pretrain on 10M pairs for 20k updates and fine-tune on 25k, 50k, 100k, 500k or 1M target examples for 20k updates. Full-range pretraining has four fine-tuning ranges ending at 0.25, 0.5, 0.75 or 1. Each restricted pretraining range starts at 0.25, 0.5 or 0.75 and ends at 1, followed by either the complementary low range or all steps. Evaluate all four steps for each of 500 policies, with 3,072 full episodes per policy and the [E017](#e017) seeds.

Full-range pretraining followed by fine-tuning on the cleanest step also won all twelve 50k and 100k comparisons against scratch. Restricting pretraining won only seven of twelve head-to-head comparisons against that control. Shared baselines and a single training seed limit generalization.

See [all schedules and reproduction](experiments/cross-hand/README.md), [scores](experiments/cross-hand/comparison.csv), [per-seed rollouts](experiments/cross-hand/per-seed.csv), [mapping errors](experiments/cross-hand/mappings.csv) and [checkpoint layout](agent_logbook.md#a067). Rebuild the audit from the configured study root with `python3 code/research/ppo_bc/cross_report.py "$REPORT" --final`.

<a id="e017"></a>

## E017 — 2026-12-20 12:32:03 -0600 — Match Wuji scratch BC to 40k total transfer updates

Both Allegro → Wuji quarter-split mappings beat both 40k scratch policies at 50k and 100k target examples, and neither beat the stronger scratch policy at 25k, 500k or 1M.

![Wuji pose counts for 20k and 40k scratch diffusion and Gaussian policies compared with both quarter-split mappings](experiments/wuji-scratch40/rollouts.png)

**December 20 backfill** from the December 18 [training record and reproduction commands](agent_logbook.md#a066) and commit `156fd9e`. The [E016](#e016) joint-matched policy scored 6,486 poses at 100k examples, versus 4,252 for 40k diffusion and 5,344 for 40k Gaussian. Extending scratch training lowered eight of ten scores. At 50k the original 20k Gaussian still beat both transfer policies.

The ten new controls use the [E014](#e014) data and one cosine decay over 40k target updates. Transfer uses 20k source updates at noise 0.25–1 and 20k target updates at 0–0.25. Update counts and nominal batch size match. GPU time, optimizer restarts and target exposure differ. Training seed 101 and evaluation seeds 303, 404 and 505 give 3,072 full episodes per policy. See [scores and training times](experiments/wuji-scratch40/comparison.csv) and [per-seed scores](experiments/wuji-scratch40/per-seed.csv).

<a id="e016"></a>

## E016 — 2026-12-18 10:38:53 -0600 — Transfer Allegro demonstrations to Wuji across denoising cutoffs

At 100k Wuji examples, the best transfer policy completed 6,486 poses in 3,072 episodes, beating [scratch diffusion and Gaussian BC](#e014) by 26.2% and 9.9% respectively.

![Completed poses for both Allegro-to-Wuji mappings, ten denoising schedules and five target budgets alongside the scratch baselines](experiments/wuji-transfer/rollouts.png)

The 0.25 split led both mappings at 50k and 100k. At 50k it beat only diffusion. At 25k just one of 20 settings beat diffusion, and none beat Gaussian. At 500k and 1M all 40 transfer policies fell short of both baselines.

We compared [palm IK](#e015) with the same fit plus a 12 mm/rad joint-angle penalty. Each mapping used 10M Allegro labels. The winning 100k policy used the angle penalty, pretrained on the three noisiest steps and fine-tuned on the cleanest step. Fine-tuning the same checkpoint on all four steps yielded 3,219 poses. All evaluations used all four reverse steps.

Eight source models and 100 fine-tuned policies used 20,000 updates per stage. Transfer adds a pretraining stage to the scratch budget. Three simulator seeds (303, 404, 505) gave 307,200 full episodes across the sweep. With one training seed (101) and no low-noise-only scratch control, the study cannot isolate the contribution of pretraining or establish robustness across training seeds.

See the [protocol and reproduction commands](experiments/wuji-transfer/README.md), [policy totals](experiments/wuji-transfer/comparison.csv), [per-seed rollouts](experiments/wuji-transfer/per-seed.csv) and [verification record](agent_logbook.md#a065).

<a id="e015"></a>

## E015 — 2026-12-17 13:33:53 -0600 — Retarget Allegro joint configurations and commands to Wuji

Palm-relative inverse kinematics best preserved fingertip spacing in the pilot and produced 10 million usable training pairs in the full collection.

![Mean absolute fingertip spacing error for three pilot mappings and the full collection](experiments/allegro-wuji/spacing.png)

Across 8,192 pilot poses, mean spacing error fell from 27.75 mm for direct angle transfer to 8.50 mm for palm IK. The full dataset used a previous-pose penalty for measured states and a current-pose penalty for commands. Command geometry remained less accurate (22.82 mm versus 7.90 mm). Abrupt joint jumps persisted. The two stages used different samples, so the plot cannot isolate the effect of regularization.

The Allegro teacher used its frozen final PPO training distribution. Only joint data and hand geometry entered the mapping. The dataset includes 32,652 additional validation pairs. No downstream pretraining or task evaluation ran. See the [equations, limitations and reproduction instructions](experiments/allegro-wuji/README.md), [per-file metrics and randomization settings](experiments/allegro-wuji/manifest.json) and [verification record](agent_logbook.md#a063).

<a id="e014"></a>

## E014 — 2026-12-16 19:03:17 -0600 — Compare Wuji diffusion and Gaussian BC across seven data budgets

Diffusion completed more poses at 1 budgets, Gaussian at 6, with 0 ties.

![Completed poses, return and held-out action error for 14 Wuji policies](experiments/wuji-bc/comparison.png)

The vanilla Wuji PPO teacher completed 98,773 poses across 3,072 full episodes (32.153 per episode). Diffusion BC completed the most poses at 10,000,000 training pairs (89,986 total, 29.292 per episode). Gaussian BC completed the most poses at 10,000,000 training pairs (94,801 total, 30.860 per episode). 0 of the 14 BC policies exceeded the teacher total.

All 14 students used native demonstrations from the corrected seed 101 vanilla PPO teacher in [E008](#e008). Collection and evaluation used the same 27 final PPO training ranges, boundary sampling and action smoothing of 0.167425. The earlier fixed-play runs are excluded. Matched four-step diffusion and diagonal Gaussian LSTMs trained for 20,000 updates on each nested subset from 25,000 through 10 million usable pairs. Each policy completed 1,024 full episodes following randomized startup per simulator seed (303, 404, 505), totaling 43,008 student episodes and 3,072 teacher episodes. One training seed limits conclusions about training variation.

See the [results and per-seed data](experiments/wuji-bc/README.md), [protocol](wuji-bc-data.md) and [verification record](agent_logbook.md#a058).

<a id="e013"></a>

## E013 — 2026-12-15 11:15:15 -0600 — Replay selected DeXtreme episodes across policy architectures

All six policies in the comparison kept rotating the cube for 20 seconds in lane 9, while four ended early in lane 0.

We captured fresh rollouts at seed 303 for the PPO teacher and all 26 student settings. Each clip uses measured hand and cube poses at 30 Hz. The two shared lanes were selected for viewing. The third panel in each individual clip shows the longest surviving example among the other 62 recorded lanes. A terminal frame stays visible after an episode ends.

![Goals earned by each policy in the two selected comparison lanes](ppo-distillation/e013.png)

In lane 0 the teacher earned 12 goals and recurrent one-step diffusion earned eight. The feedforward one-step student ended after 87 ticks with no goal. These examples illustrate variation within the [full study](#e012). Use the three-seed results for policy rankings. All 28 videos decoded successfully. See the [comparison](ppo-distillation/videos/comparison.mp4), [example counts](ppo-distillation/video-examples.csv) and [video index and commands](ppo-distillation/videos/README.md).

Backfilled on December 15, 2026 from [A042](agent_logbook.md#a042) and the saved results in `69f715c`. The heading uses the original agent record time.

<a id="e012"></a>

## E012 — 2026-12-15 11:01:28 -0600 — Score all 17 distilled policies through natural termination

Recurrent one-step diffusion had the highest mean return at 4,561.37, compared with 4,326.56 for the PPO teacher and 4,072.24 for recurrent direct BC.

Following [E011](#e011), we evaluated 26 execution settings on seeds 303, 404 and 505, with 1,024 first episodes per seed. All 79,872 student episodes terminated naturally. Checks verified the reward components and goal counts. The teacher reference comes from the duration audit.

![Full-episode return for the teacher, four recurrent students and the highest-return feedforward student, with points for individual simulator seeds](ppo-distillation/e012.png)

The best feedforward student averaged 1,785.36. All five multi-target checkpoints earned their highest return when replanning every tick. Two- and four-step recurrent diffusion each varied by more than 1,600 return across simulator seeds. One training seed limits claims about the ranking. Use these results for sustained performance comparisons. See the [summary](ppo-distillation/full-summary.csv), [individual seeds](ppo-distillation/full-seeds.csv), [reproduction commands](ppo-distillation/full.md#reproduction) and [videos](#e013).

Backfilled on December 15, 2026 from [A041](agent_logbook.md#a041) and the saved results in `69f715c`. The heading uses the original agent record time.

<a id="e011"></a>

## E011 — 2026-12-15 10:30:07 -0600 — Measure the effect of truncating PPO evaluation at 480 ticks

On the same 3,072 teacher trajectories, mean return rose from 1,276.73 at tick 480 to 4,326.56 at natural termination.

The original teacher evaluation averaged 1,300.93 and cut off 1,665 active episodes. The training logger reported 4,241.04 at the last checkpoint. Each successful cube rotation restarts the timeout, so long episodes can continue accumulating rewards. We reran the frozen teacher on 1,024 lanes per seed (303, 404, 505), retaining cumulative totals every 480 ticks and at termination.

![Teacher return increases with the scoring horizon, approaching 4,327 by native termination](ppo-distillation/e011.png)

Goals rose from 4.47 to 15.11 per episode while the number of episodes reaching at least one goal stayed at 2,046. Every lane finished by tick 3,840. The fresh simulator uses mean actions and initial randomization and smoothing settings, so the score need not match the rolling training average. See the [duration measurements](ppo-distillation/teacher-duration.csv), [audit procedure](agent_logbook.md#a040) and [full scoring commands](ppo-distillation/full.md#reproduction).

Backfilled on December 15, 2026 from [A040](agent_logbook.md#a040) and the saved results in `69f715c`. The heading uses the original agent record time.

<a id="e010"></a>

## E010 — 2026-12-15 10:21:35 -0600 — Match the recurrent PPO action network across BC students

Recurrent direct BC and two-step diffusion differed by just one successful episode out of 3,072 at the 480-tick cutoff.

Four students shared a 1,024-unit LSTM, layer normalization and two 512-unit ELU layers (5,205,008 parameters). Diffusion added noisy actions and timestep codes to the recurrent features with no learned embedding. Direct and one-, two- and four-step students started from the same initialization and saw the same 40,415,546 targets including repeats over 20,000 updates. Each update sampled 128 sequences of up to 16 ticks. Memory carried across sequences until reset. Teacher action replay MAE was below 0.000001.

![Capped returns for the PPO teacher and four matched recurrent students](ppo-distillation/e010.png)

Mean returns clustered between 1,269 and 1,301. Success meant at least one goal, so it missed additional rotations in sustained episodes. [E011](#e011) explains why the cutoff matters. See the [per-seed metrics](ppo-distillation/recurrent.csv), [architecture and commands](ppo-distillation.md#matched-recurrent-policies) and [full comparison](#e012).

Backfilled on December 15, 2026 from [A039](agent_logbook.md#a039) and the saved results in `69f715c`. The heading uses the original agent record time.

<a id="e009"></a>

## E009 — 2026-12-15 10:11:34 -0600 — Distill PPO into a direct feedforward policy

The direct MLP reached at least one goal in 55.27% of capped episodes, compared with 54.52% for one-step diffusion.

We reused the [E005 demonstrations](#e005) from the Allegro joint-absolute PPO teacher at epoch 20,360. Both students used 16 observations, two 512-unit Mish layers and one command per tick. Direct BC minimized action MSE for 20,000 AdamW updates with batch size 2,048 and seed 101. The held-out action MAE was 0.1896 versus 0.1862 for one-step diffusion.

![Capped mean returns for the teacher, direct MLP and one-step diffusion MLP](ppo-distillation/e009.png)

Across seeds 303, 404 and 505, direct BC scored 1,698 successes in 3,072 episodes but earned slightly less return than one-step diffusion (827.28 versus 841.05). The 480-tick limit shortened long episodes. Seed 202 was a separate screen. See the [direct scores](ppo-distillation/direct.csv), [diffusion scores](ppo-distillation/followup.csv), [commands](ppo-distillation.md#direct-behavior-cloning) and [full episodes](#e012).

Backfilled on December 15, 2026 from [A038](agent_logbook.md#a038) and the saved results in `69f715c`. The heading uses the original agent record time.

<a id="e008"></a>

## E008 — 2026-12-14 23:02:06 -0600 — Compare vanilla and EigenDExplore PPO after selective exclusions

At 432,537,600 steps Wuji vanilla PPO averaged 7.27 goals per 1,000 training steps versus 2.59 with EigenDExplore, while both Sharpa runs remained near 0.007.

![Wuji vanilla PPO learns faster than EigenDExplore through 432.5 million steps, with little progress on Sharpa under either method](experiments/e008-exploration.png)

Panels use different vertical scales. Over the same final 19,660,800 steps, [original-contact controls](#e006) averaged 0.0042 for Wuji, 0.0084 for Sharpa and 4.66 for Allegro. The large Wuji gain accompanied the [four contact exclusions](#e007). This single seed does not establish a general exploration advantage or hardware fidelity.

Recorded December 15 from [training windows](experiments/e006-e008-training.csv) and [A048 with all four W&B links](agent_logbook.md#a048). Array 151078 started fresh with the E006 schedule. Within each hand both arms use the same exclusions and absolute targets. EigenDExplore adds nine learned exploration scales, initial IID sigma and Eigen RMS of sqrt(0.5), spectrum power one and zero temporal correlation. All four jobs were active. Final fixed-play scoring is pending. See the [reproduction commands and checkpoint layout](../research/dextreme_hands/README.md).

<a id="e007"></a>

## E007 — 2026-12-14 17:53:47 -0600 — Test palm contacts with scripted motion and frozen PPO

Selective exclusions improved Wuji retention at tick 120 from 51.4% to 77.5%, while Sharpa changed from 66.1% to 67.0%.

![Wuji retention increases for both seeds while Sharpa changes in opposite directions](experiments/e007-contacts.png)

The [E006](#e006) actors at 196,608,000 steps ran with 400 first episodes per seed and condition. The groups used different initial lanes. Without the cube, selected Wuji knuckle and Sharpa thumb tracking errors fell sharply. With the cube, neither hand consistently improved angular progress. Retention alone did not establish reorientation ability.

Recorded December 15 from the [probe report, counts and analysis commands](dextreme-hand-diagnostics.md) and [A047](agent_logbook.md#a047). The completed comparison uses seeds 206 and 207 and the corrected 206b probe. A failed seed 203 save and the earlier faulty probe are excluded. See [E008](#e008) for retraining.

<a id="e006"></a>

## E006 — 2026-12-14 12:27:02 -0600 — Compare recurrent PPO on Allegro, Wuji and Sharpa

With original contacts, Allegro reached 9.865 goals per 1,000 training steps while Wuji and Sharpa stayed below 0.01 at 835,584,000 steps.

![Allegro climbs to nearly ten goals per thousand steps while Wuji and Sharpa overlap near zero](experiments/e006-hands.png)

The last 20 windows averaged 0.0046 for Wuji and 0.0073 for Sharpa. All three runs used seed 101, 3,072 environments, 16 ticks per rollout, absolute joint targets and 20,360 planned epochs. The [hand adaptations](agent_logbook.md#a037) changed the wrist orientation and cube start offset for Wuji and Sharpa. Gains were inherited from Allegro. These training counts include native reset behavior and cannot establish fixed-play success rates.

Recorded December 15 from the [measured windows](experiments/e006-e008-training.csv), [Wuji and Sharpa restart](agent_logbook.md#a044) and [Allegro control](agent_logbook.md#a047). Array 150804 replaced cancelled local-only array 150801. Allegro started later as 150974_0. All were running at the snapshot. In the private `eigendexplore/embodiments-20261214` directory run `bash check.sh` and `(cd allegro-control && bash check.sh)`. See [E007](#e007) for the contact probes.

<a id="e005"></a>

## E005 — 2026-12-14 11:45:34 -0600 — Distill a recurrent DeXtreme PPO expert into diffusion MLPs

The best frozen student succeeded in 54.52% of 3,072 fresh episodes, compared with 66.76% for its recurrent PPO teacher.

**December 15 follow-up.** These scores used a 480-tick cutoff. See the [duration audit](#e011) and [complete episode results](#e012) for the teacher and all students.

We collected 12,582,912 training transitions and 1,048,576 validation transitions from the [joint-absolute PPO control](#e002) at 1,000,734,720 environment steps. Each of 12 diffusion MLPs trained for 20,000 behavior cloning updates. We evaluated 21 configurations without RL fine-tuning.

![Success by observation history, denoising depth and execution length on DeXtreme](ppo-distillation/screen.png)

The [seed 202 screen](ppo-distillation/scores.csv) favored longer observation histories and replanning every tick. For the four-step student predicting eight targets, executing just the first reached the goal in 314 of 1,024 episodes. Executing all eight reached it in 50.

On [three additional seeds](ppo-distillation/followup.csv), the one-, two- and four-step students scored 54.52%, 50.49% and 44.79% respectively. All three used 16 observation frames and predicted and executed one target at 30 Hz. The two-step student is the strongest tested starting point for comparing a trainable final step with a trainable full chain. These results cover one training seed and cannot establish how well the students will fine-tune.

See [A036](agent_logbook.md#a036) and the [guide, dataset audit and reproduction commands](ppo-distillation.md). Regenerate the plot with `python research/ppo_bc/plot.py docs/ppo-distillation/scores.csv` from the repository root.

<a id="e004"></a>

## E004 — 2026-12-14 10:38:46 -0600 — Scratch MLP saturation and execution horizons on DeXtreme

Direct clean-action prediction restored command variability, but the strongest scratch DPPO checkpoints reached the goal in only four of 5,120 episodes compared with 27 for vanilla PPO and 19 for EigenDExplore PPO.

**Completed on December 13, 2026.** This follow-up to [E003](#e003) used separate interactive allocations. The original one-action policies collapsed to constant commands at both actor learning rates. We ran 12 short screens and seven full MLP trials. Each full trial trained from scratch for 98,304,000 steps on three A100s with seed 101. The queued sweep was unchanged.

![Success rate, episode return and command variation across five evaluation seeds for PPO and scratch MLP policies](dextreme-horizons/comparison.png)

The December 13 plot uses five additional simulator seeds and 1,024 episodes per seed. Predicting two actions and executing both raised command variation, but even–odd alternation explained 72.5% of its variance. Executing one action per tick explained only 3.9% by the same measure. The single training seed and sparse successes leave the relative ranking of horizons uncertain.

| Predicted | Executed | Replan rate | Successes / 5,120 | Mean return |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 30 Hz | 4 | 16.76 |
| 2 | 1 | 30 Hz | 4 | 14.55 |
| 2 | 2 | 15 Hz | 2 | 16.13 |

All three used four denoising steps, normalized observations, a training noise floor of 1 and clipping at the simulator boundary. Each rollout covered 16 ticks per lane and 64 optimizer updates. The two-action execution run halved the minibatch size to match the update count.

See [A034](agent_logbook.md#a034), [DPPO loss checks](agent_logbook.md#dppo-a030) and the [report, data and W&B links](dextreme-horizons/README.md). From EigenDExplore, run `cd docs/dextreme-horizons && python figure.py` with Matplotlib to regenerate the plot from the per-seed scores.

<a id="e003"></a>

## E003 — 2026-12-13 10:30:56 -0600 — DeXtreme scratch DPPO at four execution horizons

Both randomly initialized policies completed a three-GPU check with eight executed targets and scored zero successes in 1,024 evaluation episodes each.

**Staged.** The eight-condition sweep has no confirmed batch results at this snapshot. Each model predicts 30 Hz joint targets (16 for U-Net, eight for MLP) and executes 1, 2, 4 or 8 per decision. Each task trains all 20 denoising transitions with seed 101 for 98,304,000 environment steps. Each rollout covers 16 control ticks in 3,072 environments. No demonstrations, pretrained weights or human prior are used.

**Completed checks.** All eight conditions passed synthetic updates. The two simulator checks below each cover 983,040 steps. Evaluation used seed 202 and a 480-tick cap. Initial observations differed between policies.

| Policy | Training mean step reward | Evaluation mean return ± SE | Evaluation successes |
| --- | ---: | ---: | ---: |
| U-Net | −0.2213 | −7.01 ± 1.02 | 0 / 1,024 |
| MLP | −0.3738 | −35.55 ± 1.14 | 0 / 1,024 |

![Training reward over 20 updates rises for U-Net and stays below −0.33 for MLP](experiments/e003-scratch.png)

U-Net training reward improved over the check. One seed and one execution length cannot establish a preferred horizon. Plot generated 2026-12-13 from [per-update training metrics](experiments/e003-scratch.csv) in the two simulator runs. The shared W&B reporting interval covers the entire plot.

[Collaborator guide](../research/ls6/README.md) · [PPO controls and pretrained study](#e002) · [Verification record](agent_logbook.md#a030) · [Scratch training guide](dexterous-dppo.md#train-chunked-dextreme-policies-from-scratch) · [DPPO checks](agent_logbook.md#dppo-a028)

<a id="e002"></a>

## E002 — 2026-12-12 17:08:42 -0600 — DeXtreme cube reorientation at one billion steps per condition

At the latest shared ten-update boundary, the U-Net tuning the final five denoising transitions had the highest mean reward, while the MLP tuning two had the most goals per 1,000 completed episodes.

**In progress.** Six of twelve configurations were training in array `3673609`. The scheduler held tasks 6–10 at the user job limit. Those tasks cover the final 10 and 20 transitions for each architecture and two PPO controls trained from scratch, IID joint-space and EigenDExplore. Neither control had produced results. All runs use seed 101. This single-seed snapshot cannot establish a preferred depth or an advantage over PPO.

![Reward per simulator step over the first 130 updates for each active U-Net and MLP condition](experiments/e002-reward.png)

Both architectures gained reward over the first 127,795,200 simulator steps. The two-transition MLP dropped to −0.2655 during updates 41–50 before recovering to −0.0163. Points average disjoint groups of ten updates. The table compares **updates 121–130** across all six runs. Only the progress column includes later updates. Return and goal rates pool completed episodes, while reward averages all simulator steps. A goal counts a completed reorientation and an episode can contain several goals.

| Architecture | Final transitions tuned | Latest steps at snapshot | Reward / step | Return / episode | Goals / 1,000 episodes |
| --- | ---: | ---: | ---: | ---: | ---: |
| U-Net | 1 | 159,252,480 | 0.0095 | 0.907 | 0.817 |
| U-Net | 2 | 144,506,880 | 0.0474 | 4.320 | 0.838 |
| U-Net | 5 | 165,150,720 | 0.0848 | 7.855 | 0.697 |
| MLP | 1 | 169,082,880 | −0.0170 | −1.392 | 1.009 |
| MLP | 2 | 136,642,560 | −0.0163 | −1.151 | 1.298 |
| MLP | 5 | 177,930,240 | 0.0212 | 2.008 | 1.218 |

**Design.** DPPO starts from the [E001](#e001) selected EMA policies with previous targets. The final transitions are the low-noise end of a 20-step denoising chain. Each update covers 3 A100s × 1,024 environments × 8 decisions × 8 targets × 5 simulator ticks. The 1,018 updates total 1,000,734,720 simulator steps. Each PPO control uses one GPU, 3,072 environments, 16 steps per rollout and 20,360 epochs for the same budget. EigenDExplore changes PPO exploration. The sweep does not isolate its effect within DPPO.

**Evidence and replay.** The [aggregated data](experiments/e002-progress.csv) include each run’s partial final block. The [W&B project](https://forge.coreweave.com/wandb/maxrudolph/dppo) uses group `dex1b-3673609`. See [A022](agent_logbook.md#a022) and [A023](agent_logbook.md#a023) for validation and tracking. The earlier interrupted 100M pilot is excluded.

The [launcher](../research/ls6/compare1b.sh) uses EigenDExplore `d7500be` and DPPO `14b0cf7` with the [full run patch](../research/ls6/compare1b-dppo.patch), including the single-transition clipping fix. Apply this patch only once to a clean copy of that DPPO revision. The [array script](../research/ls6/compare1b.slurm) expects the patched checkout under `source/research/dppo`, BC code under `source/research/diffusion_bc`, and the launcher, [tracker](../research/ls6/track_1b.py) and `logs/` in the submission directory. The private LS6 environment supplies Isaac Gym Preview 4, the registered DeXtreme host, joint bundle and E001 checkpoints. From a prepared directory on the login node, a fresh replication uses `sbatch compare1b.slurm`.

<a id="e001"></a>

## E001 — 2026-12-12 17:08:42 -0600 — EgoStand 6 Hz diffusion pretraining for Allegro

All three diffusion policies completed 100,000 updates, and holding the last observed pose gave lower validation error than any sampled policy.

![Selected U-Net and MLP trajectory errors compared with the hold-last-pose baseline](experiments/e001-validation.png)

The U-Nets differed by less than 0.0003 rad on the common evaluation. The MLP had the largest error. This measures open-loop eight-target prediction on human motion, not cube reorientation.

| Policy | Selected update | Selected MAE (rad) | Final MAE (rad) |
| --- | ---: | ---: | ---: |
| U-Net with previous targets | 71,000 | 0.20078 | 0.20017 |
| Pose-only U-Net | 82,000 | 0.20106 | 0.20125 |
| MLP with previous targets | 97,000 | 0.22155 | 0.22190 |
| Hold last pose | — | 0.16802 | 0.16802 |

**Backfilled December 12, 2026** from the saved checkpoint evaluations in `bc-6hz-100k/policies.json` and [A019](agent_logbook.md#a019). The [408-recording preparation](agent_logbook.md#a018) split 347 recordings for training and 61 for validation. Models used four observed poses and either four or zero previous targets. The lowest error on a fixed 256-window sample selected each checkpoint. The table evaluates one EMA sample per window on the same 66,562 validation windows. Validation also informed model selection, so these are not independent test estimates.

**Replay.** Use the [training procedure](../research/diffusion_bc/README.md#run-training) at EigenDExplore `1bc9a83` with DPPO `b97707b`. Set `--device cuda --seed 42 --steps 100000 --batch 64 --eval-every 1000 --eval-count 256`. Pair `--architecture unet` with `--previous 4` or `--previous 0`, and `--architecture dppo_mlp` with `--previous 4`. The selected U-Net and MLP with target history initialize [E002](#e002). All checkpoints remain in private storage.
