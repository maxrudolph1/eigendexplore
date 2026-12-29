# Why did the Allegro ranking change?

**December 29, 2026.** The ranking reversal persists with exploration off. Diffusion Posture (DP) learned later in [E022](../../experiment_logbook.md#e022) than in [E021](../../experiment_logbook.md#e021) on all five matched training seeds. IID also improved at the original stopping point. The original fixed-play advantage depended on a single strong DP run. The studies changed the actor learning-rate schedule and did not control for run-to-run variation, so neither sweep isolates a cause.

## Does the training result survive fixed play?

![Fixed-play mean poses per episode by training seed at update 10,000. The original DP advantage comes largely from seed 103, while IID wins four of five seeds in E022.](allegro-fixed-play.png)

For every training seed in both studies, the training winner also won all three fixed-play evaluations at update 10,000. The ranking change therefore appears in the learned policies themselves. Varying the evaluation seed did little to the comparison. Varying the training seed mattered much more.

| Fixed-play evaluation | DP | IID | DP − IID [95% interval] | DP wins |
|---|---:|---:|---:|---:|
| E021 | 1.15 | 0.74 | +0.41 [−1.01, +1.82] | 3/5 |
| E022 | 0.68 | 1.00 | −0.32 [−1.39, +0.75] | 1/5 |

All scores and differences are **mean poses per episode**. For E021 seed 103, DP scored 2.96 versus 0.66 for IID. Excluding that seed gives 0.69 versus 0.76 across the other four. In E022, IID stays ahead after excluding any one seed. These are sensitivity checks. All reported five-seed means retain seed 103. The paired change in DP's margin was −0.73 [−2.56, +1.11]. With only five training seeds the data remain compatible with either method leading on repeated training.

**Evaluation protocol.** We used the same frozen E022 mean-actor scorer, joint-absolute bundle, fixed play ranges, action smoothing of 0.1878 and limit of 30 successes. Each policy ran 1,024 first full episodes for each of seeds 303, 404 and 505, with no randomized starting progress. All 61,440 episodes completed within the cap. The [60 batches](fixed-10000.csv) include 24 archived E022 batches and 36 scored for this comparison. Goal poses matched by lane within each evaluation seed. The first physics step produced some different observations. The CSV counts exact initial-observation matches to E022 DP training seed 101 at that update and evaluation seed.

**Why the scores are lower than in training.** Fixed play probes a different distribution. At update 10,000, 23 of its 26 configured randomization ranges were wider than the corresponding saved training ranges for all 20 actors. For example, the upper bound for action latency was 2.34 in play and at most 0.40 in those checkpoints. Play also turns off exploration, starts the recurrent actor from its initial state and lowers the success limit from 50 to 30. This comparison cannot separate their individual effects.

## When the training gap appeared

![Allegro training curves through 20,000 updates and the later onset of Diffusion Posture learning on every matched seed](allegro-comparison.png)

The original study ended at 10,000 PPO updates, or 491,520,000 transitions. The later study was still gaining ground at that point. Values below are **training mean poses per episode** over the last 200 updates ending at the indicated update. Each seed contributes equally. Brackets show descriptive paired 95% t intervals across five training seeds.

| Study | Update | DP | IID | DP − IID [95% interval] | DP wins |
|---|---:|---:|---:|---:|---:|
| E021 | 10,000 | 13.61 | 10.36 | +3.25 [−2.87, +9.38] | 3/5 |
| E022 | 10,000 | 7.96 | 12.47 | −4.50 [−12.26, +3.25] | 1/5 |
| E022 | 20,000 | 12.32 | 11.93 | +0.39 [−3.06, +3.83] | 2/5 |

At update 10,000, DP fell by 5.65 mean poses per episode and IID rose by 2.11. The paired change in DP's margin was −7.75 [−19.79, +4.28]. Seeds 101 and 104 accounted for 84% of the change. The reversal persists if we drop any single seed or use the last 1,000 or 2,000 updates. The small lead at 20,000 depends on seed 105. Without it, DP averaged 11.19 against IID's 11.94.

**DP started later and then improved more slowly.** We marked the first of two consecutive 200-update windows with at least five mean poses per episode. DP reached this threshold at a median of 6,600 updates in E021 and 10,200 in E022. IID's medians were 6,000 and 6,400. With a threshold of one mean pose per episode, DP again reached it later on all five seeds. The median time from one to five rose from 1,800 to 2,400 updates for DP and stayed at 2,200 for IID. Both thresholds are exploratory.

**The delay preceded changes to the training environment.** At update 4,000, DP was lower on every seed in E022, averaging 0.26 against 0.84 in E021. The first logged adaptive domain randomization (ADR) range changes for DP occurred at updates 5,274 in E021 and 6,351 in E022. By 10,000, five original DP policies and two later ones had changed ranges. The initial randomization was active throughout. Later changes could amplify or reduce the gap, but they came too late to initiate it.

## What the archives can explain

**The actor learned under different schedules.** Both started at 0.0001. E021 decayed toward 0.000001 over 20,360 updates and E022 over 40,691. At update 10,000, the saved actor rates were 0.00005138 and 0.00007567, a 47% difference. The critic rate stayed at 0.00005. The [earlier audit](reproduction.md) found matching prior files, starting actors, optimizers and CPU sampling behavior on identical inputs. It also reproduced the original training report.

**Repeating a seed did not repeat the rollout.** All five DP pairs differed slightly in the fraction of actions clipped during the first rollout, before PPO could apply either schedule. Even with the original schedule, the seed 101 pilot and core run diverged. On the same 3,072 saved starting observations, their clipped mean commands agreed exactly at initialization. By update 2,000 their root mean square (RMS) difference was 0.85 on the normalized [−1, 1] scale. The difference between E021 and E022 was 1.06. The pilot ended there, so it cannot estimate training variability at update 10,000.

**A smaller percentage of structured noise does not establish a weaker effect on commands.** DP holds the structured covariance trace at eight before clipping. Its fraction of total variance fell from 50% at initialization to 6.87% in E021 and 4.37% in E022 at update 10,000 as learned independent noise grew. All 15 matched DP, IID and Posture PCA runs had larger independent noise scales in E022. Posture PCA also lost structured share, yet its training mean rose from 7.65 to 9.61 mean poses per episode.

We tested this explanation offline. On identical initial observations, we fixed the actor, forecasts and independent Gaussian draws, resampled only the diffusion coefficients and measured the RMS difference between the two clipped commands. Swapping in the other study's learned independent scales changed the five-seed mean RMS from 0.169 to 0.170 for E021 and from 0.174 to 0.176 for E022 at update 10,000. The corresponding changes at update 4,000 were below 0.001. This weakens the explanation that the different independent scales alone suppress the diffusion signal at reset. The probe cannot measure effects later in an episode or over training.

## How to separate schedule effects from run variability

Use one frozen launcher and interleave fresh DP and IID runs under both schedule horizons. Stop every run at 10,000 updates. Pair new seeds across all four conditions and repeat some identical seed and schedule combinations to measure run-to-run spread. Compare the change in DP's margin against IID in fixed play at the same update. Record the learning curves and first ADR changes separately. The [launcher](../../../research/human_priors/README.md#reproduce-the-e021-training-protocol) accepts `--schedule-updates 20360` or `--schedule-updates 40691` independently of the stop. No new training was launched for this comparison.

## Reproduction

The [training data](allegro-training.csv) contain 2,250 windows. In both training and evaluation we pooled logged `goals_per_episode` by completed episode count per training seed, including zero-pose episodes exactly once. A window without completions would be unavailable. We averaged seeds 101–105 equally. Intervals use paired differences across those five seeds and four degrees of freedom. The first ADR change is the rollout containing the first logged boundary change. Checkpoint columns are filled every 2,000 updates.

The RMS in the training logs includes all exploration after clipping and action smoothing. The [CPU actor probe](first-actions.csv) and [noise swap](noise-swap.csv) measure clipped commands before smoothing. They use the saved E022 DP seed 101 initial observations at update zero. Each noise comparison uses 64 paired draws per observation, repeated four-frame histories and fixed random seeds 42 and 43.

From the repository root, replot and print the paired comparisons with Python and Matplotlib.

```bash
D=docs/experiments/human-priors
python3 -B "$D/plot_comparison.py" "$D/allegro-training.csv" "$D/allegro-comparison.png" \
  "$D/fixed-10000.csv" "$D/allegro-fixed-play.png"
```

To rebuild the tables, supply trusted private study roots `E021` and `E022`, the separate comparison output directory `OUT` and the DeXtreme host environment. Use the E022 frozen checkout and the same host, packages and compatibility paths as its evaluator. Set `D` to the absolute path to this report directory. Run the CPU commands from the host directory with the DeXtreme interpreter.

The [fixed-play scorer command](reproduction.md#deterministic-evaluation-is-still-outstanding) uses the joint-absolute bundle for both methods. Supply `491520000` steps and `--full`. For each E021 policy and E022 training seed 105 use `$OUT/scores/<study>/<training seed>/<arm>/<evaluation seed>.json` with the adjacent `.initial.npy` file. E021 checkpoints are under `core/<training seed>/<arm>/update-10000.pth`, E022 under `allegro/core/`. The collector reads E022 training seeds 101–104 from the original `eval/allegro/` directories.

```bash
export CUDA_VISIBLE_DEVICES=""
"$HOST_PYTHON" -B "$D/allegro_dynamics.py" "$E021" "$E022" > "$OUT/allegro-training.csv"
"$HOST_PYTHON" -B "$D/first_actions.py" "$E021" "$E022" > "$OUT/first-actions.csv"
"$HOST_PYTHON" -B "$D/first_actions.py" "$E021" "$E022" --swap > "$OUT/noise-swap.csv"
"$HOST_PYTHON" -B "$D/fixed_scores.py" "$E021" "$E022" "$OUT/scores" > "$OUT/fixed-10000.csv"
```
