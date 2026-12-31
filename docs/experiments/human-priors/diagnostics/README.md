# Why E021 and E022 disagree on Allegro

**December 31, 2026.** On seed 101, the A100 repeat recovered E021’s training ranking at 10,000 updates. Diffusion Posture (DP) averaged **14.29 mean poses per episode** over the last 200 updates, ahead of IID at **11.40**. The margin on this seed was +5.13 in E021, −11.80 in E022 and +2.89 in the [completed repeat](#overnight-seed-101). We selected this seed for its large historical swing and an available pilot. The [eight fresh seeds](../replication/README.md) will test whether the advantage generalizes.

**December 30, 2026.** Extending E022’s budget also changed the actor learning rate at the original stop. We observed substantial variation with the schedule held fixed. The evidence does not establish that either one caused the entire reversal. The [submitted eight-seed replication](../replication/README.md) restores E021’s 20,360-update decay, stops at 10,000 updates and includes a longer-schedule control and same-seed repeats.

## What changed at the original stop

Each value below is **training mean poses per episode** over updates 9,801–10,000. For each seed we pool the ten `goals_per_episode` values by completed episode count, including zero-pose episodes once. A window without completions would be unavailable. We average seeds 101–105 equally. Intervals use paired differences across those five training seeds.

| Study | Actor decay horizon | DP | IID | EigenDExplore | DP − IID [95% t interval] |
|---|---:|---:|---:|---:|---:|
| [E021](../../../experiment_logbook.md#e021) | 20,360 | 13.61 | 10.36 | 7.09 | +3.25 [−2.87, +9.38] |
| [E022](../../../experiment_logbook.md#e022) | 40,691 | 7.96 | 12.47 | 9.70 | −4.50 [−12.26, +3.25] |

Diffusion Posture (DP) dropped by 5.65 and IID improved by 2.11 mean poses per episode. The paired change was −7.75 [−19.79, +4.28]. Seeds 101 and 104 contributed 84% of the reversal. E021 DP beat EigenDExplore on five seeds and IID on three. DP had been selected from six methods, which makes a fresh comparison especially useful.

Extending the planned training budget also stretched the actor’s linear learning-rate schedule through `max_iterations`. The [launcher](../../../../research/human_priors/launch.py) now exposes the two controls separately. The saved rate at update *u* is `0.000001 + 0.000099 × (1 − u / horizon)`. At update 10,000 that gives 0.00005138 for E021 and 0.00007567 for E022, a 47.3% increase. The critic stayed at 0.00005. The [archive audit](../reproduction.md) found matching prior exports, initial policies and almost all settings. Both studies started fresh.

**Fixed-play evaluation.** At the same checkpoint, the earlier [matched evaluation](../allegro-comparison.md) found 1.15 for DP versus 0.74 for IID in E021, then 0.68 versus 1.00 in E022, in mean poses per episode. Seed 103 contributed most of E021’s evaluation advantage. The evaluation results are separate from the training endpoint. No original A40 policies were available here for new scoring.

## When the gap opened

**DP overtook IID at update 4,600 in E021 and stayed ahead in every subsequent 200-update window through 10,000.** In E022 the first positive five-seed margin came at 17,800. E021’s lead had already emerged when the first DP randomization boundary moved.

We read tracking histories for four methods, five seeds and two studies. The [history reader](history.py) reconstructed all 2,250 stored [training windows](../allegro-training.csv) for the three methods represented there, including their episode counts, clipping and smoothed exploration RMS. It also recovered the missing EigenDExplore comparison and the later Allegro histories. The [derived table](history.csv) records each seed separately.

- DP in E022 was behind its E021 counterpart on **all five seeds in every 200-update window from update 800 through 5,400**. At 800 the means were just 0.00074 and 0.00116 and the actor rates differed by 2.0%. At 4,000 the means were 0.26 and 0.84. The earliest logged DP [ADR boundary changes](../../../agent_logbook.md#a092) came at 5,274 in E021 and 6,351 in E022. Those changes happened too late to start the gap. Initial randomization was active throughout.
- The first of two consecutive windows reaching one mean pose per episode was delayed for DP by 3,000, 2,200, 1,000, 2,000 and 200 updates in seed order. IID reached the same level earlier in three E022 runs. The actor policy KL sampled every 20 updates over updates 8,001–10,000 rose for DP from 0.00896 to 0.01167. Mean KL also rose for IID, Posture PCA and EigenDExplore. Larger policy changes were common across methods.
- To ask how much timing matters, read each E022 curve at 10,000 plus that run’s delay relative to its E021 counterpart. Using the one-pose threshold gives 11.25 for DP versus 11.91 for IID. The adjusted DP − IID margin varies from −2.85 at a 0.01 threshold to +1.80 at five. This calculation conditions on learning and uses different budgets. It illustrates the timing sensitivity and cannot estimate a causal effect. At a common later update of 29,800, E022 averaged 11.49 versus 11.37.

## Independent A100 runs and the overnight check

![Training means by study through update 9,000, followed by separate log-scale seed 101 trajectories for DP and IID](training.png)

The [independent A100 archive](independent.csv) contains all six methods on seeds 106, 108, 109, 110 and 111. It used the E021 predictor and sampler, a 40,700-update decay and two processes per GPU. The trainer had checkpoint and resume changes, with no resume used. The last common checkpoint was 9,000 and the last shared full window was 9,200. Three of the five DP runs stopped before 10,000. No missing results were imputed.

| Training at 9,000 | DP | IID | EigenDExplore | DP − IID [95% t interval] |
|---|---:|---:|---:|---:|
| E021 | 12.35 | 8.74 | 6.11 | +3.61 [−3.06, +10.27] |
| E022 | 6.74 | 11.39 | 8.12 | −4.65 [−13.31, +4.01] |
| Independent A100 | 10.49 | 9.97 | 6.36 | +0.52 [−5.10, +6.14] |

At 9,200 the independent margin was +0.18 [−4.96, +5.32] mean poses per episode. The independent DP mean led IID in every window from 4,000 through 9,200 even with a long horizon. Hardware, seeds, code and concurrency differ across the A40 and A100 studies. Only comparisons within a row are paired. At 2,000 DP trailed IID on every seed in all three cohorts, even in E021. Early scores are a poor stopping rule for this question.

## Overnight seed 101

![Seed 101 training curves through 10,000 updates. DP finishes ahead of IID in E021 and the A100 repeat, while IID leads in E022.](seed101.png)

Both fresh runs shared one A100 and used the E021 trainer and 20,360-update decay. Both finished above their E021 counterparts. IID improved more than DP relative to E021, narrowing the lead. The table compares [200-update windows](repeat.csv) on seed 101 alone. All scores are training mean poses per episode.

| Update | E021 DP | E021 IID | E022 DP | E022 IID | A100 repeat DP | A100 repeat IID |
|---|---:|---:|---:|---:|---:|---:|
| 2,000 | 0.01145 | 0.02422 | 0.00061 | 0.11093 | 0.00573 | 0.00149 |
| 4,000 | 0.213 | 0.433 | 0.002 | 2.542 | 0.269 | 0.161 |
| 6,000 | 1.356 | 1.488 | 0.071 | 8.103 | 4.304 | 1.926 |
| 6,200 | 1.417 | 1.548 | 0.090 | 8.159 | 4.762 | 2.136 |
| 7,800 | 4.207 | 3.450 | 0.495 | 12.792 | 10.550 | 6.604 |
| 8,000 | 4.148 | 3.434 | 0.613 | 12.277 | 11.762 | 7.568 |
| 10,000 | 11.361 | 6.231 | 2.694 | 14.494 | 14.295 | 11.402 |

**Interim comparison, December 30 at 10:55 CST.** The fresh DP margin was +2.63 at 6,200 and +3.95 mean poses per episode at 7,800, the last shared window then available. DP first sustained one mean pose per episode at 5,000 updates and IID at 5,400. The repeat reached that DP threshold 800 updates earlier than E021 seed 101 and 3,800 earlier than E022 seed 101.

**Completed training, verified December 31.** Both runs exited successfully on December 30, IID at 10:33 CST and DP at 13:09 CST. The +2.89 margin over updates 9,801–10,000 includes 8,624 completed DP episodes and 9,390 IID episodes. The lead also holds over the final 1,000 and 2,000 updates, with episode-weighted margins of +3.17 and +3.30 mean poses per episode. We did no fixed-play evaluation on this pair. The repeat cannot isolate the schedule effect or establish the ranking across seeds.

Both runs used 3,072 environments and 16 ticks per update, ending at 491,520,000 transitions each. All 1,000-update checkpoints through 10,000 had the expected frame counts, finite actor weights, the original actor rate and the constant critic rate. The logged covariance fallback fraction was zero.

The [earlier A100 pilot and this repeat](paired.csv) used identical resolved training configurations except for output paths. Initial actor, critic and optimizer states matched for each method. At update 2,000 the pilot averaged 0.00168 DP versus 0.00715 IID and the repeat 0.00573 versus 0.00149 training mean poses per episode. Both were near zero. On the same 3,072 initial observations, clipped mean commands differed by RMS 0 at initialization, then 0.92 for DP and 1.12 for IID by 2,000 on the normalized [−1, 1] scale. Variation under a fixed schedule affects both methods.

## Does the cross-hand trainer change the DP update?

We exercised ten native one-update launches on the same A100. The [replay](replay.py) saved the original 3,072-lane, 16-tick rollout and fed the same observations, critic states, rewards, done flags and forecast reset masks back through the trainers. The simulator continued to step. The actor and PPO consumed the saved inputs. Scores from replay have no performance interpretation.

| Comparison against E021 | RMS action difference | RMS actor parameter difference after one PPO update |
|---|---:|---:|
| Fresh physics, same seed and E021 code | 0.0271 | 7.20 × 10⁻⁵ |
| Same inputs, native DP inference, same E021 code | 0.00125 | 1.22 × 10⁻⁵ |
| Same inputs, native DP inference, cross-hand code with E021 decay | 0.00107 | 1.12 × 10⁻⁵ |
| Same inputs and stored DP factors, cross-hand code with E021 decay | 0 | 0 |
| Same inputs and stored DP factors, cross-hand code with E022 decay | 0 | 1.15 × 10⁻⁶ |
| Same inputs, cuDNN tuning disabled for forecasts in both versions, E021 decay | 0 | 0 |
| Same inputs, cuDNN tuning disabled for forecasts in both versions, E022 decay | 0 | 4.96 × 10⁻⁶ |

The [tensor comparison](updates.csv) found exact agreement in the saved rollout, actor, critic and optimizer tensors under the short horizon with either controlled forecast path. The cross-hand edits generalize the Gaussian width and history size to other hands. For Allegro the width stays 16, the target factor norm stays 4 and the frozen predictor stays at update 88,000. These tests give no evidence for a change to the Allegro DP update from that generalization. They cover one PPO update.

**Where variation enters.** Native GPU inference produced different factors even when the original implementation saw identical inputs. Disabling only cuDNN autotuning around the diffusion forecast removed the discrepancy in this test. In two fresh E021 launches the [tick trace](trace.csv) showed identical initial observations and policy means. The action RMS difference was 0.00107 on tick 1. By tick 14 a single differing reset shifted 21 other lanes’ positions in the forecast batch. By tick 16 the action difference was 0.0760. The variable forecast batch can change which lane receives each draw. These observations establish sensitivity before the first optimizer update. They do not quantify its effect at 10,000. Keep native inference for the replication so that removing tuning does not introduce another treatment.

## Reproduce the checks

From this directory, use Python 3 to recalculate the paired estimates and Python with Matplotlib to render both figures. These use only the checked-in aggregate tables.

```bash
python3 -B analysis.py
MPLBACKEND=Agg python3 -B plot.py
```

To rebuild from trusted private sources, set `D` to this directory, `CACHE` to a private W&B cache, `LONG` to the independent study, `AUDIT` to the GPU diagnostic root, `PILOT` to the earlier local pilot directory and `OUT` to a new output directory. `history.py --download` uses the authenticated W&B read API. Omit that flag with cached histories. Use the DeXtreme environment for Torch-based checks. Run `paired.py` from the pinned host checkout with `research/dextreme_hands` on the module path.

```bash
python3 -B "$D/history.py" "$CACHE" "$OUT/history.csv" --download
python3 -B "$D/windows.py" "$LONG" > "$OUT/independent.csv"
python3 -B "$D/windows.py" "$AUDIT/replication" --repeat-stop 10000 > "$OUT/repeat.csv"
CUDA_VISIBLE_DEVICES="" python -B "$D/paired.py" "$PILOT" "$AUDIT" 10000 > "$OUT/paired.csv"
CUDA_VISIBLE_DEVICES="" python -B "$D/trace.py" "$AUDIT" > "$OUT/trace.csv"
CUDA_VISIBLE_DEVICES="" python -B "$D/compare_updates.py" "$AUDIT" repeat-old old-native \
  same-input-short same-input-long current-recorded new-recorded current-heuristic new-heuristic > "$OUT/updates.csv"
```

For a fresh GPU audit use separate [prepared training environments](../../../../research/human_priors/HANDOFF.md) for the committed E021 trainer (`b1fa686`), E022 trainer (`c955285`) and the latter with an explicit schedule option (`c81b837`). All use DPPO `fb6c91f`, host `aeed298` and the pinned priors. The original tracking metadata names the parent revisions before the experiment edits were committed. These reconstructions use the committed implementations. The private A40 snapshots were unavailable.

Start from the original joint-absolute training template with `max_iterations=20360`. With the chosen checkout on `PYTHONPATH`, set `PLAN` to that template’s launch JSON, `INPUTS` to the verified prior directory and `NAME` to a fresh destination below `AUDIT`. Run the following command for each label, appending `--schedule-updates 20360` only under `c81b837`.

```bash
python -B "$D/replay.py" "$PLAN" "$AUDIT/$NAME" DP 101 1 \
  --paired "$INPUTS/paired.npz" --ema "$INPUTS/ema.pt"
```

| Trainer | Native, fresh physics | Native, replay | Recorded factors | Tuning off for forecasts |
|---|---|---|---|---|
| `b1fa686` | `first-old`, `repeat-old` | `old-native` | — | `old-heuristic` |
| `c81b837` | — | `same-input-short` | `current-recorded` | `current-heuristic` |
| `c955285` | — | `same-input-long` | `new-recorded` | `new-heuristic` |

Run `first-old` first. Leave `REPLAY_FROM` unset for fresh physics and set it to `$AUDIT/first-old` for all other columns. Set `FORECAST_MODE` to `native`, `recorded` or `heuristic` as indicated. Numerical differences can vary by launch. The overnight pair used no replay variables, the E021 trainer and a separate fresh process per arm under CUDA MPS on one A100. With `ARM` set to `DP` or `IID`, the command was

```bash
python -Bu -m research.human_priors.launch "$PLAN" "$AUDIT/replication/$ARM" "$ARM" 101 10000 \
  --paired "$INPUTS/paired.npz" --ema "$INPUTS/ema.pt"
```
