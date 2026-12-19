# Cross-hand rollouts • interim results

**December 19, 2026 at 12:04 CST · 233 of 500 transfer policies evaluated.** All 50 Ambient quarter-split comparisons are complete. Both mappings beat both 40k scratch controls at 50k and 100k samples in every direction targeting Allegro or Wuji. At 500k and 1M they lost to the better scratch control in every case. The two directions targeting Sharpa are inconclusive. Its teacher completed just five poses in 3,072 episodes.

![Five directions comparing Ambient with Gaussian and diffusion scratch over five target sample budgets](quarter.png)

## Quarter split at 100k target samples

Each cell counts completed target poses across 3,072 full simulator episodes. Higher is better. Scratch controls are shared across sources for a given target.

| Source → target | Scratch diffusion | Scratch Gaussian | Ambient tips | Ambient joints + tips |
|---|---:|---:|---:|---:|
| Wuji → Allegro | 2,748 | 2,955 | 4,388 | 4,866 |
| Sharpa → Allegro | 2,748 | 2,955 | 5,483 | 5,493 |
| Sharpa → Wuji | 4,252 | 5,344 | 8,844 | 9,669 |
| Allegro → Sharpa | 1 | 2 | 2 | 2 |
| Wuji → Sharpa | 1 | 2 | 2 | 2 |

## Which noise schedules beat both 40k scratch policies?

Each entry counts strict wins out of six comparisons (three directions targeting Allegro or Wuji × two mappings). Only schedules with all 50 results appear here. Sharpa-target scores remain in the files and chart.

| Pretraining noise | Fine-tuning noise | 25k | 50k | 100k | 500k | 1M |
|---|---|---:|---:|---:|---:|---:|
| 0.25–1 | 0–0.25 | 3 | 6 | 6 | 0 | 0 |
| 0.25–1 | 0–1 | 0 | 0 | 1 | 1 | 1 |
| 0–1 | 0–0.25 | 2 | 6 | 6 | 0 | 0 |
| 0–1 | 0–1 | 0 | 2 | 2 | 3 | 1 |

Low-noise fine-tuning also won at 50k and 100k after full-range pretraining. The win counts therefore cannot establish that high-noise-only pretraining is necessary. One training seed per condition limits inference. The six comparisons share baselines and are not independent replications.

## Protocol and coverage

- Pretrain for 20k updates on 10M retargeted pairs and fine-tune for 20k on target data. The palm mapping fits fingertip positions with joint continuity. The joint mapping adds an angle penalty for corresponding joints. See [mapping diagnostics](mappings.csv).
- Match scratch by total optimizer updates (40k), or compare with target-only updates (20k). GPU time can differ. All five matched budgets are complete. The 5M and 10M scratch extensions at 20k remain pending for Allegro and Sharpa. Wuji uses the [previous controls](../wuji-scratch40/).
- Four discrete diffusion steps run from noisy to clean. The quarter split trains on indices 1–3 then 0. The 0.5 split has 33 of 50 scores. Five further schedules have no completed scores in this snapshot. See the [full queue](../../../research/ppo_bc/cross_study.py).
- Training seed 101. Each score sums 1,024 post-startup episodes for each of seeds 303, 404 and 505. No scored episodes hit the 26k cap. A single episode can complete multiple poses.
- [Quarter split with paired differences](ambient.csv) · [All completed scores](comparison.csv) · [Per-seed metrics](per-seed.csv). Positive differences favor transfer. Missing runs are omitted.

From the study root with its environment loaded, run `python3 "$BC_REPO/research/ppo_bc/cross_report.py" "$REPORT"` for a fresh snapshot in a new directory. Add `--final` once all 588 tasks finish. Run [plot.py](plot.py) alongside the resulting comparison CSV to regenerate the chart.
