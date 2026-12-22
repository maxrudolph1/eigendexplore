# Cross-embodiment diffusion BC

**22 December 2026 · Six directed transfers · 600 policies · Before RL**

At **100k target examples**, Sharpa was the strongest source for both Allegro and Wuji under the same training schedule. With joint matching, Sharpa demonstrations raised completed poses by **100% on Allegro** and **127% on Wuji** relative to target-only diffusion BC at 40k updates. At 500k and 1M examples, target-only training won decisively under this schedule.

The experiments trained a separate policy for each source and target. They tested sequential pretraining and adaptation. Simultaneous training on pooled hands remains untested.

## Which source helps each target?

Each score counts completed poses across 3,072 full episodes at 100k target examples. Higher is better. Compare rows within a target. Both transfer columns use the same quarter split, with source training on the three noisiest diffusion steps and target training on the cleanest. The last column compares joints + tips with 40k diffusion.

| Source → target | Diffusion 20k | Diffusion 40k | Gaussian 40k | Tips | Joints + tips | Gain |
|---|---:|---:|---:|---:|---:|---:|
| Wuji → Allegro | 2,921 | 2,748 | 2,955 | 4,388 | 4,866 | +77% |
| Sharpa → Allegro | 2,921 | 2,748 | 2,955 | 5,483 | **5,493** | +100% |
| Allegro → Wuji | 5,141 | 4,252 | 5,344 | 5,948 | 6,486 | +53% |
| Sharpa → Wuji | 5,141 | 4,252 | 5,344 | 8,844 | **9,669** | +127% |
| Allegro → Sharpa | 0 | 1 | 2 | 2 | 2 | — |
| Wuji → Sharpa | 0 | 1 | 2 | 2 | 2 | — |

**Source choice mattered more than joint matching at 100k.** Switching to Sharpa as the source added 627 poses on Allegro and 3,183 on Wuji with joint matching. Adding the joint penalty to fingertip fitting improved scores by 10–478 on Allegro and 538–825 on Wuji. Sharpa also led with fingertips alone.

**Sharpa as a target remains inconclusive.** Its teacher completed five poses. All 200 transfers into Sharpa scored 0–10, so percentage gains would exaggerate tiny differences. This limits conclusions about transferring *to* Sharpa.

## How much target data makes transfer useful?

![Joint-matched quarter split gains over 40k diffusion. All four directions improve at 50k and 100k, then lose at 500k and 1M.](bc-gains.png)

The heatmap holds the mapping and schedule fixed. At 25k, even the strongest joint-matched policy shown completed only 247 poses. At 50k, both Allegro → Wuji mappings beat both 40k controls but fell below the 20k Gaussian score of 970. At 100k, all eight transfers beat every scratch control, including 20k Gaussian (2,876 for Allegro and 5,900 for Wuji). At 500k, Sharpa → Wuji scored 19,658 against 53,029 for 40k diffusion.

## Which denoising steps should each hand teach?

Each cell counts strict wins over **both** 40k controls out of eight comparisons (four directions into Allegro or Wuji × two mappings). These are four of the ten schedules. All use four steps at inference.

| Source steps | Target steps | 25k | 50k | 100k | 500k | 1M |
|---|---|---:|---:|---:|---:|---:|
| Three noisiest | Cleanest | 3 | 8 | 8 | 0 | 0 |
| All | Cleanest | 2 | 6 | 7 | 0 | 0 |
| Three noisiest | All | 0 | 0 | 1 | 1 | 1 |
| All | All | 0 | 2 | 2 | 3 | 1 |

At 100k, keeping the same source checkpoints and expanding target training from the cleanest step to all steps reduced wins from eight to one. For joint-matched Allegro → Wuji the score fell from 6,486 to 3,219. Restricting source training had a smaller effect on win counts. Without a target-only cleanest-step control, we cannot isolate how much of the gain came from source data.

## Evidence and limits

- Each transfer used 10M retargeted source pairs for 20k updates and native target examples for another 20k. The fingertip fit includes joint continuity. Joint matching adds a 12 mm/rad angle penalty. The 40k controls match total updates and the 20k controls match target updates. Data exposure, optimizer restarts and GPU time differ.
- Training used seed 101. Evaluation used 1,024 post-startup episodes per seed (303, 404, 505). Episodes can contain multiple poses. Shared controls and a single training seed limit generalization.
- [All 600 comparisons and four controls per row](six-directions.csv) combine [Allegro → Wuji](../wuji-transfer/README.md), [Wuji controls](../wuji-scratch40/comparison.csv) and [five other directions](README.md). Run `python3 docs/experiments/cross-hand/compare_bc.py` with Matplotlib from the repository root to verify seed totals and rebuild the CSV and chart.
