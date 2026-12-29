# E021 · Allegro training results

All 30 recurrent PPO runs finished. Diffusion posture had the highest final training mean, but neither planned movement-versus-posture contrast established a consistent advantage. These results include exploration and adaptive domain randomization.

**December 29, 2026 update.** The [Allegro comparison](allegro-comparison.md) examines the reversal in the later study and scores Diffusion Posture and IID at update 10,000 in both studies. The full [planned deterministic evaluation](../../human-priors-for-ppo-exploration.md#4-run-order-and-evaluation) remains outstanding.

## Did any method beat both baselines?

**Only diffusion posture averaged more poses per episode than both baselines.** It beat EigenDExplore on all five seeds and IID on seeds 101, 103 and 104. Its advantage over IID remains uncertain. No candidate demonstrated a consistent gain over both.

![Diffusion posture is the only method whose paired interval is wholly positive against EigenDExplore. All four intervals span zero against IID.](baselines.png)

Differences below are in mean poses per episode for the final 200 training updates. Each bracket gives a descriptive paired 95% t interval. Wins count positive differences out of five matched seeds. These comparisons were requested after training and are exploratory, with no adjustment for multiple comparisons.

| Candidate | Δ vs EigenDExplore [95% interval] | Wins | Δ vs IID [95% interval] | Wins | Beat both on same seed |
|---|---:|---:|---:|---:|---:|
| Diffusion posture | **+6.52 [1.84, 11.20]** | 5/5 | **+3.25 [−2.87, 9.38]** | 3/5 | 3/5 |
| Diffusion movement | +3.24 [−4.50, 10.98] | 3/5 | −0.03 [−7.83, 7.78] | 3/5 | 2/5 |
| Movement PCA | +2.55 [−6.92, 12.01] | 3/5 | −0.72 [−6.51, 5.06] | 2/5 | 1/5 |
| Posture PCA | +0.56 [−3.05, 4.18] | 3/5 | −2.71 [−7.88, 2.47] | 1/5 | 0/5 |

## Final 200 training updates

All performance columns are **mean poses per episode**. Hours are mean elapsed training hours per run on one A40, measured after initialization through the final update, before the final checkpoint write.

| Exploration | 101 | 102 | 103 | 104 | 105 | Five-seed mean | Hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| IID | 6.23 | 12.44 | 12.10 | 6.33 | 14.70 | 10.36 | 8.98 |
| EigenDExplore | 0.36 | 4.23 | 10.10 | 13.12 | 7.64 | 7.09 | 10.85 |
| Posture PCA (P) | 1.01 | 9.36 | 10.17 | 10.16 | 7.57 | 7.65 | 10.27 |
| Movement PCA (T) | 12.81 | 11.65 | 7.62 | 6.44 | 9.66 | 9.64 | 10.70 |
| Diffusion posture (DP) | 11.36 | 11.30 | 18.96 | 14.55 | 11.89 | **13.61** | 11.21 |
| Diffusion movement (DT) | 10.63 | 11.66 | 15.16 | 10.18 | 4.03 | 10.33 | 11.51 |

Each point pools ten consecutive 20-update windows using the number of completed episodes as weights. Episodes finishing in the window count once, including those with zero poses. Each seed then contributes equally. Updates 9,801–10,000 define the final point. The [CSV](training.csv) preserves 50 nonoverlapping windows per run.

![Six panels showing all five training seeds and their mean for each exploration method](training.png)

## Paired differences

Differences use unrounded means in poses per episode. The descriptive 95% t intervals use five paired seeds and four degrees of freedom. DP versus IID is an additional reference comparison.

| Difference | 101 | 102 | 103 | 104 | 105 | Mean | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---|
| T − P | +11.80 | +2.29 | −2.55 | −3.72 | +2.09 | +1.98 | [−5.61, 9.58] |
| DT − DP | −0.73 | +0.37 | −3.80 | −4.37 | −7.86 | −3.28 | [−7.31, 0.76] |
| DP − IID | +5.13 | −1.14 | +6.86 | +8.22 | −2.81 | +3.25 | [−2.87, 9.38] |

Seed 101 accounts for more than the entire average advantage of T over P. DT trailed DP on four seeds despite stronger alignment with held-out human motion. DP beat IID on three seeds. These training comparisons cannot establish which mean actor performs best under fixed play settings.

## Reproduction

**December 28, 2026.** The [reproduction audit](reproduction.md) rebuilt the original training CSV, compared the two frozen samplers and checked the saved optimizers. For a new run use the [E021 settings](../../../research/human_priors/README.md#reproduce-the-e021-training-protocol). The current defaults train for 2B steps with a different learning-rate schedule.

Use the [handoff](../../../research/human_priors/HANDOFF.md) for the pinned private inputs and the [training commands](../../../research/human_priors/README.md) for the six arms. The frozen launch tree was based on a74dd93 with the research adapter later committed in b1fa686, DPPO fb6c91f and DeXtreme host aeed298. The pose-only EMA was selected at update 88,000 of the 100,000-update replica. P and T use rank four. DP and DT share four forecast trajectories per history through reverse index 15, refreshed every five control ticks, with different reference poses.

All arms used 3,072 lanes × 16 ticks for 10,000 updates (491,520,000 transitions per run) on a 20,360-update linear schedule. The separate pilot is excluded. Full float32 matrix multiplication and disabled torch.compile were common to all arms. The initial P seed 102 launch failed before training during shared directory creation. Its successful retry and both seed 105 diffusion runs used interactive GPUs, as recorded in [A080](../../agent_logbook.md#a080).

From the checkout with NumPy and Matplotlib, run the first command to replot the saved CSV or the second to rebuild it from the private study root.

```bash
python3 docs/experiments/human-priors/report.py
python3 docs/experiments/human-priors/report.py "$STUDY"
```

The exporter reads `core/<seed>/<arm>/{protocol.json,performance.jsonl,progress.jsonl,complete}`. The same directories contain `update-<n>.pth` at 0 and every 1,000 updates. The full protocol scores those checkpoints with exploration disabled on evaluation seeds 303, 404 and 505, with 1,024 full episodes per seed. Compute the normalized area under those curves in mean poses per episode.
