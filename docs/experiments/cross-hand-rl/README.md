# Cross-hand exploration before the Wuji retries

[Implemented method](method.md) · [E022](../../experiment_logbook.md#e022) · [Launch record](../../agent_logbook.md#a084) · [Deterministic evaluation](../../agent_logbook.md#a085)

On Allegro, IID led deterministic evaluation on each of four paired seeds at update 8,000. Posture PCA had the highest training mean at the last shared training window. These are interim comparisons at different stages of learning.

![Allegro training and deterministic evaluation by environment transitions for four exploration methods](allegro.png)

The panels use different vertical scales and end at the last common point in each series. Evaluation lagged training. Only seven of the sixteen paired runs had evaluation results at update 10,000.

## Allegro

All scores are **mean poses per episode** across training seeds 101–104. Each training row covers the 200 updates ending at the indicated update. Each evaluation uses one checkpoint per training seed and 3,072 completed episodes per checkpoint.

| Protocol | Update | Transitions | IID | EigenDExplore | Posture PCA | Diffusion Posture |
|---|---:|---:|---:|---:|---:|---:|
| Deterministic evaluation | 8,000 | 393,216,000 | 0.856 | 0.340 | 0.368 | 0.260 |
| Training | 8,000 | 393,216,000 | 9.793 | 5.070 | 5.305 | 3.570 |
| Training | 10,000 | 491,520,000 | 12.564 | 9.564 | 9.789 | 5.837 |
| Training | 17,600 | 865,075,200 | 12.840 | 12.365 | 13.113 | 10.957 |

Diffusion Posture trailed all three alternatives on each seed in the last training window. The gap between training and evaluation at 8,000 deserves investigation. Evaluation uses the actor mean and a fixed randomization preset while training samples actions under adaptive randomization. Changing both prevents isolating either effect.

[The earlier Allegro study](../human-priors/README.md) recorded 13.61 for Diffusion Posture and 10.36 for IID in **training** at update 10,000. That comparison included seed 105 and used a 20,360-update learning-rate schedule. These fresh runs use a 40,691-update schedule. The reversal in training order warrants replication across all five seeds. E021 had no corresponding deterministic evaluation.

## Wuji and Sharpa

For Wuji seed 101 at updates 16,601–16,800, training mean poses per episode reached 10.572 for IID, 10.259 for EigenDExplore and 10.418 for Posture PCA. **Diffusion Posture remained at 0.0016.** Check the other seeds and the hand-specific forecast and action statistics before attributing this to the prior. The only Wuji diffusion evaluation was at initialization.

Sharpa had only seed 101 for IID, EigenDExplore and Posture PCA. The shortest run had reached 160 updates. There was no common full training window, diffusion run or evaluation in the snapshot.

## Snapshot and reproduction

Reconstructed on 2026-12-27 from the last complete publisher pass at 12:58:52 −0600, 26 seconds before the [Wuji resubmission](../../agent_logbook.md#a087). The cutoff is what the publisher had observed for each run. It excludes later backfills. No run had completed 2B transitions.

| Hand | Training runs visible out of 20 | Completed checkpoint evaluations |
|---|---:|---:|
| Allegro | 16 | 87 |
| Wuji | 16 | 36 |
| Sharpa | 3 | 0 |

The [training data](training.csv) include trailing partial windows. The [evaluation data](evaluation.csv) include all available checkpoints, including initialization. In both files P denotes Posture PCA and DP denotes Diffusion Posture. Pool goals_per_episode within each training seed using completed episode counts as weights, including zero-pose episodes. Average paired training seeds equally. A window with no completed episodes has no score. Treat seeds as replicates.

From the repository root with Matplotlib installed, regenerate the figure with the first command. The second command rebuilds both tables and the figure from the original study directory, including the publisher log, performance histories and evaluation files.

```bash
python3 docs/experiments/cross-hand-rl/report.py
python3 docs/experiments/cross-hand-rl/report.py "$ROOT"
```

The frozen study used base commit `c6ddf22` with the cross-hand research changes recorded alongside this report and DPPO checkout `fb6c91f`. The model directory matches the parent repository's pin. Follow the [adapter instructions](../../../research/human_priors/README.md) to prepare hand-specific inputs and local launch plans. For a fresh Allegro diffusion trial with an unused output directory, run

```bash
python -m research.human_priors.launch "$STUDY/joint_absolute/launch.json" \
  "$STUDY/core/101/DP" DP 101 40691 --hand allegro \
  --paired "$STUDY/paired.npz" --ema "$STUDY/ema.pt"
```

Raw inputs, EMA weights and PPO checkpoints remain external. The [publisher](../../agent_logbook.md#a086) uses group and tag `cross_hand_rl_12262026` in [human-priors](https://wandb.ai/maxrudolph/human-priors). The live dashboard can include later runs.
