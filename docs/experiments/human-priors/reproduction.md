# Can we reproduce the Allegro diffusion result?

**December 28, 2026.** The [E021 training report](README.md) reproduces exactly from the saved runs. Whether fresh training reliably reproduces its ranking remains open. This audit used existing checkpoints, logs and CPU replay. No simulator run was launched.

## Compare the same five training seeds

Both studies started new Allegro policies. Each cell below is **training mean poses per episode** at 491,520,000 transitions. For each seed, pool completed episodes across updates 9,801–10,000, including those with zero poses. Then average seeds 101–105 equally. This uses the later five-seed logs for the ongoing study, beyond the [earlier four-seed snapshot](../cross-hand-rl/README.md).

| Exploration | E021 | Three-hand study, Allegro |
|---|---:|---:|
| IID | 10.36 | 12.47 |
| EigenDExplore | 7.09 | 9.70 |
| Posture PCA | 7.65 | 9.61 |
| Diffusion Posture | 13.61 | 7.96 |

| Diffusion Posture training | 101 | 102 | 103 | 104 | 105 |
|---|---:|---:|---:|---:|---:|
| E021 | 11.36 | 11.30 | 18.96 | 14.55 | 11.89 |
| Three-hand study | 2.69 | 4.21 | 11.35 | 5.10 | 16.47 |

Diffusion declined on four seeds. The paired change was −5.65 mean poses per episode, with a descriptive 95% t interval of [−12.84, +1.54] across five differences. Even within E021, diffusion beat IID on only three seeds. Its interval against IID included zero. Selecting the highest of six training averages makes independent replication particularly important.

## What changed

**The actor learning-rate schedule changed from the first update.** E021 stopped at update 10,000 with a 20,360-update linear decay horizon. The three-hand study uses 40,691 for both. The saved actor optimizer rates at update 10,000 were 0.0000513752 and 0.0000756703, respectively. Both started at 0.0001 and decay toward 0.000001. The central critic stayed at 0.00005. The horizon is the only training setting that differed in the archived launch commands and Hydra configs across the 20 matched pairs after excluding output paths.

**The simulator produced different trajectories even within E021.** The seed 101 pilot and core run shared their training configuration, initial networks and optimizer states. For diffusion, first-rollout action clipping was 0.288996 in the pilot and 0.288986 in core. The last 200 updates through update 2,000 averaged 0.00083 and 0.01145 mean poses per episode. These are both early, near-zero scores. The repeat establishes that a seed alone does not reproduce the trajectory. It cannot estimate variability at update 10,000.

Training also adapts domain randomization to performance. At update 10,000, all five E021 diffusion checkpoints had some randomization ranges different from initialization. Only two of five in the later study did. These are outcomes of training. Neither the schedule nor randomization can be identified as the cause of the reversal from these two sweeps.

## What matched

- **Data and weights.** Both studies and the local copy of the [pinned private release](../../../research/human_priors/HANDOFF.md) have byte-identical `paired.npz`, `ema.pt`, `fit.json` and `validation.json`. The EMA tensors match the selected update 88,000 of the E021 replica. Use that export even though the [original proposal](../../human-priors-for-ppo-exploration.md) mentioned update 82,000.
- **Initialization.** All 20 shared seed and method pairs have identical initial mean networks, critics, normalizers, optimizer states, saved initial randomization settings and coordinate exports. The only model tensor discrepancy was in EigenDExplore log scales for seeds 103–105, at most 5.96 × 10⁻⁸.
- **Exploration.** The frozen predictors and Gaussian implementations matched exactly on CPU for eight synthetic lanes over 16 ticks with staggered resets. We checked history, posture factors, covariance, sampled actions, log probabilities, entropy and KL. This tests the sampling path on identical inputs, without GPU physics or a full PPO update.
- **Reporting.** The E021 exporter rebuilt all 1,500 windows from the 30 runs byte for byte. The goal bonus divided by 250 agreed with `goals_per_episode` in all 25,000 logged intervals checked across the two studies. The exporter now checks the schedule and uses the training limit of 50. Its old upper bound of 30 never affected a saved point.

## How much of the method might be necessary?

The question is whether a human-trained forecast helps PPO discover useful coordinated finger movements. For each history, take the four forecast offsets from the training mean as columns of $D$. Let $u$ be the unit vector from that mean to the current observed posture. The share of structured variance in this one direction is

$$
\frac{\lVert D^\top u\rVert^2}{\lVert D\rVert_F^2}.
$$

| Inputs to the frozen E021 prior | Share along the current posture direction |
|---|---:|
| 1,024 evenly spaced held-out human histories | 89.4% |
| 1,024 initial Allegro play observations, each repeated for four frames | 97.4% |

These CPU diagnostics use seed 42, batches of 32 and the original four forecasts. The second row uses the saved initial observations for the later diffusion run, training seed 101, update 0, evaluation seed 303. Neither set measures states encountered later while manipulating the cube. Fractions describe the structured component before action clipping, excluding independent noise.

A simple control would keep the same PPO actor, independent noise, refresh timing and variance budget. Replace the four forecasts with **one Gaussian scalar multiplying the current posture direction**. For 16 joints the structured perturbation would be $\sqrt{8}\,u z$ with $z$ standard normal, retaining the isotropic fallback at zero offset. Only the human mean is needed. This removes the U-Net and history buffer. It also removes predicted motion, so equivalence in reward must be tested. Keep the original method fixed for reproduction.

## Recheck the evidence

From the repository root, use the DeXtreme Python with PyTorch 2.4.1, NumPy, OmegaConf and einops. Supply trusted private study roots, including the frozen source directories, the original replica, validation histories and the later study's initial observation file. The audit reads both archives without writing to them.

```bash
"$HOST_PYTHON" -B docs/experiments/human-priors/audit.py "$E021" "$E022"
```

For a fresh replication, follow the [E021 launch instructions](../../../research/human_priors/README.md#reproduce-the-e021-training-protocol). The old launcher in the three-hand checkout forced a 40,691-update horizon even for shorter stops. The revised launcher accepts an explicit horizon. Dry runs reproduced the 42 E021 smoke, pilot and core commands and the 20 later Allegro commands apart from output paths. Use a fresh directory for each trial. To generate a separate report, copy [report.py](report.py) to a new report directory before running it on the new study root.

## Deterministic evaluation is still outstanding

**December 29, 2026 update.** The [fixed-play comparison](allegro-comparison.md) covers the 10,000-update Diffusion Posture and IID checkpoints for all five Allegro seeds in each study. The December 28 audit and instructions below predate these scores. The full six-method learning curves remain open.

All 330 E021 checkpoint archives have readable ZIP directories. All 30 final actors loaded strictly through the [scorer](../../../research/dextreme_hands/score.py) and produced finite actions on a CPU observation batch. These checks do not measure policy performance.

The least expensive first check is to score the existing actors before retraining. Use the host and 1,024-lane bundle setup from the [fixed-play instructions](../../../research/human_priors/README.md#deterministic-evaluation-of-the-2b-comparison). The 2B grid wrapper requires a different protocol. For E021, invoke the underlying scorer from the host directory with absolute paths, using the Eigen bundle for EigenDExplore and the joint-absolute bundle otherwise. For example, for one checkpoint in an allocated GPU job, with a fresh output directory,

```bash
export FIXED_PLAY=1 ACTION_BENCH_BUNDLE="$PLAY/joint_absolute/bundle"
unset PPO_TASK_CONFIG EIGENDEXPLORE_SETTINGS
mkdir -p "$OUT"
for seed in 303 404 505; do
  "$HOST_PYTHON" "$REPO/research/dextreme_hands/score.py" allegro "$OUT/$seed.json" \
    "$E021/core/101/DP/update-10000.pth" 491520000 --seed "$seed" --full
done
```

Keep E021 output separate from the 2B grid. Each file must contain 1,024 completed episodes and zero capped fraction. Pool `metrics.goals_per_episode` by completed episodes. The [planned comparison](../../human-priors-for-ppo-exploration.md#4-run-order-and-evaluation) uses all 11 checkpoints and training seeds as replicates. Fixed play caps episodes at 30 poses. Scoring the saved actors tests whether the training lead survives removing exploration under common play settings. Only independent training under the original schedule can establish repeatability.
