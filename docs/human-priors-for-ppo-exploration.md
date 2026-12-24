# Should a dexterous hand explore human postures or human movements?

**Proposed experiment · Allegro DeXtreme · Recurrent Gaussian PPO**  
**Status** — Design for review. No training runs or new results.

A pinch may occur often in human recordings. Once the hand has grasped a cube, rolling it may require the thumb and index finger to move in opposite directions. **Does PPO learn cube reorientation faster when exploration follows human joint displacements than when it follows variation across human postures?**

The human recordings come from other tasks. We use them to choose which joints to perturb together. PPO learns the direction and magnitude of the task action from reward. Every proposed perturbation has zero mean before action clipping. The deployed policy uses only the recurrent actor’s mean.

## 1. Primary comparisons

| Comparison | Hold fixed | What a positive result would support |
|---|---|---|
| **T − P** · Movement PCA versus posture PCA | Human frames, rank, noise budget, actor and training | A fixed basis fitted to displacements improves learning over one fitted to postures. |
| **DT − DP** · Predicted movement versus predicted posture | Frozen denoiser, history format, sampling procedure, cutoff and noise budget | Measuring a predicted pose relative to the current hand improves exploration over measuring it relative to the average hand. |

The first comparison tests what information to extract from human demonstrations. The second tests how to turn a forecast into an exploration direction. Both are required. A direct comparison of diffusion against EigenDExplore changes several things at once.

The earlier [cross-hand behavior cloning study](https://github.com/maxrudolph1/eigendexplore/blob/3c7eb0c532ba8d45b176e2a823c2680b9901bd8d/docs/experiments/cross-hand/diffusion-bc.md) motivates a separate noise-level test. With 100k target examples, all eight transfers into Allegro or Wuji using the three noisiest source steps and cleanest target step beat the matched 40k-update controls. Seven of eight also won when the source used all steps. These were robot-to-robot imitation experiments with one training seed. Whether early denoising helps human-guided RL remains open.

## 2. Build the priors from the same examples

Use the [EgoStand 6 Hz split](https://github.com/maxrudolph1/eigendexplore/blob/3c7eb0c532ba8d45b176e2a823c2680b9901bd8d/research/diffusion_bc/README.md) retargeted to right Allegro. Keep the original 347 training and 61 validation recordings. Use the [window loader](https://github.com/maxrudolph1/eigendexplore/blob/3c7eb0c532ba8d45b176e2a823c2680b9901bd8d/research/diffusion_bc/data.py) with history 4, previous targets 0, horizon 8 and stride 1. Include only contiguous windows, with no transitions across gaps, hands or episodes.

Map all 16 joint angles into the same normalized absolute-target coordinates used by PPO. Verify joint order, signs and limits against the simulator. Use measured hand poses from the actor’s observation before running normalization. The human model receives no cube state, goal, reward, privileged observation or robot command.

For each training window, let $h_i=(q_{i-3},\ldots,q_i)$, $x_i=q_i$ and $y_i=q_{i+1}$. One movement spans about 167 ms. Compute $\bar y$ as the mean of $y_i$ over training windows only.

### Fixed linear priors

Fit both bases from the same window indices. Use centered sample covariance for each.

| Arm | Data matrix, one row per window | Exploration factor before scaling |
|---|---|---|
| **P** · Posture PCA | $y_i$ | Top four eigenvectors of posture covariance, scaled by the square roots of their eigenvalues |
| **T** · Movement PCA | $y_i-x_i$ | Same construction on displacement covariance |

Keep rank four in both arms, even if the variance explained differs. Report the retained fraction. Refit P on the paired windows because the repository’s original [posture fitter](https://github.com/maxrudolph1/eigendexplore/blob/3c7eb0c532ba8d45b176e2a823c2680b9901bd8d/research/diffusion_bc/pca.py) includes frames too short to form these windows. Movement directions perturb absolute targets. The controller never integrates the sampled displacements.

**Pairing check.** Permute the $y_i$ rows across windows using seed 42 and recompute the movement basis offline. The posture covariance must stay unchanged. Compare the true and permuted movement spectra and subspace overlap. If T beats P, add the permuted movement basis as a PPO control to check whether temporal pairing itself explains the gain.

### Conditional diffusion priors

Freeze the [E001 pose-only U-Net](https://github.com/maxrudolph1/eigendexplore/blob/3c7eb0c532ba8d45b176e2a823c2680b9901bd8d/docs/experiment_logbook.md#e001) EMA checkpoint selected at update 82,000. Verify the checkpoint and split before use. This is an all-noise, 20-step model trained to forecast eight poses. Only the first forecast enters the primary study.

For each history, draw four independent reverse trajectories. Run steps 19 through 15 inclusive and take the [sampler’s clean prediction](https://github.com/maxrudolph1/eigendexplore/blob/3c7eb0c532ba8d45b176e2a823c2680b9901bd8d/research/diffusion_bc/policy.py) at step 15. Denote the four predicted next poses by $\hat y_k$. Use the same clean-pose clipping convention in every arm. Never use the noisy intermediate latent as a joint target.

| Arm | Column $k$ of the exploration factor $F$ | Interpretation |
|---|---|---|
| **DP** · Predicted posture | $\hat y_k-\bar y$ | Which postures stand out relative to the population mean? |
| **DT** · Predicted movement | $\hat y_k-q_t$ | Which joint displacements could follow this hand history? |

Both arms use the same model and sampling code. On a fixed history, use identical random draws to verify the two constructions. During RL, the policies will visit different states even with paired seeds.

**Why the reference pose matters.** For a fixed history, $\operatorname{Cov}(\hat y-q_t\mid h_t)=\operatorname{Cov}(\hat y\mid h_t)$. Centering the four predictions around their sample mean would make the two arms identical. Instead, use $FF^\top$ about the specified reference. If all four forecasts predict the same finger closure, DT retains that axis. A symmetric Gaussian coefficient lets PPO explore both closing and opening. DP also sees temporal context. The fixed PCA comparison is the direct test of using paired transitions.

## 3. Change only the exploration distribution

Train the same recurrent PPO actor and privileged critic from scratch in every arm. Retain the reward, reset logic, action smoothing, domain randomization, optimizer and observation processing of the [Allegro PPO setup](https://github.com/maxrudolph1/eigendexplore/blob/3c7eb0c532ba8d45b176e2a823c2680b9901bd8d/research/ls6/compare1b.sh). Keep the actor free of prior features. Use the same optimizer settings for its independent noise scales across arms.

For P, T, DP and DT, let $d=16$, $K=4$ and $F\in\mathbb R^{d\times K}$. Set $L=\sqrt d\,F/\lVert F\rVert_F$ and sample

$$
a_t=\mu_\theta(s_t)+\sigma_\theta\odot\epsilon_t+\beta L_t z_t,
\qquad \epsilon_t\sim\mathcal N(0,I_d),\quad z_t\sim\mathcal N(0,I_K).
$$

Initialize each independent standard deviation to $\sqrt{0.5}$ and keep it learnable. Fix $\beta=\sqrt{0.5}$ for the matched arms. Then $\operatorname{tr}(LL^\top)=16$ and the initial expected squared raw perturbation is 16. This matches total variance while leaving its distribution across joints free to differ. If $\lVert F\rVert_F<10^{-6}$, replace the structured covariance with $\beta^2 I_d$ and log the fallback. Track small norms and clipping separately because trace matching can amplify tiny predicted motions.

Include two references alongside the four matched arms.

- **IID** uses ordinary diagonal PPO with initial standard deviation 1 per joint.
- **EigenDExplore** uses the [packaged Allegro basis and learned scales](https://github.com/maxrudolph1/eigendexplore/blob/3c7eb0c532ba8d45b176e2a823c2680b9901bd8d/packages/eigendexplore/README.md) at default initialization and zero temporal correlation. It provides an external baseline. Its source corpus, rank and trainable scales differ from P.

### Rollout and PPO likelihood

1. Maintain a four-pose buffer at 6 Hz for each simulator lane. On physical reset, fill it with the first observed pose and invalidate old factors. Retain history across goal changes within an episode. At 30 Hz, refresh DP and DT every five control ticks. Keep the factor fixed between refreshes and redraw both Gaussian noises each tick. The actor still acts every tick.
2. Save the factor used at each tick, or a lossless reference to it, together with the raw action, old log probability and old mean and scales. Clip only at the environment boundary.
3. During PPO updates, reuse the stored factor. Sampling, likelihood ratios, entropy and KL must all use the same conditional Gaussian with covariance $\operatorname{diag}(\sigma_\theta^2)+\beta^2LL^\top$. The frozen factor sampler cancels in the joint likelihood ratio. Marginalizing over random factors generally gives a Gaussian mixture.
4. Evaluate the mean actor with the exploration module disabled. Confirm that removing the module leaves the mean action unchanged on identical histories.

The current [EigenDExplore implementation](https://github.com/maxrudolph1/eigendexplore/blob/3c7eb0c532ba8d45b176e2a823c2680b9901bd8d/packages/eigendexplore/README.md) assumes a fixed basis. A research adapter must support per-lane factors and rollout storage. Use a dense 16-dimensional Gaussian as the numerical reference before optimizing.

## 4. Run order and evaluation

**Preflight.** With fixed synthetic forecasts, check that DP and DT coincide when $q_t=\bar y$. When every forecast equals $q_t\ne\bar y$, DT must trigger the fallback while DP remains rank one. Verify that adding the same translation to both reference poses and all forecasts leaves both factors unchanged.

On held-out human windows, compare the noise variance along the observed next displacement $v=y-x$ using $v^\top LL^\top v/\lVert v\rVert^2$. Isotropic noise scores 1. Exclude and count displacements below $10^{-6}$ in norm. Report alignment, effective rank, prediction saturation and fallback rate by arm. This measures agreement with human movement. Reward remains the test of usefulness.

**Smoke test.** Run two PPO updates per arm. Check reset boundaries, matching initial actor weights and unit pre-update likelihood ratios. Verify log probabilities, entropy and KL against the dense Gaussian to within $10^{-4}$ in float32 on fixed batches. Force a zero factor to test the fallback. Record collection throughput and peak GPU memory before budgeting the sweep.

| Setting | Proposed value |
|---|---|
| Core arms | IID, EigenDExplore, P, T, DP, DT |
| Paired training seeds | 101, 102, 103, 104, 105 |
| Rollout | 3,072 environments × 16 ticks = 49,152 transitions per update |
| Primary budget | 10,000 updates = 491,520,000 transitions per run, 30 runs and 14.75 billion transitions in total |
| Evaluation checkpoints | Update 0 and every 1,000 updates through 10,000 |
| Evaluation seeds | 303, 404, 505 with 1,024 full episodes each, per checkpoint |

Use the same 20,360-update learning-rate schedule as the repository comparison and score the first 10,000 updates. A pilot can run seed 101 through update 2,000 across all arms and resume unchanged. Keep separate random streams for simulator resets, policy noise and prior sampling. If the design changes after the pilot, rerun all affected comparisons under one frozen protocol.

**Primary outcome.** At each checkpoint, report **mean poses per episode** across all 3,072 completed evaluation episodes, including those with zero poses. Use the [fixed DeXtreme play settings](https://github.com/maxrudolph1/eigendexplore/blob/3c7eb0c532ba8d45b176e2a823c2680b9901bd8d/src/action_bench/presets/dextreme.yaml) for all arms, with frozen randomization, identical smoothing and the native 30-success limit. Score one complete episode per lane after any randomized startup. Avoid an extra 480-tick cap, which [E011](https://github.com/maxrudolph1/eigendexplore/blob/3c7eb0c532ba8d45b176e2a823c2680b9901bd8d/docs/experiment_logbook.md#e011) showed can truncate successful episodes.

For each training seed, compute the trapezoidal area under that learning curve divided by the transition budget. This yields a time-averaged score in poses per episode. Plot all seed curves. For each contrast, report the five paired differences, their mean and a paired 95% t interval. Treat these as descriptive intervals. Call a gain consistent only when the interval is above zero and at least four of five differences are positive. Otherwise report the uncertainty, including any consistent losses. Evaluation episodes reduce measurement noise within a policy. The independent replicates are training seeds.

**Reporting rule (December 23, 2026).** Show training and evaluation performance separately in mean poses per episode, including the final checkpoint. Never score policies by total poses reached. Keep diagnostics separate, including object drops per 1,000 control ticks, action clipping, realized perturbation RMS after clipping and smoothing (compare sampled and mean targets at the same previous smoothed target), and GPU-hours to each checkpoint. Show performance against both transitions and wall time.

## 5. Follow-up ablations

Keep the core comparisons intact. Each row adds a separate test with the same PPO and evaluation protocol.

| Question | Change one component | Interpretation |
|---|---|---|
| Does early stopping help? | Compare DT at reverse indices 15, 9 and 0 using the same all-noise checkpoint. These require 5, 11 and 20 network evaluations per trajectory. | A gain at 15 supports extracting directions earlier. Record the actual signal-to-noise ratio from the checkpoint schedule. |
| Does high-noise pretraining help? | Train a pose-only U-Net on indices 15–19 for 100k updates with batch size 64 and seed 42. Compare it to an all-noise replica at the same cutoff 15, using identical initialization, data, updates and final EMA selection. | Isolates the training schedule at a fixed sampler. Never run the restricted model through unseen low-noise steps. |
| Does matching the hand state matter? | Randomly reassign complete DT factors among lanes at each synchronized refresh, without self-matches. Use the donor’s already computed displacement. Reset lanes separately. | Tests whether the factor belongs to this hand state while preserving the batch of directions. |
| Is diffusion necessary? | Retrieve the 64 nearest training histories by squared distance in normalized pose space. Sample four of their observed displacements without replacement and apply the DT scaling rule. | Tests a simpler conditional motion prior on the same data. |
| Can reward choose useful directions? | Keep DT frozen. Apply one shared network to each column $d_k$ and scale it by $w_\theta(s_t,d_k)>0$ before trace normalization. Initialize all weights to 1. Compare with uniform weights and weights depending only on $d_k$. | Tests whether task state helps allocate a fixed exploration budget. Store the original columns and recompute the weighted covariance for each PPO update. |

The core study redraws the coefficients every tick. A separate study of sustained movement should compare persistent coefficients to temporally correlated EigenDExplore at the same persistence.

## 6. How to interpret the result

| Observation | Conclusion warranted |
|---|---|
| T beats P and the permuted control | Observed temporal pairings add value even for a linear prior. |
| DT beats DP, while T and P are similar | The choice of reference matters for a conditional forecast. Check shuffled factors before attributing the gain to state matching. |
| T improves over P and DT shows no clear gain over T | The experiment establishes a benefit from motion data. Any additional benefit from diffusion remains uncertain. |
| DT improves over DP but trails IID | The motion representation improves the prior, yet the experiment provides no practical case for replacing ordinary PPO. |
| Early DT beats full DT, while restricted pretraining shows no clear advantage | Evidence favors an inference cutoff. The value of restricting source training remains unresolved. |

For each run, save the repository and submodule revisions, resolved configuration, data split and checkpoint identifiers, training seed, per-checkpoint evaluation counts, covariance diagnostics and timing. Deliver a paired-seed results table, learning curves and a compute comparison. Keep failed runs visible with their failure reasons.

**First implementation target** — Refit P and T on paired windows and verify them against IID. Build DP and DT through one sampler with a single reference-pose switch. The core study is complete only after both contrasts have been evaluated.

*Repository reference · [maxrudolph1/eigendexplore at 3c7eb0c](https://github.com/maxrudolph1/eigendexplore/tree/3c7eb0c532ba8d45b176e2a823c2680b9901bd8d). The ablation arms, adapter and training budgets above are proposed settings. Existing checkpoint availability on the training cluster has not been verified.*
