# Diffusion Posture for dexterous exploration

**What should move together when a policy tries something new?** In this implementation a recurrent PPO actor chooses the center of a distribution over finger targets. A frozen diffusion model looks at the hand's recent posture and chooses directions along which those targets can vary together. PPO learns from the resulting actions and rewards. At evaluation the actor runs alone.

This describes the three-hand [E022 study](../../experiment_logbook.md#e022). See the [interim results](README.md) for the comparison and [run instructions](../../../research/human_priors/README.md) for setup. The research adapter lives outside the public benchmark method list.

## One control decision

Consider a hand holding a cube. The actor sees noisy hand and cube observations, the goal and previous actions. It might already command a stable grasp. Separately, the diffusion model sees only four hand postures. Suppose all four sampled forecasts show a thumb and index finger more flexed than in the average human posture. Their joint deviations have the same sign. The exploration distribution then tends to perturb those two finger targets in the same direction. A Gaussian draw can flex **or** extend the pair. The forecast itself never becomes the command.

Each simulation lane follows this procedure.

1. At a physical hand reset or every fifth control tick, append the observed hand pose to a four-frame history and sample four short forecasts. Cache the resulting matrix of posture deviations.
2. At every tick, compute the recurrent actor mean and learned joint noise scales. Draw fresh independent joint noise and four fresh Gaussian coefficients. Combine them with the cached directions.
3. Store the sampled action, its log probability and the exact matrix used. Send the action through the host's absolute joint controller.
4. During PPO optimization, reuse each transition's matrix. During deterministic evaluation, omit both noise terms and the diffusion model.

The key distinction is between **how often the directions change** and **how often the noise changes**. The directions refresh at 6 Hz on a 30 Hz controller. The coefficients change at 30 Hz. This creates a time-varying covariance without holding a sampled action or executing a predicted action sequence.

## 1. Build a human pose dataset for each robot

We used the same 408 EgoStand recording IDs for Allegro, Wuji and Sharpa. We first converted the human hand landmarks to wrist-local MANO keypoints at 6 Hz. Left hands were mirrored into canonical right-hand coordinates. We then fit each robot separately, using its own kinematics and joint limits. The [retargeter](../../retargeting.md) minimizes weighted landmark distance and a temporal Huber penalty with Adam projected onto the joint bounds. The robot joint trajectories are kinematic estimates. The source provides no robot motor commands.

For a robot with $d$ actuated joints and limit vectors $\ell,u$, we use the ordered canonical-right layout and normalize joint angles $q$ in radians componentwise,

$$
x = \frac{q-(u+\ell)/2}{(u-\ell)/2}.
$$

The [split builder](../../../research/human_priors/subset.py) takes the first 61 recording IDs sorted by the SHA-256 digest of `42:<recording_id>` for validation. The remaining 347 go to training. Both hands of a recording stay together. The [window loader](../../../research/diffusion_bc/data.py) checks timestamps and splits trajectories at gaps. Stride-one windows contain four observed and eight future poses,

$$
H_t=(x_{t-3},x_{t-2},x_{t-1},x_t),\qquad
Y_t=(x_{t+1},\ldots,x_{t+8}).
$$

Each hand has 511,474 training and 66,710 validation windows. The observations span 0.5 seconds. The last target is 1.33 seconds ahead. Windows overlap, so these are not independent recordings. Uniform sampling over windows gives longer uninterrupted trajectories more weight.

The [paired fit](../../../research/human_priors/fit.py) computes $\bar y=N^{-1}\sum_i x_{i,t+1}$ from the **first future frame** of every training window. This same hand-specific reference is used for diffusion posture and posture PCA. It is fixed throughout RL.

## 2. Train a conditional model of future postures

We train one [temporal U-Net](../../../research/diffusion_bc/policy.py) per robot. Its input is a noisy $8\times d$ future sequence, a diffusion index and the flattened $4d$ history. The U-Net processes time with channel widths 64, 128 and 256, kernel width 5, group normalization with eight groups, a 16-dimensional time embedding and scale-and-shift conditioning. No cube pose, goal, previous commanded target, reward, hand identifier or task label enters the denoiser.

The model predicts the noise added to a clean sequence. For the 20-step cosine schedule let $\alpha_i=1-\beta_i$ and $\bar\alpha_i=\prod_{j=0}^{i}\alpha_j$. Sample $i$ uniformly from 0 through 19 independently per window and draw $\epsilon\sim\mathcal N(0,I)$. Train on

$$
X_i = \sqrt{\bar\alpha_i}Y_t + \sqrt{1-\bar\alpha_i}\epsilon,\qquad
\mathcal L = \mathbb E\left[\mathrm{MSE}\bigl(\epsilon_\theta(X_i,i,H_t),\epsilon\bigr)\right].
$$

The [training loop](../../../research/diffusion_bc/train.py) uses seed 42, 100,000 AdamW updates, a learning rate of 0.0003, batches of 64 windows sampled with replacement and gradient norm clipping at 1. The exponential moving average (EMA) starts from the initial weights. After each optimizer step it mixes in 5% of the current weights before update 200 and 0.5% thereafter.

Every 1,000 updates, the trainer draws a reproducible set of 256 validation windows with seed 10042. It uses a full 20-step reverse sample from the EMA model and selects the lowest mean absolute joint error in radians over all eight future frames and joints. The selected EMA then stays frozen. This selection criterion differs from the five-step forecast used online. It does not directly optimize exploration or cube performance.

| Right hand | Joints | Selected EMA update | Variance retained by posture PCA | PCA effective rank | Mean diffusion effective rank | Clipped forecast coordinates |
|---|---:|---:|---:|---:|---:|---:|
| Allegro | 16 | 88,000 | 66.44% | 3.21 | 1.12 | 5.94% |
| Wuji | 20 | 96,000 | 70.91% | 3.21 | 1.15 | 1.51% |
| Sharpa | 22 | 95,000 | 67.45% | 3.41 | 1.14 | 6.56% |

These are offline diagnostics from each hand's `fit.json` and `validation.json`. The [validation pass](../../../research/human_priors/validate.py) uses the online sampling rule on all held-out histories. The last column counts normalized first-pose coordinates at either bound after clipping. No held-out history triggered the small-norm fallback. These measurements do not establish how the model behaves on simulator histories.

## 3. Convert forecasts to action covariance

### Reconstruct the history from the actor's observations

The [online adapter](../../../research/human_priors/predict.py) reads the first $d$ actor inputs before the network's running observation normalization. These are randomized joint observations. It undoes the simulator's normalization in the simulator's joint limits, reorders the angles into the human fit's joint layout, applies coordinate signs, then normalizes with the target limits. This matters for Allegro because the simulator's caps URDF has wider observation limits than the action bundle. The corrected Wuji and Sharpa hosts scale absolute targets in URDF order. Their adapter checks the order and limits and permutes into and out of the fit layout.

On first use and each physical reset the observed posture fills all four history positions for that lane. Subsequent refreshes drop the oldest pose and append the latest one. A new cube goal by itself does not clear the hand history. Lanes refresh independently. The fifth-tick cadence resets with the hand.

### Sample four early clean predictions

Repeat each refreshed history four times. Draw four independent standard Gaussian arrays of shape $8\times d$. Starting at index 19, run the network at indices **19, 18, 17, 16 and 15**. At each index estimate a bounded clean trajectory,

$$
\widehat Y_i=\operatorname{clip}_{[-1,1]}
\left(\frac{X_i-\sqrt{1-\bar\alpha_i}\epsilon_\theta(X_i,i,H_t)}
{\sqrt{\bar\alpha_i}}\right).
$$

For $i>15$, take the stochastic DDPM posterior step with independent standard normal noise $\eta_i$,

$$
X_{i-1}=
\frac{\beta_i\sqrt{\bar\alpha_{i-1}}}{1-\bar\alpha_i}\widehat Y_i+
\frac{\sqrt{\alpha_i}(1-\bar\alpha_{i-1})}{1-\bar\alpha_i}X_i+
\sqrt{\frac{\beta_i(1-\bar\alpha_{i-1})}{1-\bar\alpha_i}}\eta_i.
$$

At index 15 take only the first time row of each clean estimate, yielding $\hat y_1,\ldots,\hat y_4$. Discard the remaining seven rows. No noisy latent is sent to the robot. The five calls are batched across the refreshed lanes and samples.

### Center on the population and normalize once

Construct the raw $d\times4$ factor and return its rows to simulator action order. With $S$ the signed layout-to-host permutation,

$$
D=S[\hat y_1-\bar y,\ldots,\hat y_4-\bar y],\qquad
L=\frac{\sqrt d}{\|D\|_F}D.
$$

The factor is normalized as a whole. Longer deviations receive more weight, and nearly parallel columns reinforce each other. The implementation neither orthogonalizes columns nor subtracts their sample mean.

This choice explains what the word *posture* means here. Write $m=\tfrac14\sum_k\hat y_k$. In the fit coordinates,

$$
S^\top DD^\top S =
\sum_{k=1}^4(\hat y_k-m)(\hat y_k-m)^\top
+4(m-\bar y)(m-\bar y)^\top .
$$

The first term describes disagreement among forecasts. The second captures their shared offset from the average human posture. Even four identical forecasts can generate a strong rank-one direction. This is why $LL^\top$ should not be interpreted as the diffusion model's predictive uncertainty. The effective rank reported above is the participation ratio $(\operatorname{tr} C)^2/\operatorname{tr}(C^2)$ for $C=LL^\top$, computed per history and then averaged. It concerns the structured component only. Independent joint noise keeps the full action distribution full rank.

## 4. Sample actions and train PPO

The actor produces mean $\mu_\phi(o_t,h_t)$ from its observation and recurrent state. The learned log standard deviations $s_\phi$ are one state-independent parameter per joint. For posture PCA and diffusion posture set $\sigma=\exp(s_\phi)/\sqrt 2$. With fresh draws $\xi\sim\mathcal N(0,I_d)$ and $z\sim\mathcal N(0,I_4)$,

$$
a=\mu_\phi+\sigma\odot\xi+\frac{1}{\sqrt2}Lz,\qquad
\Sigma=\operatorname{diag}(\sigma^2)+\tfrac12 LL^\top.
$$

At initialization $s_\phi=0$. Independent noise and structured noise each contribute $d/2$ to the trace, so the mean marginal variance is one. This matches the initial IID budget but does not force every joint to have unit variance. PPO can change the diagonal term. The structured trace remains fixed. If $\|D\|_F<10^{-6}$ the code sets $L=0$ and adds $0.5$ to every diagonal variance. The rollout generators start at the training seed plus 10,000 for actions and plus 20,000 for forecasts.

The host clips the sampled action to $[-1,1]$, maps it to absolute joint positions and applies its control pipeline, including action randomization and exponential smoothing relative to the previous target. The noise is zero-mean **before** clipping. Near joint limits, the delivered mean can shift and correlations can weaken. Equal trace does not imply equal physical movement. The logged clipping fraction and smoothed perturbation RMS help diagnose that distinction.

### Why the stored factor matters

The policy is Gaussian **conditional on the sampled factor**. Integrating over random forecasts would generally give a mixture. The frozen forecast sampler is independent of the PPO parameters given the recorded history, so its probability cancels in the joint likelihood ratio when the same draw is used on both sides. Recomputing forecasts in each minibatch would change the distribution being compared.

The [PPO hook](../../../research/human_priors/train.py) stores all $4d$ raw entries alongside each pre-clipping action and old log probability. The existing Eigen storage follows recurrent minibatch shuffling. The hook restores the corresponding factor for each sample before computing gradients. No gradient passes through the prior. The [Gaussian implementation](../../../research/human_priors/noise.py) forms a batched Cholesky factor $C$ with $CC^\top=\Sigma$. It evaluates

$$
\log p(a\mid o,h,D)=-\tfrac12\|C^{-1}(a-\mu)\|^2
-\sum_j\log C_{jj}-\tfrac d2\log(2\pi).
$$

The entropy is $\sum_j\log C_{jj}+\tfrac d2(1+\log(2\pi))$. The KL diagnostic uses the full Gaussian covariance in the host's new-to-old argument order. The likelihood ratio enters the standard clipped PPO objective. The actor, joint log scales, critic and normalizers learn during training. The diffusion weights, population mean and posture PCA factors stay fixed. The implementation checks pre-update ratios against an independent dense Gaussian on the first shuffled minibatch and disables TF32 matrix multiplication for the likelihood computation.

## 5. What the four arms isolate

| Arm | Structured exploration | What learns during PPO |
|---|---|---|
| IID | None. Initial joint standard deviations are one. | Actor, critic and independent joint scales |
| EigenDExplore | Released hand-specific Eigen basis, 10 directions on Allegro and 9 on Wuji and Sharpa. Initial IID and Eigen RMS are both $1/\sqrt2$, spectrum power 1. | Also learns a log scale per Eigen direction |
| Posture PCA (P) | Top four eigenvectors of first-future-pose covariance, each multiplied by the square root of its eigenvalue. Same normalization as DP, fixed across states. | Actor, critic and independent joint scales |
| Diffusion Posture (DP) | Four population-centered forecasts with a history-dependent orientation and fixed structured trace | Actor, critic and independent joint scales |

The most direct comparison is DP versus P. They use identical human windows, output dimensions, nominal factor width, variance normalization and PPO machinery. They differ in conditioning, direction construction and realized effective rank. This comparison alone cannot attribute any difference specifically to diffusion. A useful additional control would use the current pose minus the training mean as a single direction. We did not run it.

The [released Eigen baseline](../../../src/action_bench/exploration.py) uses the packaged basis and native learned scales. Its fitting corpus and weighting differ from the matched EgoStand windows. All four actors start from scratch. The diffusion model is the only pretrained network in DP. The movement variant in [E021](../../experiment_logbook.md#e021) subtracts the current pose from the same predictions. E022 uses the population mean throughout.

## 6. Simulator and evaluation contract

All hands use DeXtreme cube reorientation with automatic domain randomization. The [research hand adapters](../../../research/dextreme_hands/README.md) substitute the Wuji and Sharpa assets, fingertip definitions, object offsets and corrected collision filters. Their gains and effort limits retain host settings. Physical fidelity remains unverified, so compare methods within each hand first.

| Setting | Value used for E022 |
|---|---|
| Training seeds | 101–105 per hand and arm |
| Rollout | 3,072 environments × 16 control ticks, 49,152 transitions per update |
| Budget | 40,691 updates, 2,000,044,032 transitions, fresh linear schedule |
| Actor | Layer-normalized 1,024-unit LSTM then two 512-unit ELU layers |
| Central critic | Privileged observations, 2,048-unit LSTM then 1,024 and 512 ELU units |
| Optimization | Actor learning rate 0.0001 with linear decay, central critic 0.00005, four epochs, minibatches of 16,384, sequence length 16 |
| PPO | Discount 0.998, GAE 0.95, clip 0.2, gradient norm limit 1, entropy coefficient 0.002, value clipping enabled |
| Control | 30 Hz, absolute targets, host smoothing schedule, random action adversary disabled, action and action-delta penalties zero |
| Observation | Randomized joint positions, camera cube pose, goal pose, relative rotation and last actions. The prior adds no actor inputs. |

Training counts every completed episode once, including zero-pose episodes. For deterministic evaluation, the [scorer](../../../research/human_priors/evaluate.py) loads the recurrent mean actor with its saved observation normalizer. It omits all exploration and uses the same absolute action mapping. The [play preset](../../../src/action_bench/presets/dextreme.yaml) freezes randomization at the released −0.5 NPD ranges, fixes smoothing at 0.1878, disables randomized initial progress and retains the native 30-success limit. Each of seeds 303, 404 and 505 contributes one complete episode in each of 1,024 lanes. If any lane is still active after the 12,000-tick safety bound, that seed fails rather than contributing truncated episodes.

The [evaluation grid](../../../research/human_priors/evaluation_grid.py) takes the nearest saved checkpoint to every 100M milestone from zero to 2B. Training and evaluation differ in both exploration and domain randomization. Their gap cannot by itself measure the effect of turning off exploration. For the final comparison, use all five training seeds at matched checkpoints. Within a training seed, integrate the deterministic curve by the trapezoidal rule over actual transitions and divide by the transition span. This keeps sample efficiency in mean poses per episode and treats training seeds as the independent replicates.
