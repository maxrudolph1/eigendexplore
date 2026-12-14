# Does a shorter plan fix scratch DPPO on DeXtreme?

The original MLP lost nearly all command variation. Predicting clean actions restored variation, but no tested horizon closed the gap to PPO on cube reorientation.

![Success, return and within-episode command standard deviation across five simulator seeds for ten checkpoints](comparison.png)

Each row uses one checkpoint at 98,304,000 environment transitions. Each dot covers 1,024 first episodes with a cap of 480 simulator ticks. The five evaluation seeds were 303, 404, 505, 606 and 707. Repeated evaluations measure sensitivity to evaluation conditions. All policies used training seed 101, so differences across training seeds remain unknown. The regular W&B evaluation uses seed 202 and is excluded from this figure.

## Horizon comparison

| Policy | Replan rate | Successes out of 5,120 | Mean return | Command standard deviation |
|---|---:|---:|---:|---:|
| Vanilla PPO | 30 Hz | 27 | 25.51 | 0.433 |
| EigenDExplore PPO | 30 Hz | 19 | 18.90 | 0.469 |
| Original scratch DPPO | 30 Hz | 2 | 13.32 | 0.000 |
| Predict 1, execute 1 | 30 Hz | 4 | 16.76 | 0.172 |
| Predict 2, execute 1 | 30 Hz | 4 | 14.55 | 0.186 |
| Predict 2, execute 2 | 15 Hz | 2 | 16.13 | 0.332 |

The last three rows use the same four-step denoising schedule, direct clean-action prediction, normalized observations, a training noise floor of 1, and clipping at the simulator boundary. Each transition's likelihood ratio uses the joint log density across all executed joints and targets, dropping targets cancelled by a reset. The collector delivers one target every 1/30 second. Three GPUs each simulate 1,024 lanes for 16 ticks per rollout. To hold optimizer updates at 64 per rollout, the two-action execution run uses a minibatch of 512 per GPU versus 1,024 for the other two. This changes gradient variability. Predicting two actions and executing one applies the likelihood loss only to the first target.

Training used 2,000 rollouts with actor learning rate 0.0001 and critic learning rate 0.001. The two PPO controls use recurrent policies. Architecture and optimization differences limit causal comparisons across algorithms. A few successes also occur with constant commands. Two versus four successes provides little evidence to choose a horizon.

## What changed inside the denoiser?

A hard limit on the reconstructed clean command gives zero derivative outside its bounds. Converting a noise prediction to a clean action can magnify errors at high noise. The original actor sent every joint to a limit and produced constant commands on the saved probe observations. Six 3.93M-step runs compared noise, velocity and direct prediction with hard and smooth bounds. Six more 5.90M-step runs varied normalization, likelihood aggregation and noise. These short runs screened for collapse.

The two direct prediction rows in the figure use smooth limiting, the original mean log likelihood and noise floor 0.1. Reducing denoising from 20 to four steps also reduces optimizer updates. The normalized row adds observation normalization, joint likelihoods and a 0.3 floor. The next row raises the floor to 1. Removing the internal limiter while retaining simulator clipping increased evaluation return from 5.42 to 16.76 in the one-action runs. Both remained far below PPO in success rate.

## Learning-rate check and run records

In the [original evaluation at seed 202](learning-rates.csv), increasing the actor learning rate from 0.0001 to 0.001 lowered mean return from 14.38 to 12.50. Neither checkpoint succeeded in 1,024 episodes. The original DPPO row in the figure uses the 0.0001 checkpoint.

The [19 diagnostic configurations and seed 202 results](diagnostics.csv) include the shorter screening runs. Join these to the W&B links by condition. The earlier screens used the default 20 denoising steps, 0.1 noise floor, unnormalized observations and mean log likelihood unless overridden. Experimental changes ran in isolated copies. These files support reanalysis and do not include the private trainer variants or model weights.

## Evidence

See the [per-seed results](scores.csv) and [W&B run links](verified.csv). From this directory run `python figure.py` with Matplotlib to redraw the figure. The regular evaluation and training histories were checked against local results, including every 983,040-step performance interval. These diagnostics used isolated source copies. The queued sweep retains its original settings.

## Where did the extra movement come from?

In [separate evaluations](phase.csv) on the same five seeds, we split each live episode's commands by even and odd tick. For each joint and episode we computed the variance of the two means weighted by the number of ticks in each group. We summed that variance across joints and episodes and divided by the sum of their total within-episode variances. The table averages these ratios across seeds. The residual column reports mean standard deviation after subtracting each group's mean.

| Policy | Variance explained by tick parity | Residual standard deviation |
|---|---:|---:|
| Vanilla PPO | 1.8% | 0.429 |
| Predict 2, execute 1 | 3.9% | 0.182 |
| Predict 2, execute 2 | 72.5% | 0.176 |

The apparent increase in command variation largely disappears after accounting for alternation. This measures commands before the simulator's action smoothing. It does not measure realized finger motion or establish whether the alternating pattern helps manipulation.

We then [replayed the frozen two-action checkpoint](replay.csv) with three interventions, each using 5,120 episodes. Holding the pair's mean command for two ticks gave 16.39 return, 0.135 command standard deviation and one success. Reversing the order gave 15.12, 0.304 and three successes. Replanning after only the first action gave 13.52, 0.128 and zero successes. These interventions change the command distribution at evaluation. They cannot predict how a policy trained under each condition would perform.

For the next learning comparison, retain one predicted and one executed action as the simplest control. Investigate policy memory and optimization against a matched feedforward PPO control before expanding the execution sweep. The available evidence does not justify replacing the queued jobs.
