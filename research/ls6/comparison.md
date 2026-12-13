# Compare DeXtreme policies

Use the W&B project `dppo` and group `dex1b-<array>-eval`. Select `environment_steps` as the horizontal axis. Each policy has a separate evaluation run to avoid writing to a live trainer's history. A finished W&B evaluation run can receive more checkpoints later.

## Scratch execution horizons

The [scratch array](scratch.slurm) uses random weights, the current native policy observation, joint-absolute control and all 20 trainable denoising steps. No EgoStand checkpoint, human prior or pose history adapter is used. Use the pinned DPPO checkout directly. See the [collaborator guide](README.md) for staging.

| Tasks (U-Net, MLP) | Executed targets | Replanning rate | Decisions per rollout |
| --- | ---: | ---: | ---: |
| 0, 1 | 1 | 30 Hz | 16 |
| 2, 3 | 2 | 15 Hz | 8 |
| 4, 5 | 4 | 7.5 Hz | 4 |
| 6, 7 | 8 | 3.75 Hz | 2 |

Each target lasts one tick. Prediction lengths stay at 16 for U-Net and eight for MLP. Compare execution lengths within an architecture. Each rollout uses 16 control ticks across 3,072 environments. Longer chunks yield fewer policy decisions and optimizer minibatches at the same simulator budget. The pilot uses seed 101 and 2,000 rollouts per task, ending at the 98,304,000-step PPO checkpoint. The 100 shared performance windows and the final evaluation use W&B groups `horizons-scratch-<array>` and `horizons-scratch-<array>-eval`. The scratch and EgoStand pipelines also differ in observation encoding and trainable denoising depth, so their difference cannot be attributed solely to pretraining.

## Short-horizon comparison

[The four-task array](horizons.slurm) pairs the pretrained MLP and U-Net with 30 Hz and 6 Hz replanning. It uses seed 101, the last five denoising transitions, and 100 logging windows per policy. This pilot reaches the shared 98,304,000-step checkpoint of the existing PPO controls. Each task evaluates its final policy using the common protocol and publishes under `horizons-<array>-eval`. Training uses `horizons-<array>`. No additional PPO run is required.

At 30 Hz the learner uses 16 decisions per rollout and 2,000 updates. At 6 Hz it uses four decisions per rollout and 1,600 updates. The 20-tick rollout is the closest multiple of five to PPO’s 16 ticks that divides the 320-tick reporting window evenly. Batch size and update count therefore differ. Both use per-tick discounting. Compare against the original 40-tick runs with care because their discount also differed. See [the trainer notes](../dppo/docs/dexterous-dppo.md).

## Training performance

For every new run of [the comparison launcher](compare1b.sh), both PPO controls and both diffusion architectures use the same [simulator observer](performance.py). Plot against `environment_steps`. Each row covers exactly 983,040 global control transitions. With 3,072 lanes this is 320 ticks, covering 20 PPO epochs, 20 DPPO rollouts at 30 Hz or 16 at 6 Hz. The full run has 1,018 windows. This is an environment-step schedule. Wall-clock arrival depends on throughput and W&B.

Each run writes `performance.jsonl`. [The tracker](track_1b.py) uses those same rows for W&B. Optimizer diagnostics remain algorithm-specific. Native TensorBoard events can be more frequent than the shared W&B performance history. The new W&B config records `performance_version=1` and `performance_interval=983040`.

- Step reward and goals per 1,000 steps count all training transitions. Setup actions during reset are excluded.
- Episode return, length, each of the eight components, completion count, return standard error, completed goals, goals per episode and success rate use the host's done signals. Each episode contributes once, to the window where it finishes. Unfinished accumulators carry forward. The logger sums rank totals before dividing by completion count. Empty windows have no per-episode means.
- Each positive reach bonus counts one goal. ADR can report the same cumulative objective on consecutive done signals. Legacy DPPO goal counts can therefore be inflated. Use the shared scorer for comparisons with older runs.
- [The validation script](check_performance.py) exercises window boundaries and distributed reduction. The pinned DPPO checkout includes goal counting and horizon changes. The [original sweep patch](compare1b-dppo.patch) documents the older study at DPPO revision `14b0cf7`.

## Which scores to compare

Open `evaluation/report.html` from the array output directory. Select **Checkpoint evaluation**, pick the policies, then select **Only steps shared by selected policies**. Compare the same training budget. Empty cells mean no scored checkpoint exists. The report is self-contained. The worker refreshes it on disk about once per minute. Reload it to see changes.

- `evaluation/comparison.csv` contains one row for each policy and scored checkpoint. The W&B metrics have the same column names under `eval/`.
- `evaluation/results` holds the local JSON, initial observation arrays, worker logs and W&B links. Files under `evaluation/check` are validation artifacts excluded from the comparison.
- For new sweeps, `evaluation/training.csv` uses the same shared performance records. For legacy runs, including the already active trainers in array 3673609, it contains native training diagnostics. Each block spans 983,040 environment transitions. For PPO the report averages 20 rolling epoch summaries and converts the mean goal reward to goals by dividing by 250. For DPPO it divides completed episode totals by the number of completions in that update. Missing blocks are omitted. These curves can show training progress but use different sampling windows.

## Shared evaluation

All policies start a fresh Allegro DeXtreme ADR task with seed 202, 1,024 lanes and the same joint target interface. An initial zero target lets the host initialize all lanes. The evaluator then scores the first episode per lane through its terminal transition or 480 control ticks, whichever comes first. It includes capped episodes and reports their fraction. Each lane has equal weight. Reset lanes receive zero commands and contribute no further samples. The evaluator uses separate random streams for policy sampling and the task. GPU simulation can vary slightly between launches even with the same seed.

PPO uses the normalized observation, recurrent state and clipped mean action from the saved model. EigenDExplore changes the exploration covariance, so its mean uses the same architecture. DPPO restores the pretrained backbone and the trained denoising suffix and uses seeded DDPM sampling without the extra training exploration floor. The evaluator reads the execution duration from each saved policy. The original sweep executes eight targets held for five control ticks each. The short-horizon runs execute one target held for one or five ticks. A training environment step is one 30 Hz control transition for one lane, including both physics substeps.

| Score | Definition |
| --- | --- |
| Mean episodic return | Undiscounted sum of the native reward through termination or the cap, averaged over all lanes |
| Return SE | Sample standard deviation of returns divided by the square root of the lane count. It does not estimate variation across training seeds. |
| Mean step reward | Sum of returns divided by the number of scored control transitions |
| Mean episode length | Scored control transitions per lane |
| Goals per episode | Number of reach bonuses per lane |
| Success rate | Fraction of lanes that reach at least one goal |
| Goals per 1,000 steps | Total goals scaled by the number of scored transitions |
| Capped fraction | Fraction still active after 480 ticks |
| Episode components | Mean episode sums for distance, rotation, action, action change, velocity, goal, fall and timeout |

The eight components must sum to each lane's return. The task awards 250 per goal. Both action penalties are disabled and the fall and timeout coefficients are zero. [Check the task](check_task_1b.py) against the launch records and [check scores](check_scores.py) against native PPO actions and the component identities. The training objectives differ. The original DPPO runs used 0.99 per chunk. New BC training uses the PPO discount of 0.998 per tick. The optimizer losses, entropy and KL describe different distributions and remain separate.

## Schedule

For new runs the [capture process](capture_1b.py) saves every 100th DPPO update and the final update. Legacy runs also retain their first observed checkpoint. Trainers atomically replace their own checkpoints. The [evaluation worker](evaluate_1b.py) reads the preserved files and the original PPO saves every 2,000 epochs and at 20,360. Legacy PPO runs also include epochs 500 and 1,000. A logging window covers 20 PPO epochs or 20 short-horizon DPPO updates at 30 Hz, 16 at 6 Hz, or one update with the original action chunk. Regular shared milestones are multiples of 98,304,000 and the final budget is 1,000,734,720. The first full intersection for this array is expected at 294,912,000 because several earlier DPPO checkpoints had already been replaced. No missing history is interpolated into the table.
