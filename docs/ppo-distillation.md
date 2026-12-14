# Distilling the DeXtreme PPO expert

This study tests how well a diffusion MLP can imitate the recurrent vanilla PPO controller on Allegro cube reorientation before any reinforcement learning. The teacher is the final joint-absolute checkpoint at epoch 20,360 (1,000,734,720 transitions, training seed 101). Its [standard evaluation](../research/ls6/comparison.md) at simulator seed 202 scored 680 successes in 1,024 episodes, 4.43 goals per episode and 1,263.86 mean return.

See [experiment E005](experiment_logbook.md#e005) for the study record. The repository includes the collection manifests, audit, scores and W&B links. The simulator, raw demonstrations and model weights remain on cluster storage.

## Initial results

![DeXtreme success by observation history, denoising depth and executed targets](ppo-distillation/screen.png)

The December 14, 2026 screen used 12 frozen students and 21 execution configurations. At four denoising steps, increasing history from one to 16 frames raised success from 36.8% to 44.2%. With 16 frames and one predicted target, the one-step student reached 55.2%. The two-step student reached 49.8% and allows a comparison between training only its final transition and training both transitions.

In every multi-target model tested, executing only the first target gave the highest observed success. For example, the four-step denoiser predicting eight targets scored 314 successes when replanning every tick and 50 when executing all eight. With a one-step denoiser predicting four targets, the corresponding counts were 530 and 327. Rows with the same student identifier in the [screening and follow-up data](ppo-distillation/scores.csv) share model weights. Only the execution setting changes within a given seed. Simulations can vary even at a common seed.

The chart uses seed 202. Regenerate it with `python research/ppo_bc/plot.py docs/ppo-distillation/scores.csv` from the repository root. Each dot or bar summarizes 1,024 episodes. A single BC training seed limits claims about model rankings.

### Independent simulator seeds

Three additional [evaluation seeds](ppo-distillation/followup.csv) each covered 1,024 episodes per checkpoint. Every student in this table used 16 frames of history, predicted one target and replanned at 30 Hz. Seed 202 was excluded from the following averages.

| Policy | Successful episodes / 3,072 | Success rate | Mean return | Goals per episode |
| --- | ---: | ---: | ---: | ---: |
| Vanilla PPO teacher | 2,051 | 66.76% | 1,300.93 | 4.56 |
| One denoising step | 1,675 | 54.52% | 841.05 | 2.83 |
| Two denoising steps | 1,551 | 50.49% | 684.01 | 2.27 |
| Four denoising steps | 1,376 | 44.79% | 515.99 | 1.68 |

The one-step model led the students on all three seeds. It is a useful control for the best observed imitation quality. For an initial DPPO study, the two-step model can compare the final denoising transition against both transitions from identical initial weights. The four-step model gives finer control over the trainable suffix. The students still complete fewer goals per episode than PPO. Report both the frozen score and change from that score for each initialization.

## Demonstrations

The [collector](../research/ppo_bc/collect.py) restores the teacher's input normalization and LSTM. At 30 Hz it stores the raw 50-component policy observation and the 16-component normalized mean command, clipped to the simulator bounds. No privileged critic input or exploration noise enters the targets. Each lane resets recurrent state after termination or timeout. Both successful and unsuccessful behavior remain in the files.

| Split | Simulator seeds | Ticks per lane | Lanes per seed | Transitions |
| --- | --- | ---: | ---: | ---: |
| Training | 810, 811, 812 | 4,096 | 1,024 | 12,582,912 |
| Validation | 910 | 1,024 | 1,024 | 1,048,576 |

The [data audit](ppo-distillation/audit.json) found exact agreement between every action and the next observation’s last-action field. The teacher succeeded in 65.9% to 70.2% of capped first episodes across the [four collection seeds](ppo-distillation/dataset.json).

Each time-major PyTorch file contains `states`, `actions`, `reward`, `terminated`, `timeout` and `goal`. The companion JSON records the teacher checksum, seed, field and joint order, and collection statistics. A goal is a native reach bonus. It may occur several times before an episode ends. The simulator defers a reset to the next step. Training excludes commands computed from terminal observations and plans that extend past termination. Short histories repeat the first valid observation. Sample windows stay within the same file and simulator lane.

## Comparisons

Use one student per GPU. Each student trains for 20,000 AdamW updates with 2,048 sampled windows per update, training seed 101, and a learning rate decaying from 0.0003 to 0.00003. Two 512-unit hidden layers predict clean joint commands under a cosine diffusion schedule. The student normalizes each feature with training-only statistics and clips standardized inputs to ±5. It clips commands only at the simulator boundary.

| Wave | Observation frames | Denoising steps | Predicted targets | Executed targets per plan |
| --- | --- | --- | --- | --- |
| 0 | 1, 4, 16 | 4 | 1 | 1 |
| 1 | Selected history | 1 or 8 | 1 | 1 |
| 1 | Selected history | 4 | 2 | 1, 2 |
| 2 | Selected history | 4 | 4 or 8 | Powers of two through the plan length |
| 2 | Selected history | 20 | 1 | 1 |
| 3 | Selected history | 2 | 1 | 1 |
| 3 | Selected history | 1 | 2 or 4 | Powers of two through the plan length |

The first comparison varies how much recent information the MLP receives. The teacher has recurrent memory. Longer histories and plans change the input and output dimensions and the parameter count. A one-step denoiser is a useful limit on how much iterative sampling contributes. Each execution comparison reuses a single set of weights. Observations advance every tick, including during open-loop execution. The hand always receives 30 targets per second.

Use closed-loop success, goals per episode and episode return to compare policies. The frozen evaluator uses the [same scoring code as PPO](../research/ls6/score_1b.py), with 1,024 first episodes capped at 480 ticks. Seed 202 serves as a screening seed. Repeat promising comparisons on fresh seeds before drawing conclusions. The validation metrics `first_mae` and `plan_mae` measure one clean prediction from pure noise at the highest noise level. They do not score a full denoising rollout. Lower imitation error alone may fail to predict task success.

## Reproduce on Lonestar6

Use the configured Isaac Gym environment, joint-absolute 1,024-lane bundle, tracking environment and trusted checkpoint. Run from the [pilot directory](../research/ppo_bc) on an allocated three-GPU node. Use a fresh private directory per study. Each grid invocation uses the three GPUs concurrently.

```bash
cd research/ppo_bc
umask 077
root=$(mktemp -d "$WORK/eigendexplore/ppo-bc-XXXXXXXX")
bash run.sh 0 check
bash dataset.sh "$root/data" "$PPO_CHECKPOINT"
bash run.sh 0 audit "$root/data" > "$root/audit.json"
bash grid.sh "$root" 0
python3 summarize.py "$root"
```

The recorded study used `history=16` for every subsequent wave. Set this shell variable before running the commands below. Use `bash grid.sh "$root" 1 "$history"`, `bash grid.sh "$root" 2 "$history"` and `bash grid.sh "$root" 3 "$history"` for follow-up comparisons. Alternatively, on a login node from the same pilot directory, create `logs` with `mkdir -p logs` and submit a single wave with `sbatch bc.slurm "$root" 1 "$history"`. Only submit waves whose output directories do not already exist.

Each student directory contains a configuration, learning trace, checkpoint, simulator results, tracking links and logs. For example, to score an existing four-frame, four-step, two-target student on a fresh seed with one executed action, run the following from the pilot directory.

```bash
bash run.sh 0 evaluate "$root/h16-d4-p2" 1 --seed 303
"$WORK/eigendexplore/tracking/bin/python" track.py "$root/h16-d4-p2" --stage eval
python3 summarize.py "$root"
```

To reproduce the three-seed comparison on a fresh set of trained students, set `PPO_RUN` to the teacher run directory named `joint_absolute` and `PPO_CHECKPOINT` to its final weights. These commands use all three GPUs.

```bash
bash repeat.sh "$root" joint_absolute 1 "$PPO_RUN" "$PPO_CHECKPOINT"
for d in 1 2 4; do
  bash repeat.sh "$root" "h16-d$d-p1" 1
done
python3 summarize.py "$root" --followup
```

Run `bash run.sh 0 check_saved "$root"` to check the saved actors against their partially trainable copies. This compares actions at fixed sampling noise and recomputes the rollout log probabilities for the first action under each tested suffix.

The [student loader](../research/ppo_bc/student.py) initializes both the frozen and trainable DPPO actors from identical weights and supports a trainable suffix. Future RL training must pass the same normalized tick history, reset handling, joint order and prediction settings. These BC jobs perform no RL updates.
