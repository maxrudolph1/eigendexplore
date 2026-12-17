# Wuji behavior cloning by training set size

The [local launcher](../research/ppo_bc/wuji_local.sh) fits two recurrent policies from scratch at each of seven budgets. Its only teacher is the corrected Wuji vanilla PPO checkpoint from task 151078_0, training seed 101, epoch 20,360. The simulator uses its matching palm collision exclusions and saved PPO training configuration. All demonstrations come directly from Wuji.

The seven budgets are 25k, 50k, 100k, 500k, 1M, 5M and 10M usable pairs.

## Simulator distribution

The [environment builder](../research/dextreme_hands/training_env.py) loads the resolved PPO training YAML. For collection, validation and scoring it restores all 27 final ADR ranges and action smoothing (0.167425) from the 1,000,734,720-step checkpoint. It keeps native boundary worker sampling, randomized initial progress and the 50-goal limit. The limits stay fixed so that policy performance cannot change the test distribution. Shard metadata, student configs and score files carry the same distribution record.

The original PPO training run sampled Gaussian actions in 3,072 parallel environments while its curriculum evolved. This comparison uses 1,024 environments per seed and the frozen teacher's clipped mean. Its episode averages need not reproduce the rolling W&B training metric. The earlier fixed-play collection and scores in [A056](agent_logbook.md#a056) are excluded.

## What counts as a sample

One sample is a 58-dimensional actor observation paired with the teacher's clipped 20-dimensional mean joint command at 30 Hz. Keep both successful and unsuccessful demonstrations. The [collector](../research/ppo_bc/wuji_collect.sh) uses seeds 810, 811 and 812 for training, each with 1,024 lanes and 4,096 ticks. Seed 910 supplies 1,024 × 1,024 held-out ticks.

The [sampler](../research/ppo_bc/budgets.py) shuffles lanes once with seed 101. It visits groups of 128 lanes, extending each group by 512 ticks per round until the budget is reached. Within each group it proceeds tick by tick and stops at the exact label count. The observation after each terminal signal updates memory and contributes neither a label nor normalization statistics. Each larger subset extends the previous one. Both methods use the same intervals, saved as lane-major start, exclusive end and total context-only rows after concatenating shards along the lane axis.

## Controlled comparison

Both models have a 1,024-unit LSTM with layer normalization, two 512-unit ELU layers and a 20-dimensional output. Both produce a single command per tick. The [trainer](../research/ppo_bc/recurrent.py) uses seed 101, 128 recurrent slots, 16 ticks per unroll and 20,000 AdamW updates with cosine learning rate decay from 0.0003 to 0.00003. The sampler cycles through the selected lane prefixes and clears memory only when switching prefixes. It carries memory through episode resets as in PPO. Smaller datasets receive more passes.

- Diffusion BC predicts clean commands under a four-step cosine schedule and samples with four reverse steps during evaluation.
- Gaussian BC uses the original PPO policy parameterization with a mean head and 20 learned state-independent log standard deviations initialized to zero. It maximizes diagonal Gaussian likelihood of the teacher commands. Evaluation executes the clipped mean.

Each run checks held-out replay and action error, then scores 1,024 episodes per simulator seed (303, 404 and 505). Each lane skips its randomized startup episode and counts from the next physical reset through native termination. The evaluator rejects unfinished lanes after 26,000 ticks including startup. The [report](../research/ppo_bc/wuji_compare.py) checks matched intervals, writes per-seed scores and averages, and plots completed poses per episode, total completed poses, return and held-out action MAE. Each native reach bonus counts as one completed target pose, including repeated goals within an episode. Compare these metrics across policy types. Their training losses have different units. Variation across evaluation seeds does not measure variation across independently trained policies.

## Reproduction

Use the simulator setup in [the hand BC guide](paired-hand-bc.md#launch). Export BC_REPO, BC_ROOT, DEX_ENV, WUJI_HOST, WUJI_TEACHER and WUJI_CONFIG (the resolved training YAML). Set PLOT_PYTHON to a Python with Matplotlib. Use an empty shared output directory and the matching ordered list of Wuji joint names.

```bash
mkdir -p "$BC_ROOT/data"
cp "$WUJI_HOST/joint_order.json" "$BC_ROOT/wuji.json"
bash research/ppo_bc/wuji_local.sh
```

### Single-GPU execution

Run the commands above inside an interactive GPU allocation. The launcher collects missing data, audits alignment, performs a 40-update smoke test at 10M and checks nesting. It trains both methods concurrently at each size and completes all fits before evaluating in pairs. It refreshes the comparison after each evaluation pair. If a separate collector is already writing to the same directory, set COLLECTOR_PID to its process ID before starting. Inspect `local/<method>-<samples>.state` and the corresponding log for progress. Models, intervals and scores live under `<method>/<samples>/lstm-d<depth>/`.

### Vanilla PPO comparison

Use the same Wuji host, training configuration and seed 101 final checkpoint as for collection. In the GPU allocation run the [teacher evaluator](../research/ppo_bc/wuji_teacher.sh) once, then regenerate the report.

```bash
bash research/ppo_bc/wuji_teacher.sh 303 404 505
python3 research/ppo_bc/wuji_compare.py "$BC_ROOT"
```

The teacher runs its clipped recurrent mean for the same 1,024 post-startup episodes per seed through native termination. Compare the total across 3,072 episodes and the average number of target poses completed per episode. The dashed line is the teacher. The CSV column `poses_minus_teacher` is the student total minus the teacher total. Held-out imitation error applies only to students. The simulator can produce slightly different initial observations with the same seed, so the comparison is across seed averages.
