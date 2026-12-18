# How the denoising cutoff affects Allegro-to-Wuji transfer

The 0.25 split helped most at 50k and 100k Wuji examples. With the extra joint-angle penalty it completed 6,486 poses at 100k, **26.2% more than scratch diffusion** and **9.9% more than scratch Gaussian**. At 500k and 1M, every transfer configuration fell short of both scratch baselines.

## Rollout results

| Target pairs | Scratch diffusion | Scratch Gaussian | Best original IK | Best with angle penalty | Transfer policies beating diffusion / Gaussian |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 25k | 159 | 262 | 156 | 172 | 1 / 0 |
| 50k | 622 | 970 | 909 | 899 | 6 / 0 |
| 100k | 5,141 | 5,900 | 5,948 | 6,486 | 4 / 2 |
| 500k | 56,670 | 55,839 | 55,037 | 53,707 | 0 / 0 |
| 1M | 77,928 | 82,907 | 77,484 | 77,265 | 0 / 0 |

At 100k the angle-penalized mapping with a 0.25 split completed 2,209, 2,154 and 2,123 poses on the three seeds. The gains over scratch diffusion were 401, 475 and 469. Changing only fine-tuning to all noise levels reduced the total to 3,219. Changing only pretraining to all noise levels yielded 5,445. Both stages mattered for this result. The same split with the original mapping also beat both baselines, though its margin over Gaussian was only 48 poses.

The 0.25 split restricts target supervision to the last denoising step. With the angle penalty its total dropped to 10,063 at 500k and 5,802 at 1M, far below the corresponding full-range fine-tunes of 52,520 and 74,438. The best transfer result at 500k used full-range pretraining and the lowest three steps for fine-tuning. At 1M it used the upper half for pretraining and all steps for fine-tuning. Both used the original mapping. The study supports a sample-dependent effect and leaves generalization across training seeds untested.

![Completed poses across five target budgets for two mappings and ten diffusion schedules alongside both scratch baselines](rollouts.png)

Each cell counts completed cube orientations in 3,072 full episodes. The rows give the pretraining lower cutoff and the fine-tuning upper cutoff. Both scratch baselines come from the [seven-budget Wuji study](../wuji-bc/README.md).

[Policy totals, mean return and held-out MAE](comparison.csv) · [Individual evaluation seeds](per-seed.csv) · [Scratch scores by seed](../wuji-bc/per-seed.csv)

## What was held fixed

**Source data.** Both mappings use the same 10 million training labels from the frozen 1B-step Allegro PPO teacher, seeds 810–819. Each has a separate 32,652-label validation split. Original palm IK matches two intermediate joint positions and the fingertip on each of four fingers, with causal joint-space penalties. The second mapping adds a squared angle penalty of 12² times the squared distance in radians from the reordered Allegro angles clipped to Wuji limits, for both measured poses and commands. The solver uses millimeters. This is a soft anatomical correspondence. Finger axes and joint limits differ.

| Mapping | Training pose spacing MAE | Training command spacing MAE | Validation pose spacing MAE | Validation command spacing MAE |
| --- | ---: | ---: | ---: | ---: |
| [Original palm IK](../allegro-wuji/manifest.json) | 7.90 mm | 22.82 mm | 7.90 mm | 23.44 mm |
| [With joint-angle penalty](joint-manifest.json) | 7.52 mm | 20.42 mm | 7.85 mm | 20.98 mm |

Spacing measures pairwise fingertip distances. Both mappings can make abrupt jumps. See the [IK equations](../allegro-wuji/README.md). Pretraining uses 20 measured angles, 18 zeros for missing task inputs and 20 previous commands. Loss covers 16 mapped action coordinates on valid ticks. The pinky has no Allegro counterpart. Each lane starts with fresh recurrent memory, which carries across physical resets within a file.

**Noise schedule.** The four cosine DDPM indices 0, 1, 2, 3 go from least to most noise. Cutoffs partition the four steps into equal time bins. They do not specify a noise standard deviation. For integer k, pretraining with lower cutoff k/4 samples uniformly from indices k through 3. Fine-tuning with upper cutoff k/4 samples indices 0 through k−1. At 0.25, for instance, the matched split pretrains on 1, 2, 3 and fine-tunes on 0. A lower cutoff of 0 or upper cutoff of 1 uses all steps in that stage. All evaluations run 3, 2, 1, 0. The same network serves every step, so fine-tuning can change its behavior even on omitted steps.

**Target data and compute.** Each mapping has four source checkpoints. For each target size we fine-tuned the three restricted source checkpoints on the matching low-noise range and on all steps. We fine-tuned the full-source checkpoint on each of the four ranges. This gives ten policies per mapping per size. Each uses the same nested lane intervals as the corresponding scratch run. Fine-tuning loads actor weights, recomputes normalization on the selected target data, restores task inputs and all 20 outputs, and starts a new optimizer. The full-range scratch comparison matches target updates. Transfer adds a pretraining stage, so it uses twice as many total updates. There is no scratch low-noise-only control.

Both stages use seed 101, a 1,024-unit LSTM, two 512-unit ELU layers, clean-command prediction, 128 lanes × 16 ticks per update, 20,000 AdamW updates and cosine learning-rate decay from 0.0003 to 0.00003. The [scratch protocol](../../wuji-bc-data.md) describes the Wuji expert and sample selection.

**Scoring.** Each policy runs 1,024 lanes per seed (303, 404, 505) on the frozen Wuji PPO training distribution. The evaluator discards the randomized startup episode and scores the next full episode in each lane, including repeated goals. Every reach bonus counts as a pose. The per-seed CSV reports mean return, episode length in ticks, the fraction of episodes with at least one pose and the pose-count difference from scratch diffusion. Simulator variation can change initial observations within a seed. Evaluation seeds do not replicate training. Selecting the best of 20 settings per budget on these scores is exploratory.

## Reproduction

Use the pinned [Wuji BC environment](../../wuji-bc-data.md#reproduction) and its completed scratch sweep. Build the [original dataset](../../agent_logbook.md#a062). For the second mapping, use the same raw training shards and held-out source from [A061](../../agent_logbook.md#a061). Set OUT to a fresh shared directory, ORIGINAL to the original dataset directory, VALID_RAW to the held-out Allegro NPZ, and A and W to the two URDF paths. Run from the repository root with the Allegro teacher environment active.

```bash
mkdir -p "$OUT/joint"
ln -s "$ORIGINAL/source" "$OUT/joint/source"
scripts=research/dextreme_hands
python "$scripts/wuji_pretrain.py" "$A" "$W" "$ALLEGRO_TEACHER" "$VALID_RAW" "$OUT/joint/valid.pt" --angle-penalty 12
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python "$scripts/wuji_10m.py" "$A" "$W" "$ALLEGRO_TEACHER" "$OUT/joint" "$OUT/joint/valid.pt" --angle-penalty 12 --workers 8
```

Place a checkout including the DPPO submodule at `$OUT/code`. In `$OUT/env.sh`, export OUT, BC_REPO pointing to that checkout, SOURCE pointing to `$ORIGINAL/train`, BC_ROOT pointing to the finished Wuji scratch sweep, DEX_ENV, WUJI_HOST, WUJI_TEACHER and WUJI_CONFIG. Include DEX_COMPAT if needed by the installation. Run the following from OUT on a GPU. Multiple workers in the same directory claim separate tasks with file locks. Use `--once` to run just one available task. The smoke test checks both stages, replay and one seed. Its scores are excluded.

```bash
source ./env.sh
scripts=code/research/ppo_bc
bash "$scripts/wuji_transfer.sh" smoke palm
python3 "$scripts/wuji_worker.py"
python3 "$scripts/wuji_transfer_report.py" "$OUT" "$BC_ROOT"
python3 "$scripts/wuji_transfer_plot.py" "$OUT" "$BC_ROOT"
```

The [worker](../../../research/ppo_bc/wuji_worker.py) calls the [launcher](../../../research/ppo_bc/wuji_transfer.sh), [source trainer](../../../research/ppo_bc/wuji_source.py), [target trainer](../../../research/ppo_bc/recurrent.py) and [rollout evaluator](../../../research/dextreme_hands/score.py). Checkpoints and raw scores remain external under `{palm,joint}/pre-{k}/` and `{palm,joint}/p{k}-f{h}/{samples}/lstm-d4/`. In those paths k and h are integer bin boundaries. The [report](../../../research/ppo_bc/wuji_transfer_report.py) consumes all three seed files per completed run. The [plot](../../../research/ppo_bc/wuji_transfer_plot.py) requires Matplotlib.
