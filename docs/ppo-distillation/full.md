# Full-episode DeXtreme distillation results

The 17 frozen students ran under 26 execution settings. Each setting used 1,024 first episodes per simulator seed, for 79,872 student episodes. All reached native termination. The reference row uses the same teacher checkpoint and full episodes from the [duration audit](teacher-duration.csv). The [summary](full-summary.csv) and [individual seed results](full-seeds.csv) retain the original run identifiers.

## Recurrent policies

The four students share the [PPO action network](../ppo-distillation.md#matched-recurrent-policies). Return is the undiscounted reward through termination. Each goal earns 250 points and restarts the timeout. Success counts an episode once if the hand reaches at least one goal.

| Policy | Return 303 | Return 404 | Return 505 | Mean return | Goals per episode | Mean ticks | Success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PPO teacher | 4,446.4 | 4,338.7 | 4,194.6 | 4,326.56 | 15.11 | 961.2 | 66.60% |
| Direct BC | 4,133.3 | 4,433.6 | 3,649.9 | 4,072.24 | 14.21 | 897.8 | 67.06% |
| One-step diffusion | 4,619.2 | 4,624.9 | 4,440.0 | 4,561.37 | 15.91 | 995.1 | 66.80% |
| Two-step diffusion | 3,169.6 | 4,300.7 | 4,847.8 | 4,106.06 | 14.31 | 905.1 | 67.45% |
| Four-step diffusion | 5,151.7 | 4,541.7 | 3,386.4 | 4,359.92 | 15.20 | 963.2 | 66.34% |

All students used training seed 101. Each mean covers three simulator seeds, and simulator initial states can vary across runs. These data support a comparison of the saved checkpoints. Additional training seeds would help establish whether the ordering persists.

## Feedforward policies

The best feedforward student used 16 observations, one denoising step and one target per tick. Every multi-target checkpoint earned its highest mean return when the policy executed only the first action and replanned immediately.

The identifier gives observation history (h), denoising steps (d) and predicted targets (p). The direct student uses action regression. The executed column counts actions taken before replanning.

| Checkpoint | Executed | Mean return | Goals per episode | Mean ticks | Success |
| --- | ---: | ---: | ---: | ---: | ---: |
| `h16-d1-p1` | 1 | 1,785.36 | 5.97 | 478.1 | 55.08% |
| `h16-direct-p1` | 1 | 1,460.96 | 4.85 | 406.1 | 53.16% |
| `h16-d1-p2` | 1 | 1,449.48 | 4.77 | 408.5 | 52.28% |
| `h16-d1-p4` | 1 | 1,335.97 | 4.32 | 380.3 | 51.27% |
| `h16-d2-p1` | 1 | 1,258.42 | 4.15 | 378.1 | 50.33% |
| `h16-d1-p4` | 2 | 1,149.76 | 3.49 | 358.9 | 47.07% |
| `h16-d1-p2` | 2 | 1,079.48 | 3.34 | 348.5 | 47.04% |
| `h16-d4-p1` | 1 | 785.24 | 2.54 | 288.1 | 45.93% |
| `h16-d4-p2` | 1 | 679.12 | 2.14 | 263.5 | 42.22% |
| `h16-d4-p4` | 1 | 623.64 | 1.80 | 256.1 | 39.29% |
| `h4-d4-p1` | 1 | 594.44 | 1.93 | 243.0 | 41.21% |
| `h16-d8-p1` | 1 | 584.48 | 1.86 | 248.9 | 41.18% |
| `h16-d4-p4` | 2 | 507.09 | 1.37 | 237.8 | 33.72% |
| `h16-d4-p2` | 2 | 486.72 | 1.44 | 231.2 | 34.99% |
| `h16-d20-p1` | 1 | 419.60 | 1.30 | 211.6 | 35.12% |
| `h16-d4-p8` | 1 | 388.51 | 0.98 | 209.6 | 29.56% |
| `h16-d1-p4` | 4 | 387.67 | 0.90 | 198.0 | 29.75% |
| `h1-d4-p1` | 1 | 380.66 | 1.19 | 198.1 | 35.29% |
| `h16-d4-p8` | 2 | 288.64 | 0.66 | 187.5 | 23.40% |
| `h16-d4-p4` | 4 | 213.73 | 0.49 | 168.2 | 21.55% |
| `h16-d4-p8` | 4 | 122.99 | 0.23 | 141.4 | 13.31% |
| `h16-d4-p8` | 8 | 43.12 | 0.06 | 120.0 | 5.21% |

## Reproduction

From `research/ppo_bc`, set `root` to the original student directory. Set `teacher` to a fresh directory for the teacher scores, or reuse the full duration audit directory and skip the teacher commands. The teacher run directory must be named `joint_absolute`. Set `PPO_CHECKPOINT` to the final epoch 20,360 checkpoint. Use absolute paths.

```bash
mkdir -p "$teacher"
for seed in 303 404 505; do
  EVAL_GPU=0 bash ../ls6/score.sh --run "$PPO_RUN" --checkpoint "$PPO_CHECKPOINT" --steps 1000734720 --seed "$seed" --full --output "$teacher/$seed.json"
done
for gpu in 0 1 2; do bash full.sh "$root" "$gpu" & done
wait
python3 -B report_full.py "$root" "$teacher"
```

The [runner](../../research/ppo_bc/full.sh) maps GPUs 0, 1 and 2 to seeds 303, 404 and 505. It skips completed files. The recorded runs used up to four parallel workers per GPU under CUDA MPS for most checkpoints. The default uses one worker per GPU. The [scorer](../../research/ls6/score_1b.py) masks rewards after the first terminal transition. A 12,000-tick guard rejects any unfinished run. The [report](../../research/ppo_bc/report_full.py) checks identifiers, seeds, completion and reward totals before exporting both tables.
