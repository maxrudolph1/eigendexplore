# DeXtreme policy videos

[Watch the six-policy comparison](comparison.mp4) · [Full-episode results](../full.md)

[![The Allegro hand reorienting a colored cube in six policy rollouts](preview.jpg)](comparison.mp4)

The first 20 seconds show lane 9, where all six policies keep manipulating the cube. At 20 seconds the video switches to lane 0, where several policies end early. The top row shows the PPO teacher, recurrent direct BC and recurrent one-step diffusion. The bottom row shows recurrent two-step and four-step diffusion and the highest-return feedforward student.

The small cube shows the target orientation. A positive goal bonus increments the counter. When an episode ends, its panel holds the terminal frame. Each individual clip shows lanes 9 and 0 plus the longest surviving example among the other 62 recorded lanes, breaking ties by lane number. A long example can still end early.

These are fresh simulator rollouts at seed 303, rendered from measured rigid-body poses at 30 fps. The lane numbers match across clips, but GPU physics and randomization can vary across runs. The examples were selected for viewing. The table reports the separate three-seed full-episode evaluation, with 3,072 episodes per row.

## Individual clips

| Policy video | Actions executed before replanning | Mean return | Goals per episode |
| --- | ---: | ---: | ---: |
| [PPO teacher](teacher-k1.mp4) | 1 | 4,326.56 | 15.11 |
| [Recurrent direct BC](lstm-d0-k1.mp4) | 1 | 4,072.24 | 14.21 |
| [Recurrent one-step diffusion](lstm-d1-k1.mp4) | 1 | 4,561.37 | 15.91 |
| [Recurrent two-step diffusion](lstm-d2-k1.mp4) | 1 | 4,106.06 | 14.31 |
| [Recurrent four-step diffusion](lstm-d4-k1.mp4) | 1 | 4,359.92 | 15.20 |
| [Direct MLP, 16 frames](h16-direct-p1-k1.mp4) | 1 | 1,460.96 | 4.85 |
| [MLP, 1 frame, 4 denoising steps, 1 target](h1-d4-p1-k1.mp4) | 1 | 380.66 | 1.19 |
| [MLP, 16 frames, 1 denoising step, 1 target](h16-d1-p1-k1.mp4) | 1 | 1,785.36 | 5.97 |
| [MLP, 16 frames, 1 denoising step, 2 targets](h16-d1-p2-k1.mp4) | 1 | 1,449.48 | 4.77 |
| [MLP, 16 frames, 1 denoising step, 2 targets](h16-d1-p2-k2.mp4) | 2 | 1,079.48 | 3.34 |
| [MLP, 16 frames, 1 denoising step, 4 targets](h16-d1-p4-k1.mp4) | 1 | 1,335.97 | 4.32 |
| [MLP, 16 frames, 1 denoising step, 4 targets](h16-d1-p4-k2.mp4) | 2 | 1,149.76 | 3.49 |
| [MLP, 16 frames, 1 denoising step, 4 targets](h16-d1-p4-k4.mp4) | 4 | 387.67 | 0.90 |
| [MLP, 16 frames, 2 denoising steps, 1 target](h16-d2-p1-k1.mp4) | 1 | 1,258.42 | 4.15 |
| [MLP, 16 frames, 20 denoising steps, 1 target](h16-d20-p1-k1.mp4) | 1 | 419.60 | 1.30 |
| [MLP, 16 frames, 4 denoising steps, 1 target](h16-d4-p1-k1.mp4) | 1 | 785.24 | 2.54 |
| [MLP, 16 frames, 4 denoising steps, 2 targets](h16-d4-p2-k1.mp4) | 1 | 679.12 | 2.14 |
| [MLP, 16 frames, 4 denoising steps, 2 targets](h16-d4-p2-k2.mp4) | 2 | 486.72 | 1.44 |
| [MLP, 16 frames, 4 denoising steps, 4 targets](h16-d4-p4-k1.mp4) | 1 | 623.64 | 1.80 |
| [MLP, 16 frames, 4 denoising steps, 4 targets](h16-d4-p4-k2.mp4) | 2 | 507.09 | 1.37 |
| [MLP, 16 frames, 4 denoising steps, 4 targets](h16-d4-p4-k4.mp4) | 4 | 213.73 | 0.49 |
| [MLP, 16 frames, 4 denoising steps, 8 targets](h16-d4-p8-k1.mp4) | 1 | 388.51 | 0.98 |
| [MLP, 16 frames, 4 denoising steps, 8 targets](h16-d4-p8-k2.mp4) | 2 | 288.64 | 0.66 |
| [MLP, 16 frames, 4 denoising steps, 8 targets](h16-d4-p8-k4.mp4) | 4 | 122.99 | 0.23 |
| [MLP, 16 frames, 4 denoising steps, 8 targets](h16-d4-p8-k8.mp4) | 8 | 43.12 | 0.06 |
| [MLP, 16 frames, 8 denoising steps, 1 target](h16-d8-p1-k1.mp4) | 1 | 584.48 | 1.86 |
| [MLP, 4 frames, 4 denoising steps, 1 target](h4-d4-p1-k1.mp4) | 1 | 594.44 | 1.93 |

## Reproduction

From `research/ppo_bc`, use the same absolute paths as the [full evaluation](../full.md#reproduction). Set `captures` and `videos` to fresh output directories and `urdf` to the installed Allegro asset `assets/urdf/kuka_allegro_description/allegro_v4_caps.urdf`. The [collector](../../../research/ppo_bc/record_rollout.py) uses the Isaac Gym training environment. It retains the first 64 lanes of each 1,024-lane batch for up to 600 ticks.

Run the [mesh renderer](../../../research/ppo_bc/replay_mesh.py) and encoders in a modern Python environment with NumPy, SciPy, trimesh, Pillow, imageio-ffmpeg, ModernGL, glcontext, EGL and the DejaVu Sans fonts. The renderer uses the URDF visual meshes and measured scales. A dark edge on each cube face clarifies orientation.

```bash
for gpu in 0 1 2; do
  bash record_grid.sh "$root" "$PPO_RUN" "$PPO_CHECKPOINT" "$captures" "$gpu" &
done
wait
python -B render_rollout.py "$urdf" "$videos" "$captures"/*-k*.npz
python -B compare_videos.py "$videos"
```
