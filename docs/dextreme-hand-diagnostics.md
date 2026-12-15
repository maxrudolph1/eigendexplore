# DeXtreme hand integration checks

On December 14, 2026, isolated simulator tests identified self-collisions that interfere with Wuji knuckle flexion and Sharpa thumb flexion. These tests used frozen policies and scripted commands. Neither production simulator was edited.

## What the policies do near 200M steps

The [replay set](agent_logbook.md#a039) contains 384 first episodes per hand from seed 202. The local Allegro control used 199,229,440 steps and 4,096 environments. Wuji and Sharpa used 196,608,000 steps and 3,072 environments for training. All use recurrent joint-absolute PPO. The separate [Allegro control](https://forge.coreweave.com/wandb/maxrudolph/dppo/runs/dex1b-150974-allegro-joint-absolute-101) now training with 3,072 environments will allow a closer comparison.

| Hand | Active entering tick 120 | Reached a goal by tick 238 | Median cube turn | Mean reduction in goal error |
| --- | ---: | ---: | ---: | ---: |
| Allegro | 276 | 20 | 82.1° | 31.3° |
| Wuji | 246 | 0 | 20.1° | 0.7° |
| Sharpa | 276 | 1 | 13.7° | 3.3° |

The angle columns compare ticks 11 and 120 among episodes still active entering tick 120 with no success through that tick. Turn is the shortest rotation between endpoint orientations. The last column measures progress toward the original goal. This selection omits early falls and early successes. Sharpa retained the cube about as often as Allegro over four seconds but did little to turn it toward the goal.

A second recurrent actor saw the same trajectory with permuted goal rotations and recomputed relative rotations. Its actions never entered the simulator. Over the first 48 ticks before termination or goal, the RMS change in normalized commands was 0.590 for Allegro, 0.367 for Wuji and 0.438 for Sharpa (1,024 lanes, seed 205). All actors respond to goal inputs. That response alone does not establish effective control. About 79%, 89% and 90% of the respective original command coordinates had magnitude at least 0.95 before host smoothing.

## Isolating interference

Moved the cube 0.5 m aside and compared measured joints with the simulator's filtered position targets at tick 26. Each condition used 150 lanes with randomized physics under the fixed play ranges. The numbers below are mean absolute errors on the specified axes, in radians. Groups used different lanes.

| Motion | Seed | Standard collisions | Selective exclusions |
| --- | ---: | ---: | ---: |
| Wuji four non-thumb knuckles, curl | 204 | 1.003 | 0.036 |
| Wuji four non-thumb knuckles, curl | 205 | 0.971 | 0.034 |
| Sharpa thumb base flexion, other fingers open | 205 | 0.404 | 0.021 |

- Wuji excluded only the pairs between `right_palm_link` and `right_finger{2,3,4,5}_link2`, using one shared filter bit per pair. With only the index pair excluded, the index knuckle reached a median 0.99 rad against a roughly 1 rad target, while the other three remained within 0.16 rad of zero (seed 204). Across all 20 joints, excluding all four pairs reduced mean error from 0.240 to 0.026 rad. The four-knuckle error was still 1.004 versus 0.032 rad at tick 61.
- Sharpa excluded only `right_hand_C_MC` against `right_thumb_MC`. Excluding a different pair, `right_thumb_MC` against `right_thumb_PP`, left 0.379 rad of thumb base error. With the proposed exclusion the error at tick 61 was 0.011 rad versus 0.387 by default.

The tests identify simulator contacts that block requested joint motions. Their physical fidelity needs checking against the intended joint clearances. No change to cube contacts, actuator gains, PPO settings or the reward is needed to reproduce these motion differences.

## With cube contact

Replayed the frozen epoch 4,000 actors with their usual reset settings, changing only the indicated collision pairs. Each cell below counts still-active first episodes entering tick 120 (about four seconds). There were 400 lanes per seed and condition, randomly assigned with permutation seed 945. The exact same initial lane states were not paired.

| Hand | Seed | Standard | Selective exclusions |
| --- | ---: | ---: | ---: |
| Wuji | 206 | 177 | 304 |
| Wuji | 207 | 234 | 316 |
| Sharpa | 206 | 267 | 255 |
| Sharpa | 207 | 262 | 281 |

Wuji retention increased from 411/800 (51.4%) to 620/800 (77.5%). Sharpa changed from 529/800 (66.1%) to 536/800 (67.0%), with opposite directions across seeds. Neither hand consistently reduced angular error more after the change. The actors learned under the original physics. These short checks cannot establish whether training with the exclusions improves reorientation.

For Wuji the four pairs are a strong candidate for a controlled training comparison. For Sharpa inspect the thumb workspace and contact geometry around the cube before choosing a training change. Preserve current checkpoints and compare first-episode successes under both the training and modified collision settings.

## Reproduction

The private cluster folder `eigendexplore/embodiments-20261214/diagnostics` contains scripts, host adaptations, logs, raw trajectories and an environment guide. Run the following there for the saved analyses. The scripts for simulator reruns and the exact group definitions are listed in its README.

```sh
for script in replay_stats joint_errors thumb_stats summarize cube_stats
do
    ../videos/env/bin/python "$script.py"
done
```
