# Allegro to Wuji joint-only retargeting

[Experiment E015](../../experiment_logbook.md#e015) produced **10,000,000 usable state–command pairs** and 32,652 held-out pairs. The source is the Allegro vanilla PPO teacher from run 150974_0, seed 101, epoch 20,360 (1,000,734,720 steps). No Wuji policy was trained or evaluated in this study.

![Fingertip spacing errors for the three pilot methods and the two types of retargeted training data](spacing.png)

## What the mapping preserves

The Allegro teacher sees its normal task observations. The [collector](../../../research/dextreme_hands/allegro_pairs.py) pairs the 16 measured joint angles before each step with the clipped recurrent mean command computed from that same observation. It checks that the command equals the next observation's action history. The retargeter receives joint configurations, hand geometry and reset flags. Object state, goals, rewards and contacts never enter the fit.

The [solver](../../../research/dextreme_hands/allegro_to_wuji.py) uses each simulator's right-hand URDF. It matches the thumb, index, middle and ring fingers. Wuji's four little-finger joints stay at zero radians and are excluded from supervision. On Allegro the fingertip mesh centers lie 26.7 mm beyond the distal joint for the three fingers and 42.3 mm for the thumb. Wuji uses the fixed tip links.

For hand $H$, let $b_H$ denote the middle knuckle and $B_H$ an orthonormal basis at zero joint angles. Its first axis points along the extended middle finger. The third axis is the normalized cross product of that axis with the ring-to-index knuckle vector. The second completes the right-handed frame. The scalar $s$ is Wuji's middle-finger chain length divided by Allegro's, measured along successive joint origins to the tip.

For an Allegro configuration $u$, the target for landmark $j$ on finger $i$ in Wuji palm coordinates is

$$
T_{ij}(u) = b_W + s B_W B_A^\top \left(F^A_{ij}(u)-b_A\right).
$$

Here $F^H$ gives forward-kinematic positions in millimeters. Each finger contributes its third and fourth joint origins and its tip. For candidate Wuji angles $x$ in radians, the geometric objective is

$$
G(x,u) = \sum_{i,j} w_j^2 \left\|F^W_{ij}(x)-T_{ij}(u)\right\|_2^2,
\qquad w=(0.5,0.5,1).
$$

Each intermediate landmark contributes one quarter of the squared-error weight of the tip. A damped least-squares solver uses revolute joint Jacobians, re-solves for free joints when limits bind, clips each update to 0.25 rad per joint and keeps the lowest-cost evaluated pose per finger. The update bound applies per solver iteration. It does not limit motion between frames.

## Two distinct penalties at 30 Hz

Write $q_t$ for measured Allegro angles and $a_t$ for its normalized command. The [converter](../../../research/dextreme_hands/wuji_pretrain.py) recovers desired angles before simulator noise and smoothing, componentwise from the Allegro limits $l_A,h_A$.

$$
d_t=l_A+\tfrac12(a_t+1)\odot(h_A-l_A).
$$

Both fits are approximate constrained minimizations within Wuji joint limits over the 16 shared joints.

1. **Measured pose.** Initialize at the previous Wuji pose and use 10 iterations. At the first tick and immediately after a terminal signal, omit the penalty and initialize from reordered, clipped joint angles. The state fit is causal and never uses the current command.

$$
x_t \approx \arg\min_x \left[G(x,q_t)+18^2\|x-x_{t-1}\|_2^2\right].
$$

2. **Desired command.** Initialize at the current fitted pose and use 12 iterations. The reference is $x_t$ even on the first frame. There is no previous-command term.

$$
y_t \approx \arg\min_y \left[G(y,d_t)+12^2\|y-x_t\|_2^2\right].
$$

The coefficients (18 and 12 mm/rad) were chosen manually after observing abrupt thumb movements. The stronger state penalty favors continuity. The weaker command penalty encourages a similar joint configuration while allowing the desired pose to lead the measured one. It can shrink commanded displacements. No coefficient sweep or controlled ablation established optimality or measured the size of that bias. Joint jumps of about 2.03 rad still occur.

## Evidence and limitations

The [pilot](comparison.jsonl) used 256 ticks from 32 lanes on seed 810. Direct transfer swapped the first two non-thumb joints and clipped to Wuji limits. Finger IK anchored and scaled each chain independently. Palm IK used one frame and scale across all four fingers. Both pilot IK methods ran 24 iterations without either penalty. The [videos](../../agent_logbook.md#a060) show those pilot fits.

The shared metric is the mean absolute difference between Wuji fingertip distances and scaled Allegro distances across the six shared fingertip pairs. Smaller values indicate better spacing. This diagnostic differs from the landmark objective. Pilot errors were 27.75 mm for direct transfer, 14.91 mm for finger IK and 8.50 mm for palm IK. At least one thumb joint hit a limit in 99.9% of pilot palm fits.

The [training manifest](manifest.json) reports per-file means. Weighting by usable labels gives **7.90 mm for measured poses and 22.82 mm for desired commands**. The corresponding held-out errors were 7.90 and 23.44 mm. The pilot and full collection use different samples. These numbers describe geometry only. They do not establish dynamic feasibility, collision avoidance or downstream policy quality.

## Reproduction and data use

- Follow [A059](../../agent_logbook.md#a059) and [A060](../../agent_logbook.md#a060) for the pilot and rendering. Use [A061](../../agent_logbook.md#a061) for the held-out split and [A062](../../agent_logbook.md#a062) for the [10M builder](../../../research/dextreme_hands/wuji_10m.py). The latter two use the [training environment](../../../research/dextreme_hands/training_env.py) with the teacher's 27 final randomization ranges, native boundary sampling, 50-goal cap and smoothing of 0.167425. The earlier fixed-play smoke data are excluded.
- The external dataset is under `eigendexplore/allegro-wuji-10m-20261217` in cluster artifact storage. Read `train/manifest.json` for filenames relative to `train/`. Training seeds 810–819 contribute 1,024 lanes each. Validation uses `valid.pt` from seed 910. Exclude the pilot training split because it overlaps seed 810.
- The ten files retain 10,014,720 rows. The time mask excludes 14,720 post-terminal or surplus rows. Load each file with `torch.load(path, map_location="cpu", weights_only=True, mmap=True)`. Preserve temporal order within lanes. Start recurrent memory fresh per file and carry it across episode boundaries. The IK prior resets separately.
- Each state contains 20 normalized measured angles, 18 zero placeholders for missing task features and 20 previous normalized commands. Keep `input_mask` false entries zero after normalization. Action history starts at zero. Targets are 20 normalized absolute Wuji commands. Zero radians can map to a nonzero normalized value.
- Apply `valid[..., None] & action_mask` to per-joint losses before reducing, and divide by the number of supervised elements. The native [E014](../../experiment_logbook.md#e014) training loop needs this masking logic to use the dataset.
