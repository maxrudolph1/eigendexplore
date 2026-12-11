# Agent logbook

This log records substantive work on the benchmark and related research. Timestamps use local time with an explicit UTC offset. Paths under `research/` identify local research files.

## Table of contents

- [A010 — Adopt the upstream 6 Hz pipeline and training-only PCA](#a010)
- [A009 — Check upstream retargeting on cached MANO fits](#a009)
- [A008 — Review upstream Allegro retargeting](#a008)
- [A007 — Resume both diffusion policies to 100,000 steps](#a007)
- [A006 — Compare full EgoStand diffusion BC runs](#a006)
- [A005 — Set up repository documentation conventions](#a005)
- [A004 — Train joint-pose diffusion BC with DPPO backbones](#a004)
- [A003 — Launch full EgoStand retargeting](#a003)
- [A002 — Fit and validate the first Allegro trajectories](#a002)
- [A001 — Start the EgoSuite-to-Allegro workflow](#a001)

<a id="a010"></a>

## A010 — 2026-12-11 14:20:19 -0600 — Adopt the upstream 6 Hz pipeline and training-only PCA

Merged upstream `a89b5f9` and connected fresh EgoStand MANO fits and Allegro trajectories to both diffusion backbones and a shared posture PCA baseline.

**Workflow**. Follow the [reproduction commands](../research/diffusion_bc/README.md#build-the-shared-6-hz-dataset). The adapter supplies extracted Parquet and quality files to the upstream reader. It preserves source times and 6 Hz ticks. Both sides stay in one UUID partition. The loader validates joint limits and segment lengths before making windows. The upstream fitter receives the training directory only. The previous local solver and its launch scripts were archived outside the checkout. See [A008](#a008) and [A009](#a009) for the mapping and cadence changes.

**Checks**. Seed 42 reproduced all 408 episode assignments from [A006](#a006). All source and sidecar frame counts matched. For a CPU check, pass one `--episode` per UUID for `07002087-8969-4b3a-adb1-1d207f3fab2f`, `a6c58b69-b533-4193-b076-00978aa95240` and `b76d4a5c-4f60-4042-a3ea-5f059f52c321`. Fresh MANO fits and 4,000-step retargeting produced 134 training and 80 validation hand frames. The first five components explained 91.25% of training variance. Full-rank held-out reconstruction RMSE was below 1e-6 rad. The custom basis loaded for both sides. Each backbone ran with `--steps 1 --batch 4 --eval-count 4` on 86 training and 56 validation windows. The trajectory comparison rendered 24 frames. Both CPU examples passed. The [DeXtreme smoke run](dextreme.md#run) with the packaged Allegro EigenDExplore basis, seed 101 and `--num-envs 1024 --max-epochs 2` completed and saved a checkpoint.

**Scope**. This checks integration on three episodes. The full dataset, basis and policies still require a fresh run. Reconstruction measures posture compression and cannot establish forecasting accuracy.

<a id="a009"></a>

## A009 — 2026-12-11 14:09:29 -0600 — Check upstream retargeting on cached MANO fits

The [A008](#a008) solver accepted both pilot fits and returned finite, in-limit targets with the same 16 joint names in order.

For reproduction, load the four upstream modules from `git show a89b5f9:src/action_bench/retargeting/<module>.py` and the Allegro recipe at that revision. For each of `pilot/{kettle-right,sticker-left}-fit.npz`, select nearest timestamps to `np.arange(t[0], t[-1], 1/6)`, rebuild with `canonical_keypoints(mano_layer(models, side), pose, shape[None], side)` from saved MANO parameters and call `Retargeter(recipe)(inputs)` on CPU with 4,000 steps. Compare against the corresponding trajectory qpos at those indices.

Mean absolute joint differences were 0.268 and 0.266 rad respectively over 15 frames each. Sampling cadence and objective both changed. This checks compatibility only. The [A006](#a006) loader needs separate sampling ticks and source indices for downsampled input. No outputs saved or training performed.

<a id="a008"></a>

## A008 — 2026-12-11 14:07:03 -0600 — Review upstream Allegro retargeting

The [upstream recipe](https://github.com/hgupt3/eigendexplore/blob/a89b5f93ed5ffa3bb0e5ade3eccfa0214e8ea8bb/src/action_bench/assets/allegro/retarget.json) uses the human pinky for Allegro’s outer finger, while [A002](#a002) uses the ring finger.

Compared `git diff 895edbd...a89b5f9` with local `research/egosuite_allegro/pipeline.py` and the [A006](#a006) training loader. Upstream samples at 6 Hz and penalizes joint changes with a Huber loss. The local workflow fits at source cadence, projects velocities to 9 rad/s, then samples training windows at 10 Hz. Pilot and full-run sample archives contain 45-D MANO poses, ten shape parameters and timestamps. These support a matched comparison via upstream `canonical_keypoints` without repeating MANO optimization. Review only. No merge, retargeting or policy evaluation performed.

<a id="a007"></a>

## A007 — 2026-12-10 10:05:17 -0600 — Resume both diffusion policies to 100,000 steps

Submitted checkpoint-resumed continuation jobs for both full-data diffusion BC policies to reach 100,000 total optimizer steps.

**Configuration**. Continuations restore the model, EMA, optimizer, and sampling RNG states at step 10,000 and retain the original manifest, hyperparameters, and evaluation split. The new `diffusion-bc/full-100k/` run directory preserves the prior `full/` outputs. Verified that both checkpoint configurations match the current training files and full manifest. See [A006](#a006) for the 10,000-step comparison.

**Jobs**. U-Net `146259` and DPPO MLP `146261` use two CPUs and 4 GiB each. W&B sync jobs `146260` and `146262` depend on their respective training jobs. Job `146263` depends on both models and renders held-out trajectory comparisons. The commands are in local `research/diffusion_bc/continue.slurm`.

<a id="a006"></a>

## A006 — 2026-12-10 09:57:44 -06:00 — Compare full EgoStand diffusion BC runs

Verified full-data training for the U-Net and DPPO MLP and synchronized the recorded loss and validation metrics to W&B.

**Evidence**. The retargeting audit covered 408 source recordings and all 1,479 expected valid segments. It flagged 9,790 hand frames for quality exclusion. Both models trained for 10,000 optimizer steps on the same split with 844,492 training windows and 111,239 validation windows. Evaluation sampled 256 held-out windows.

| Model | Training noise MSE, final interval | Held-out trajectory MAE, previous targets | Held-out trajectory MAE, pose only |
| --- | ---: | ---: | ---: |
| U-Net | 0.090 | 0.176 rad | 0.176 rad |
| DPPO MLP | 0.183 | 0.237 rad | 0.235 rad |
| Hold last pose | | 0.139 rad | 0.139 rad |

**Deliverables**. W&B has 20 recorded training-loss points per run at the original optimizer steps. The trajectory viewer compares both EMA policies with the reference for three held-out motion quantiles. Local reproduction commands are in `research/diffusion_bc/README.md`.

**Limitations**. The U-Net predicts held-out trajectories more accurately than the MLP, while the hold-last baseline has the lowest aggregate MAE. Previous-target conditioning makes little difference on this evaluation. The trajectories are offline kinematic predictions, and the clips illustrate different motion magnitudes.

<a id="a005"></a>

## A005 — 2026-12-10 09:16:29 -06:00 — Set up repository documentation conventions

Adopted the Research Logbooks conventions from `agent-skills` in the repository instructions and made both logbooks discoverable.

**Deliverables**. [Maintenance rules](../AGENTS.md#research-documentation), [README links](../README.md#research-logbooks), and [experiment logbook](experiment_logbook.md).

**Validation**. Checked local documentation links, stable anchors, entry IDs, and table-of-contents coverage.

<a id="a004"></a>

## A004 — 2026-12-09 23:42:31 -06:00 — Train joint-pose diffusion BC with DPPO backbones

Implemented joint-pose diffusion BC, tested both requested DPPO backbones on converted EgoStand data, and queued longer comparisons.

**Scope**. Predict eight right-Allegro target poses from four past observations at 10 Hz. Historical kinematic reference targets serve as optional previous-action proxies. The separate task adapter is reserved for later supervised conditioning. PPO and environment integration are follow-up work.

**Work and decisions**. The denoisers use the local DPPO state `Unet1D` and default `DiffusionMLP`, revision `b97707ba7ea689bd6d29cd14af12602c038c05b4`. Both use a 20-step cosine schedule, EMA, and the same source-episode split. Optional inputs add features to the existing backbone state vector. The initial frozen snapshot has 6,514 train windows from 12 recordings and 869 held-out windows from two recordings.

**Deliverables**. Training and inference commands (`research/diffusion_bc/README.md`), denoiser and conditioning adapters (`research/diffusion_bc/policy.py`), training driver (`research/diffusion_bc/train.py`), and overnight wrapper (`research/diffusion_bc/overnight.slurm`). Checkpoints and metrics are under `diffusion-bc/` in the external dataset directory.

**Validation**. Slurm smoke array `145970` completed forward/backward passes, EMA evaluation and checkpoint writes for both models. A separate 100-step check produced held-out sampled MAE of 0.615 rad for U-Net and 0.625 rad for MLP with previous-target inputs, against 0.176 rad for the hold-last baseline. The small comparison is an implementation test. Checkpoint inference returned bounded eight-step predictions, and the freshly attached task encoder preserved fixed-seed output.

**Jobs**. Snapshot training array `145971` runs 5,000 steps per backbone on two CPUs and 4 GiB RAM per job. Report job `145975` writes the model comparison when the array ends. After retarget coverage audit `145941`, job `145972` freezes the full audited manifest. Full-data training array `145973` runs 10,000 steps per backbone with report job `145976`. All job IDs and logs live in the run directory.

<a id="a003"></a>

## A003 — 2026-12-09 23:23:07 -06:00 — Launch full EgoStand retargeting

Submitted the approved full EgoStand run for all 408 recordings and both hands with the validated pilot configuration.

**Work and decisions**. Slurm smoke job `145939` processes a 156-frame recording on both hands with the production environment. After it succeeds, array `145940` runs 48 UUID-based CPU shards, at most 16 concurrently, with two CPUs, 4 GiB RAM and seven hours per task. Each worker retries once through the existing caches after a processing failure. Audit job `145941` runs after the array and compares saved trajectories and validation logs against every expected valid source-hand segment. It writes coverage and quality rejection totals to `audit.json`.

**Deliverables**. Slurm wrapper (`research/egosuite_allegro/full_run.slurm`) and coverage audit (`research/egosuite_allegro/audit_run.py`). The run uses the dataset root's `full-retarget/` directory. It holds hashes of the submitted code, the Slurm job IDs, per-shard logs and outputs. The per-shard output names follow the workflow documentation (`research/egosuite_allegro/README.md`).

**Validation**. Submission validated against the existing 408 source quality sidecars. The first smoke job, `145934`, failed because compute nodes used a different system Python. The first array was cancelled by its dependency and its audit was cancelled. The replacement jobs point to a shared Python 3.12.10 runtime and the pilot’s pinned dependencies. The replacement smoke completed both 156-frame sequences on slurm-node-011 with no frame rejections. Mean Allegro landmark errors were 6.94 mm for the right hand and 6.82 mm for the left hand. A balanced throughput estimate is roughly six to nine hours of processing once array tasks are running, plus queue time. Archive the audit result with the run before use.

<a id="a002"></a>

## A002 — 2026-12-09 17:23:40 -06:00 — Fit and validate the first Allegro trajectories

Loaded both supplied MANO 1.2 assets and ran the native EgoStand-to-Allegro workflow on right-hand and mirrored left-hand pilot sequences.

**Scope**. Fit MANO ourselves from native 3D positions, retarget with the pinned ManipTrans right Allegro URDF, and inspect cached synchronized three-panel renders. The checkout holds the research code. The private MANO archive is excluded locally from Git, and model files and outputs are on the dataset volume.

**Work and decisions**. Initialized MANO root rotation with a proper rigid palm alignment, fitted one shape per processed continuous segment, and reused the shape across pose batches. Fixed per-finger calibration maps corresponding bone lengths and finger bases for the Allegro objective. The first right-hand parcel pass had 32.0 mm mean robot landmark error with uniform scaling. The revised fit reached 9.5 mm. A configurable kinematic speed cap at 9 rad/s lowered the kettle clip's largest single-step jump from 0.94 to 0.30 rad at 30 Hz, with mean error increasing by 0.02 mm. The saved robot meshes, link landmarks, and residuals use the final joint angles. Source positions are in meters and timestamps are episode-relative seconds. [Lightwheel format specification](https://docs.lightwheel.net/egocentric_data/v1.0.0/lerobot_data/format_specification)

**Deliverables**. Reproduction commands and output schema (`research/egosuite_allegro/README.md`), fit and retarget CLI (`research/egosuite_allegro/pipeline.py`), validation and contiguous windows (`research/egosuite_allegro/validate.py`), viewer and video export (`research/egosuite_allegro/view.py`), and resumable shard processing (`research/egosuite_allegro/process_shard.py`). Cached fits, trajectories, JSON metrics, viewers, and render exports are in the local dataset's `pilot/` directory.

**Validation**. Three 72-frame clips passed the per-frame mean thresholds of 15 mm for MANO and 20 mm for Allegro.

| Clip | MANO mean | Allegro mean | Thumb tip mean | Ring tip mean |
| --- | ---: | ---: | ---: | ---: |
| Parcel label, right | 1.73 mm | 9.46 mm | 0.56 mm | 1.01 mm |
| Seal sticker, mirrored left | 1.30 mm | 9.36 mm | 0.50 mm | 0.50 mm |
| Pour water from kettle, right | 1.33 mm | 7.26 mm | 4.36 mm | 1.50 mm |

The full kettle episode also ran through the shard command with both hands, 328 frames each. The independent NumPy/SciPy FK agreed with the saved fitted landmarks within 0.1 micrometers. A Chromium smoke test exercised frame stepping, playback, the global view, camera presets, and seeking from the error plot. Render inspection showed larger differences around the thumb base and intermediate finger joints than at the fingertips. The ring finger maps to Allegro's fourth chain, and the little finger is visible as an unmapped guide.

**Unresolved work**. The full 408-recording run is pending pilot review. The measured CPU run suggests roughly 90 single-worker wall-clock hours for both hands across the full subset, excluding visualization. The three pilot tasks do not establish quality across all scenes and hand configurations.

<a id="a001"></a>

## A001 — 2026-12-09 17:01:10 -06:00 — Start the EgoSuite-to-Allegro workflow

Implemented and checked the input inspection stage for fitting MANO to native EgoStand poses and retargeting them to a right Allegro hand.

**Scope**. Use native Lightwheel annotations, preserve timestamps and gaps, and keep research code in this checkout at the user's direction. Pose data and inspection outputs live on the dataset volume.

**Work and decisions**. The future compatibility reference is ManipTrans commit `a3d08cfe3c3a5868a7f057533bcaf759c5af4705`, using `maniptrans_envs/assets/allegro_hand/allegro_hand_right.urdf`. The URDF SHA-256 is `5aeef43f918981d97c335f9b3f7f56e3898056611a6afa82fc271a6d9ab9a990`. Preserve URDF joint order and use explicit names when adapting to downstream layouts. For later fitting, map the human ring finger to the fourth Allegro chain and omit the duplicate little-finger target. The SMPL-X implementation candidate is pinned at `1265df7ba545e8b00f72e7c557c766e15c71632f`. [ManipTrans](https://github.com/ManipTrans/ManipTrans/tree/a3d08cfe3c3a5868a7f057533bcaf759c5af4705) · [SMPL-X](https://github.com/vchoutas/smplx/tree/1265df7ba545e8b00f72e7c557c766e15c71632f)

**Deliverables**. Input inspector (`research/egosuite_allegro/inspect_inputs.py`). It checks landmark order, the quaternion convention, joint limits, native bad-frame annotations, and timestamp continuity. The geometric palm transform maps palm coordinates to world coordinates. Left-hand canonicalization applies a separate local Z reflection, with the inverse using the same reflection.

**Validation**. Checked two recordings from EgoDemo revision `407b960db2fe1c91b75854848d49c5cf920f68b9`. Adjust Seal Sticker has 951 valid frames per hand. Affix Label to Courier Parcel has 2,517 valid right-hand frames and 2,502 valid left-hand frames. The native occlusion annotations split the left-hand recording into half-open intervals `[0, 1943)` and `[1958, 2517)`. Real landmark round trips had maximum absolute error below `6e-8` in source units. Synthetic checks passed for global rigid-motion invariance, mirrored-landmark equivalence, transform determinants, and segmentation across invalid rows and timestamp gaps.

```sh
dataset=/path/to/egostand/extract
recording=27cdb87c-fcae-4457-ae90-8da27e9d6fc1
python research/egosuite_allegro/inspect_inputs.py \
  --dataset "$dataset" --recording "$recording" \
  --quality "$dataset/pilot_quality/$recording.json" \
  --maniptrans ../ManipTrans
```

**Unresolved work**. Real MANO fitting requires the licensed `MANO_RIGHT.pkl` and `MANO_LEFT.pkl` assets. Native distance units and quaternion frame semantics still need verification. Geometric retargeting, visual validation, and trajectory export are pending. [Official MANO download and license](https://mano.is.tue.mpg.de/)
