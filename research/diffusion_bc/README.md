# Joint-pose diffusion behavior cloning

The policy predicts a chunk of 16 right Allegro joint targets in radians from a history of joint poses. It uses the retargeted human hand poses as kinematic reference targets. Historical targets are proxies for previous actions because EgoStand has no robot command stream.

## Build the shared 6 Hz dataset

Run from the repository root with Python 3.12. Install the [upstream retargeting dependencies](../../docs/retargeting.md#install) and obtain the licensed MANO models separately. Set `dataset` to the extracted EgoStand root, `models` to the folder holding both MANO pickle files and `out` to a fresh directory outside the checkout.

The extract contains `egostand_pose_summary.json` with a dataset revision and a recordings list. Each record has `episodes` equal to one and a `path` relative to `egostand_hand_poses/` of the form `task/UUID/file-000.parquet`. Preserve the original LeRobot timestamps, frame indices and world hand positions and rotations. Put the episode's original bad-frame JSON in `quality/UUID.json`. For the original LeRobot or MCAP directory layout, the [upstream converter](../../docs/retargeting.md#egosuite) also supports standalone basis fitting.

```sh
py=python
code=research/diffusion_bc
"$py" scripts/egostand.py "$dataset" "$out"
"$py" scripts/egosuite_mano.py --landmarks "$out/landmarks" --output "$out/keypoints" --mano-model "$models"
"$py" scripts/retarget.py --hand allegro --input "$out/keypoints" --output "$out/joints"
"$py" "$code/pca.py" "$out/split.json" "$out/basis"
```

Use repeated `--episode UUID` arguments on the first command for a subset of at least three episodes. Run the remaining commands unchanged. The upstream MANO and retargeting scripts skip completed episodes on restart. Use a new output root if changing inputs or settings.

The split uses seed 42 and holds out the first rounded 15% of UUIDs sorted by SHA-256 of `seed:UUID`, with a minimum of one. Both hands stay together. The upstream reader samples at 6 Hz and filters bad poses. The landmarks archives retain source timestamps in seconds alongside the 6 Hz ticks. The MANO solver fits shape per episode and side, mirrors left poses and splits at missing ticks. The Allegro recipe maps thumb, index, middle and pinky and runs 4,000 projected Adam steps. Joint archives contain only contiguous trajectories in radians. Keep the whole output tree together for validation.

## PCA baseline

`pca.py` validates the archives against the split, tick sequences and Allegro limits. It runs [the upstream fitter](../../scripts/fit_pca.py) on `joints/train` alone. All training frames contribute equally, including segments too short for a diffusion window. The resulting `manifest.yaml` describes all frames of that training directory. The accompanying `split.json` identifies the source episodes. The full 16-component `pca.safetensors` retains the mean, coefficient bounds and variance spectrum.

`reconstruction.json` reports held-out posture MAE and RMSE in radians at every rank, using orthogonal projection without clipping. Choose the smallest rank explaining 90% of training variance. This measures compression of observed postures. Forecasting uses future poses withheld from the model, so report those errors separately. The paper's weighted EgoSuite basis remains available as a separate packaged reference.

```python
from action_bench import load_eigendexplore

noise = load_eigendexplore("allegro", basis="path/to/output/basis")
```

## Data and model

- The loader takes consecutive 6 Hz poses directly from each segment. Four observed poses end at time `t`, four optional previous targets end at `t-1`, and eight predicted targets span the next 1.33 seconds. Start fresh training runs for these trajectories.
- The input order follows the packaged Allegro recipe and right-hand layout. Physical limits map radians to `[-1, 1]`, with the inverse used during inference.
- The two backbones are DPPO's state-conditioned `Unet1D` with the furniture state pretraining preset and its `DiffusionMLP` with constructor defaults. Both learn epsilon prediction with DPPO's cosine schedule and 20 diffusion steps. Inference uses the EMA weights and clips predicted normalized targets to joint limits.
- The denoiser uses DPPO's `forward(noisy_targets, timestep, cond)` interface. `cond["state"]` is required. An optional previous-action encoder contributes to the existing state feature vector. Random masking during training supports inference with or without that input. An optional, zero-initialized task adapter allows an existing checkpoint to add fixed-width task features for subsequent fine-tuning. The current dataset does not train that adapter.
- Held-out evaluation reports noise MSE, sampled trajectory MAE and RMSE in radians, first predicted step MAE, and a hold-last-pose baseline. Both backbones use the same evaluation windows and sampling seeds. These are offline metrics from kinematic trajectories.

## Run training

In the retargeting environment install `einops==0.8.1` and `matplotlib`. Training, prediction and visualization use the [DPPO submodule](../dppo) by default. Initialize it from the repository root before running these commands. To use a specific external checkout, pass `--dppo PATH`. Checkpoints record the DPPO commit and a hash of the imported model sources.

```sh
git submodule update --init --recursive research/dppo
code=research/diffusion_bc
"$py" -B "$code/train.py" --manifest "$out/split.json" \
  --output "$out/unet" --architecture unet --steps 5000
"$py" -B "$code/train.py" --manifest "$out/split.json" \
  --output "$out/dppo_mlp" --architecture dppo_mlp --steps 5000
"$py" -B "$code/report.py" "$out"
```

Rerun a training command with the same output directory and configuration to resume from `last.pt`. `best.pt` is selected by held-out MAE with previous-target conditioning. `comparison.json` and `validation.png` collect the results from both architectures.

## Sample a checkpoint

Supply an input NPZ with `state [B, 4, 16]`, optional `previous_actions [B, 4, 16]`, and `joint_names` in checkpoint order. Outputs contain `qpos [B, 8, 16]` and `joint_names`.

```sh
"$py" -B "$code/predict.py" --checkpoint "$out/unet/best.pt" \
  --input "$out/context.npz" --output "$out/prediction.npz"
```

For later task conditioning, construct `JointPolicy(checkpoint, task_dim=FEATURES)` and fine-tune the attached denoiser using `cond["task"]` of shape `[B, FEATURES]`. Attaching a fresh task encoder preserves the existing predictions until the encoder is trained. The [DeXtreme fine-tuning guide](../dppo/docs/dexterous-dppo.md) describes the 10 Hz checkpoint adapter. The 6 Hz checkpoints produced here require separate timing support.

## Review a completed comparison

For optional rendering install `matplotlib`, `imageio-ffmpeg`, `pytorch-kinematics` and `trimesh`. Set `urdf` to the [ManipTrans right Allegro visual model](https://github.com/ManipTrans/ManipTrans/blob/a3d08cfe3c3a5868a7f057533bcaf759c5af4705/maniptrans_envs/assets/allegro_hand/allegro_hand_right.urdf) with its meshes. The solver uses the embedded upstream kinematics. Use the same manifest and both `best.pt` checkpoints to render a synchronized Allegro animation at half speed and joint-angle plots for three held-out windows. Window selection uses the 25th, 50th, and 90th percentiles of reference motion within the evaluation sample.

```sh
"$py" -B "$code/visualize_predictions.py" --manifest "$out/split.json" \
  --run "$out" --urdf "$urdf" --output "$out/trajectories"
```

With the W&B SDK installed and authenticated, upload the recorded training-loss and validation history. The importer uses the checkpoint's original optimizer step numbers and is resumable.

```sh
"$py" -B "$code/log_wandb.py" "$out/unet"
"$py" -B "$code/log_wandb.py" "$out/dppo_mlp"
```
