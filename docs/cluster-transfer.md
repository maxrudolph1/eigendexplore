# Moving the DeXtreme and diffusion BC studies

## Check out the code

```bash
git clone --recurse-submodules git@github.com:maxrudolph1/eigendexplore.git
cd eigendexplore
export AB_SOURCE="$PWD"
git submodule status research/dppo
```

For an existing checkout, pull the parent branch and run `git submodule update --init --recursive research/dppo`. The two repositories require read access. Review [licenses and access requirements](../third_party/README.md) for the destination. Use private storage and authenticate to providers on the new cluster. Keep W&B and Hugging Face credentials outside Git.

## Restore private research files

The Git checkout contains no trained policies or episode archives. The December 12 handoff contains two independent archives. Copy the ones you need and `SHA256SUMS` over an authorized private channel. For each archive, verify its checksum before extraction. Set `TRANSFER` to its absolute destination directory and `STUDY` to a fresh private directory. For both archives together, run the following from the repository root.

```bash
umask 077
mkdir -p "$STUDY"
(cd "$TRANSFER" && sha256sum -c SHA256SUMS)
tar -xf "$TRANSFER/rl.tar" -C "$STUDY"
tar -xf "$TRANSFER/retarget-6hz.tar" -C "$STUDY"
```

| Input | Contents and restart behavior |
| --- | --- |
| `rl/baseline/` | Synchronized job 148497, iteration 50. The full checkpoint has actor, critic, optimizer, transform and iteration. `actor.pt` contains only the actor weights for a fresh run. Old paths in `config.json` are provenance. |
| `rl/{unet,dppo_mlp}/best.pt` | Original 10 Hz BC models for the eight fine-tuning tasks. Each task starts from the EMA weights. |
| `rl/{eval-bundle,train-bundle}/` | Joint-absolute TorchScript inputs for 3 and 65,536 environments per GPU. Export a matching bundle for any other count. |
| `retarget-6hz/` | Split, input audit, 1,960 landmark and keypoint archives each, and 1,326 completed joint archives. The included study driver skips finished joints. |

The source jobs run independently of these snapshots. Coordinate the cutover before starting duplicate jobs. Choose new output directories and logging IDs. The snapshot does not include logins, a simulator installation, MANO model files or raw source recordings.

## Verify the new GPU host

Follow the [core setup](../README.md#run-the-benchmarks) and the [DeXtreme installation and smoke run](dextreme.md) on the destination. Rebuild the host and native extensions there. Installation records contain absolute paths. Use the destination's `AB_WORK` and `AB_PY` from those instructions. Run on an allocated GPU with the [DPPO dependencies](../research/dppo/docs/dexterous-dppo.md).

```bash
"$AB_PY" -m pip install einops==0.8.0
export PYTHONPATH="$AB_SOURCE/research/dppo"
export PATH="$(dirname "$AB_PY"):$PATH"
export LD_LIBRARY_PATH="$(dirname "$(dirname "$AB_PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$AB_SOURCE/research/dppo"
common=(--task dextreme --basis joint --installation "$AB_WORK/dextreme/installation.json")
"$AB_PY" -m script.train_dexterous "${common[@]}" --bundle "$STUDY/rl/eval-bundle" \
  --actor-weights "$STUDY/rl/baseline/actor.pt" --iterations 2 --rollout-steps 2 \
  --output "$STUDY/smoke"
```

Check that the run writes two rows of metrics and a checkpoint. Use a real host to check baseline weights because the synthetic environment has a different observation size.

## Launch on more GPUs

Run one launcher per job on one allocated node. Set `CUDA_VISIBLE_DEVICES` through the scheduler and `GPUS` to the number of allocated GPUs on that node. Test the intended environment count first. The 65,536 setting was tested on 48 GB A40s. GPU memory, host RAM and software compatibility may differ. The [sizing guide](../research/dppo/docs/dexterous-dppo.md#size-a-dextreme-run) covers smaller bundles.

```bash
"$AB_PY" -m torch.distributed.run --standalone --nproc_per_node="$GPUS" \
  -m script.train_dexterous "${common[@]}" --bundle "$STUDY/rl/train-bundle" \
  --actor-weights "$STUDY/rl/baseline/actor.pt" --seed 101 --rollout-steps 16 \
  --iterations 2 --checkpoint-every 1 --output "$STUDY/baseline-warm"
```

This is a two-iteration warm start. It resets the critic, optimizer, random streams, step counter and simulator. The trainer has no full-state resume flag. Check for matching actor and critic weights on every rank after the first update. Adding GPUs increases the global minibatch and transitions per iteration. Multi-node training has not been validated.

For the BC sweep, assign one GPU per task. Set `ARCH` to `unet` or `dppo_mlp` and `FT` to 5, 10, 15 or 20. Use the same shell setup as the smoke run.

```bash
"$AB_PY" -m script.train_dexterous "${common[@]}" --bundle "$STUDY/rl/train-bundle" \
  --bc-source "$AB_SOURCE/research/diffusion_bc" --bc-checkpoint "$STUDY/rl/$ARCH/best.pt" \
  --ft-denoising-steps "$FT" --seed 101 --rollout-steps 8 --checkpoint-every 1 \
  --no-iteration-limit --time-limit-seconds 86400 --output "$STUDY/$ARCH-ft$FT"
```

## Continue the 6 Hz study

Use a separate Python 3.12 environment with CUDA PyTorch, the [retargeting dependencies](retargeting.md#install), `einops==0.8.1` and Matplotlib. Start a fresh shell to avoid the Isaac Gym environment. Set `AB_SOURCE` and `STUDY` as above. The completed keypoints let the driver skip MANO fitting entirely.

```bash
cd "$AB_SOURCE"
export R="$STUDY/retarget-6hz"
python "$R/retarget_all.py"
python research/diffusion_bc/pca.py "$R/split.json" "$R/basis"
for arch in dppo_mlp unet; do
  python research/diffusion_bc/train.py --manifest "$R/split.json" --output "$R/$arch" \
    --architecture "$arch" --device cuda --steps 10000 --batch 64 --eval-every 500 --eval-count 256
done
python research/diffusion_bc/report.py "$R"
```

Run only one writer against this output tree. The 6 Hz models have a separate cadence from the 10 Hz RL adapter. Keep the [BC configuration and source revision](../research/diffusion_bc/README.md#run-training) fixed when resuming an existing BC training directory.
