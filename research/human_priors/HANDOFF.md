# Run Allegro PPO on another server

Reuse the [private human priors](https://huggingface.co/maxrudolph/allegro-human-priors).
The four files include the selected 88k U-Net EMA and paired PCA factors.
Skip human-data preparation and diffusion pretraining. PPO starts from scratch.

1. From the checkout, follow [Moving to another server](README.md#moving-to-another-server).
   Set `STUDY` to a fresh absolute directory and `INSTALLATION` to the local DeXtreme installation JSON.
2. Use an account with read access via `HF_TOKEN` or `uvx --from huggingface_hub hf auth login`.
   Download this exact revision with uv.

```bash
uvx --from huggingface_hub hf download maxrudolph/allegro-human-priors \
  ema.pt paired.npz validation.json fit.json \
  --revision 944965b0381d8da86f47a8eb78314f329d30c8c8 \
  --local-dir "${STUDY:?set STUDY first}"
```

3. For an E021 replication, set the [original stop and decay horizon](README.md#reproduce-the-e021-training-protocol)
   before regenerating both [training templates](README.md#training) locally.
   For the 2B study, regenerate the templates with the defaults.
   Use the [smoke tests and gates](README.md#running-and-tracking) before a sweep.
   Check which seeds are already running elsewhere to avoid duplicate work.

## Paired Allegro comparison

**December 30, 2026.** LS6 array `3726313` covers seeds 126–133 in the
[eight-seed replication](../../docs/experiments/human-priors/replication/README.md).
Check `squeue -j 3726313` and the [latest handoff](../../docs/agent_logbook.md#a096)
before assigning work. Keep the [seed 101 diagnostic](../../docs/experiments/human-priors/diagnostics/README.md)
separate from this cohort. The array uses fresh starts and the frozen prior
export. It does not require the original A40 run archives.

Check the [December 29 job status](../../docs/agent_logbook.md#a095) and the
original queue before assigning work to another server. The [paired study](../../docs/experiments/human-priors/decay/README.md)
stops both DP and IID at 10,000 updates and varies `--schedule-updates` between
20,360 and 40,691. Each seed, arm and horizon needs its own output directory.

The archived trials used DPPO `fb6c91f`. To match that revision in a fresh
checkout, run `git -C research/dppo switch --detach fb6c91f` after initializing
the submodule. The study scripts also read the private E021 and E022 archives
for validation and scoring. The four downloaded prior files support fresh
training. The [earlier comparison](../../docs/experiments/human-priors/allegro-comparison.md#reproduction)
can be replotted from the CSVs in this repository alone.
