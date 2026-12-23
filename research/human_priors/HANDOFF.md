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

3. Regenerate both [training templates](README.md#training) locally.
   Use the [smoke tests and gates](README.md#running-and-tracking) before a sweep.
   Check which seeds are already running elsewhere to avoid duplicate work.
