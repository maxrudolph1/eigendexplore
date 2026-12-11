"""Upload the recorded training metrics from a completed or partial run."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import wandb


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--project", default="eigendexplore-diffusion-bc")
    p.add_argument("--entity")
    args = p.parse_args()
    checkpoint = torch.load(args.run / "last.pt", map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    rows = [json.loads(line) for line in (args.run / "metrics.jsonl").read_text().splitlines()]
    if not rows or rows[-1]["step"] != checkpoint["step"]:
        raise ValueError("Metric history does not match the last checkpoint")
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    architecture = config["architecture"]
    with wandb.init(
        project=args.project, entity=args.entity, id=f"egostand-{architecture}-{digest}",
        name=f"EgoStand full · {architecture}", resume="allow", dir=str(args.run),
        config={**config, "metric_capture": "backfill_from_training_checkpoints"},
        settings=wandb.Settings(console="off", disable_git=True, save_code=False, x_disable_stats=True),
    ) as run:
        run.define_metric("train/step")
        for prefix in ("train/noise_mse", "val/*"):
            run.define_metric(prefix, step_metric="train/step")
        start = int(run.summary.get("logged_through_step", 0))
        for row in rows:
            if row["step"] <= start:
                continue
            values = {"train/step": row["step"], "train/noise_mse": row["train_noise_mse"],
                      "train/grad_norm": row["last_grad_norm"],
                      "val/hold_last_mae_rad": row["hold_last_mae_rad"]}
            for mode in ("state", "state_previous"):
                values.update({f"val/{mode}/{key}": value for key, value in row[mode].items()})
            run.log(values, step=row["step"])
        run.summary["logged_through_step"] = rows[-1]["step"]
        url = run.url
    (args.run / "wandb-run.json").write_text(json.dumps({"url": url, "logged_steps": len(rows)}, indent=2) + "\n")
    print(url)


if __name__ == "__main__":
    main()
