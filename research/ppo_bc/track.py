"""Publish BC optimization and the common DeXtreme evaluation metrics."""

import argparse
import json
import time
from pathlib import Path

import wandb


def publish(folder, stage):
    teacher = stage == "teacher"
    if teacher:
        meta = json.loads((folder.parent / "data" / "valid.json").read_text())
        cfg = {"algorithm": "ppo", "teacher": meta["teacher"], "sha256": meta["sha256"]}
    else:
        cfg = json.loads((folder / "config.json").read_text())
    group = folder.parent.name
    key = f"{group}-{folder.name}"
    settings = wandb.Settings(
        disable_git=True, save_code=False, console="off", x_disable_stats=True
    )
    if stage in ("both", "train"):
        with wandb.init(
            project="dppo",
            group=group,
            id=key,
            name=folder.name,
            dir=str(folder),
            config=cfg,
            settings=settings,
            job_type="ppo-bc",
            resume="allow",
        ) as run:
            (folder / "wandb-url.txt").write_text(run.url + "\n")
            last = int(run.summary.get("update", 0))
            run.define_metric("update")
            run.define_metric("bc/*", step_metric="update")
            while last < cfg["steps"]:
                metrics = folder / "metrics.jsonl"
                if metrics.exists():
                    for line in metrics.read_text().splitlines():
                        if not line.endswith("}"):
                            continue
                        row = json.loads(line)
                        update = row.pop("update")
                        if update > last:
                            run.log(dict(update=update, **{"bc/" + k: v for k, v in row.items()}))
                            last = update
                if last < cfg["steps"]:
                    if (
                        time.time()
                        - (metrics if metrics.exists() else folder / "config.json").stat().st_mtime
                        > 300
                    ):
                        raise RuntimeError("BC training stopped advancing")
                    time.sleep(5)
    if stage == "train":
        return
    for f in sorted(folder.glob("teacher-s*.json" if teacher else "eval-*.json")):
        if f.with_suffix(".url").exists():
            continue
        data = json.loads(f.read_text())
        name = f"{folder.name}-{f.stem}"
        with wandb.init(
            project="dppo",
            group=group + "-eval",
            id=f"{group}-{name}",
            name=name,
            dir=str(folder),
            job_type="ppo-bc-eval",
            settings=settings,
            config=dict(cfg, execute=1 if teacher else data["execute"], eval_seed=data["seed"]),
        ) as run:
            run.log({"eval/" + k: v for k, v in data["metrics"].items()})
            url = run.url
        f.with_suffix(".url").write_text(url + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--stage", choices=("train", "eval", "both", "teacher"), default="both")
    args = p.parse_args()
    publish(args.folder, args.stage)
