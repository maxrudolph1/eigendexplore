"""Publish live or saved recurrent DPPO metrics under the same stable W&B run ID."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time


def open_run(folder, cfg):
    if os.getenv("CROSS_WANDB_LIB"):
        sys.path.append(os.environ["CROSS_WANDB_LIB"])
    import wandb

    group = os.environ["CROSS_WANDB_GROUP"]
    config = {k: v for k, v in cfg.items() if k not in ("init", "ppo_training", "checkpoint")}
    init = cfg.get("init") or {}
    config.update(bc_samples=init.get("samples", 0), bc_updates=init.get("steps", 0),
                  pre_low=init.get("source", init).get("low"), algorithm="DPPO")
    run = wandb.init(
        project=os.environ["WANDB_PROJECT"], entity=os.environ["WANDB_ENTITY"],
        group=group, id=group + "-" + folder.name, name=folder.name, job_type="cross-rl",
        dir=str(folder), config=config, resume="allow", mode="online",
        settings=wandb.Settings(disable_git=True, save_code=False, console="off",
                                x_disable_stats=True, init_timeout=90))
    run.define_metric("frames")
    run.define_metric("train/*", step_metric="frames")
    if run.url:
        (folder / "wandb-url.txt").write_text(run.url + "\n")
    return run


def log_row(run, row):
    if row["update"] >= run.step:
        metrics = {"train/" + k: v for k, v in row.items() if k not in ("frames", "update")}
        run.log(dict(metrics, frames=row["frames"], update=row["update"]), step=row["update"], commit=True)


def evaluate(folder, run, cfg):
    metrics = {}
    for seed in (303, 404, 505):
        data = json.loads((folder / f"full-{seed}.json").read_text())
        assert data["seed"] == seed and data["hand"] == cfg["hand"] and data["num_envs"] == 1024
        m = data["metrics"]
        assert not m["capped_fraction"] and all(math.isfinite(x) for x in m.values())
        metrics[f"eval/poses_{seed}"] = round(1024 * m["goals_per_episode"])
        for k in ("mean_episodic_return", "success_rate", "mean_episode_length", "goals_per_episode"):
            metrics["eval/" + k] = metrics.get("eval/" + k, 0) + m[k] / 3
    metrics["eval/poses"] = round(3072 * metrics["eval/goals_per_episode"])
    metrics["eval/episodes"] = 3072
    if run.step <= cfg["steps"] + 1:
        run.log(metrics, step=cfg["steps"] + 1, commit=True)


def publish(folder):
    cfg = json.loads((folder / "config.json").read_text())
    with open_run(folder, cfg) as run:
        path = folder / "metrics.jsonl"
        last = 0
        while True:
            for line in path.read_text().splitlines():
                if line.endswith("}"):
                    row = json.loads(line)
                    if row["update"] > last:
                        log_row(run, row)
                        last = row["update"]
            if last == cfg["steps"] and (folder / "full-505.json").is_file():
                evaluate(folder, run, cfg)
                break
            if time.time() - path.stat().st_mtime > (10800 if last == cfg["steps"] else 900):
                raise RuntimeError("No new local results")
            time.sleep(10)
    (folder / "wandb-finished").touch()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    publish(p.parse_args().folder.resolve())
