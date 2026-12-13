"""Follow immutable snapshots, score one at a time and publish matched W&B curves."""
import csv
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

from score_1b import CONTROLS
from horizon import clock, group_name

FINAL = 1000734720


def checkpoints(root):
    for p in (root / "evaluation/snapshots").glob("*.pt"):
        name, iteration, _ = p.name.split(".")
        yield int(iteration) * clock(root / name)[2], name, p
    for name in CONTROLS:
        for p in (root / name).glob("*/nn/last_*_ep_*_rew_*.pth"):
            epoch = int(re.search(r"_ep_(\d+)_rew_", p.name)[1])
            legacy = not (root / name / "performance.jsonl").exists()
            if epoch == 20360 or epoch % 2000 == 0 or (legacy and epoch in (500, 1000)):
                if time.time() - p.stat().st_mtime > 30:
                    yield epoch * 49152, name, p


def publish(root, path):
    import wandb
    value = json.loads(path.read_text())
    name = value["condition"]
    metrics = value["metrics"]
    steps = metrics["environment_steps"]
    group = group_name(root)
    train_id = f"{group}-{name}-101"
    config = dict(condition=name, training_run=train_id, train_seed=101, evaluation_seed=value["seed"],
                  episodes=value["num_envs"], cap_ticks=value["cap"], task="AllegroHandDextremeADR",
                  algorithm="ppo" if name in CONTROLS else "dppo",
                  inference="mean" if name in CONTROLS else "seeded_ddpm")
    if name not in CONTROLS:
        _, bc, _ = clock(root / name)
        config.update(architecture=bc["architecture"], ft_denoising_steps=bc["ft_denoising_steps"],
                      act_steps=bc["act_steps"], ticks_per_target=bc["ticks_per_target"],
                      initialization=bc.get("initialization", "egostand"),
                      pretrain_hz=None if bc.get("initialization") == "scratch" else bc["hz"],
                      target_hz=30 / bc["ticks_per_target"],
                      prediction_horizon=bc["horizon"],
                      replan_hz=30 / (bc["act_steps"] * bc["ticks_per_target"]))
    with wandb.init(project="dppo", id=train_id + "-eval", group=group + "-eval",
                    name="eval-" + name, job_type="evaluation", config=config, resume="allow",
                    dir=str(path.parent), settings=wandb.Settings(disable_git=True, save_code=False,
                    console="off", x_disable_stats=True), mode="online") as run:
        run.define_metric("environment_steps")
        run.define_metric("eval/*", step_metric="environment_steps")
        if run.step <= steps:
            run.log({"environment_steps": steps, **{"eval/" + k: v for k, v in metrics.items()
                                                    if k != "environment_steps"}}, step=steps)
        url = run.url
    path.with_suffix(".url").write_text(url + "\n")


def table(folder):
    rows = []
    for path in folder.glob("*.json"):
        data = json.loads(path.read_text())
        rows.append(dict(condition=data["condition"], **data["metrics"]))
    if rows:
        rows.sort(key=lambda r: (r["environment_steps"], r["condition"]))
        target = folder.parent / "comparison.csv"
        with target.with_suffix(".tmp").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        target.with_suffix(".tmp").replace(target)


def main(root):
    dest = root / "evaluation/results"
    dest.mkdir(parents=True, exist_ok=True)
    lock = (dest / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while True:
        failed = set()
        finished = set()
        for steps, name, checkpoint in sorted(checkpoints(root)):
            if name in failed:
                continue
            path = dest / f"{name}.{steps}.json"
            try:
                if not path.exists():
                    print("Scoring", name, steps, flush=True)
                    with path.with_suffix(".log").open("w") as log:
                        subprocess.run(["bash", str(Path(__file__).with_name("score.sh")),
                                        "--run", str(root / name), "--checkpoint", str(checkpoint),
                                        "--steps", str(steps), "--output", str(path)],
                                       stdout=log, stderr=subprocess.STDOUT, timeout=600, check=True)
                if not path.with_suffix(".url").exists():
                    table(dest)
                    publish(root, path)
                last = FINAL
                if name not in CONTROLS:
                    cfg, _, update = clock(root / name)
                    last = cfg["iterations"] * update
                if steps == last:
                    finished.add(name)
            except Exception:
                traceback.print_exc()
                failed.add(name)
        if len(finished) == int(os.environ.get("EVAL_CONDITIONS", 12)):
            return
        time.sleep(30)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
