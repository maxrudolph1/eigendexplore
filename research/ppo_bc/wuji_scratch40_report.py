"""Audit Wuji 40k scratch rollouts and compare them with 20k and Ambient runs."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

BUDGETS = (25000, 50000, 100000, 500000, 1000000)
SEEDS = (303, 404, 505)


def read(path):
    return json.loads(path.read_text())


def save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def last_update(run, updates):
    row = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])
    assert row["update"] == updates and math.isfinite(row["loss"])
    return row


def collect(args):
    scores, totals = [], []
    for n in BUDGETS:
        ref = args.scratch20 / "diffusion" / str(n) / "lstm-d4"
        intervals = (ref / "intervals.pt").read_bytes()
        protocol = read(ref / "config.json")["ppo_training"]
        for method, depth in (("diffusion", 4), ("gaussian", 0), ("palm", 4), ("joint", 4)):
            ambient = method in ("palm", "joint")
            suffix = Path(method, str(n), f"lstm-d{depth}")
            if ambient:
                runs = [(args.transfer / method / "p1-f1" / str(n) / "lstm-d4", 20000)]
            else:
                runs = [(args.scratch20 / suffix, 20000), (args.scratch40 / suffix, 40000)]
            for run, steps in runs:
                cfg = read(run / "config.json")
                assert cfg["steps"] == steps and cfg["seed"] == 101 and cfg["samples"] == n
                assert cfg["ppo_training"] == protocol and cfg["denoise"] == depth
                assert (run / "intervals.pt").read_bytes() == intervals
                pre_seconds = 0.
                if ambient:
                    source = args.transfer / method / "pre-1"
                    assert cfg["source"] == read(source / "config.json")
                    assert (cfg["source"]["low"], cfg["source"]["high"], cfg["low"], cfg["high"]) == (1, 4, 0, 1)
                    assert cfg["source"]["steps"] == 20000 and cfg["source"]["samples"] == 10000000
                    pre_seconds = last_update(source, 20000)["seconds"]
                elif steps == 40000:
                    original = read(args.scratch20 / suffix / "config.json")
                    assert cfg == dict(original, steps=40000)
                    assert (run.parent / "complete").exists()
                train = last_update(run, steps)
                key = dict(samples=n, method=method, source_updates=20000 if ambient else 0, target_updates=steps)
                for seed in SEEDS:
                    record = read(run / f"full-{seed}.json")
                    assert record["seed"] == seed and record["num_envs"] == 1024
                    assert record["ppo_training"] == protocol and record["episode"] == "after_startup"
                    assert record["cap"] == 26000 and Path(record["checkpoint"]).samefile(run / "checkpoint.pt")
                    m = record["metrics"]
                    assert m["capped_fraction"] == 0 and all(math.isfinite(v) for v in m.values())
                    poses = round(m["goals_per_episode"] * 1024)
                    assert math.isclose(poses * 250, m["episode_cumulative/reach_goal_rew"] * 1024)
                    scores.append(dict(**key, seed=seed, poses=poses, mean_return=m["mean_episodic_return"],
                                       success_rate=m["success_rate"], mean_length=m["mean_episode_length"]))
                batch = scores[-len(SEEDS):]
                count = sum(row["poses"] for row in batch)
                totals.append(dict(**key, poses=count, poses_per_episode=count / 3072,
                                   mean_return=mean(row["mean_return"] for row in batch),
                                   success_rate=mean(row["success_rate"] for row in batch),
                                   mae=read(run / "validation.json")["mae"],
                                   target_examples=train["examples"], target_seconds=train["seconds"],
                                   source_seconds=pre_seconds))
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "comparison.csv", totals)
    save(args.out / "per-seed.csv", scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scratch20", "scratch40", "transfer", "out"):
        parser.add_argument(name, type=Path)
    collect(parser.parse_args())
