"""Collect completed Wuji transfer evaluations and paired scratch differences."""
import csv
import fcntl
import json
import sys
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text())


def save(path, rows):
    if rows:
        tmp = path.with_suffix(".tmp")
        with tmp.open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)


def collect(out, baseline):
    with (baseline / "comparison.csv").open() as f:
        scratch = {(r["method"], int(r["samples"])): int(r["completed_poses"]) for r in csv.DictReader(f)}
    summary, seeds = [], []
    for mapping, penalty in (("palm", 0), ("joint", 12)):
        for flag in sorted((out / mapping).glob("p*-f*/*/complete")):
            run = flag.parent / "lstm-d4"
            cfg = read(run / "config.json")
            n, lo, hi = cfg["samples"], cfg["source"]["low"], cfg["high"]
            pre = out / mapping / f"pre-{lo}"
            assert cfg["source"] == read(pre / "config.json")
            assert cfg["source"]["angle_prior_mm_per_rad"] == penalty
            assert cfg["source"]["samples"] == 10_000_000
            assert cfg["source"]["seed"] == cfg["seed"] == 101
            assert cfg["source"]["high"] == cfg["denoise"] == 4
            assert cfg["low"] == 0
            for stage in (pre, run):
                last = json.loads((stage / "metrics.jsonl").read_text().splitlines()[-1])
                assert last["update"] == 20000 and (stage / "checkpoint.pt").stat().st_size > 0
            assert cfg["steps"] == cfg["source"]["steps"] == 20000
            assert run.parent == out / mapping / f"p{lo}-f{hi}" / str(n)
            key = dict(mapping=mapping, pre_min=lo/4, fine_max=hi/4, samples=n)
            for seed in (303, 404, 505):
                score = read(run / f"full-{seed}.json")
                assert score["seed"] == seed and score["num_envs"] == 1024
                assert score["ppo_training"] == cfg["ppo_training"]
                assert score["episode"] == "after_startup" and score["cap"] == 26000
                assert Path(score["checkpoint"]).parts[-5:] == (run / "checkpoint.pt").parts[-5:]
                m = score["metrics"]
                assert m["capped_fraction"] == 0
                ref = read(baseline / "diffusion" / str(n) / "lstm-d4" / f"full-{seed}.json")
                assert ref["ppo_training"] == score["ppo_training"]
                poses = round(1024 * m["goals_per_episode"])
                seeds.append(dict(**key, seed=seed, poses=poses, avg_return=m["mean_episodic_return"],
                                  mean_length=m["mean_episode_length"], success_rate=m["success_rate"],
                                  delta=poses-round(1024 * ref["metrics"]["goals_per_episode"])))
            total = sum(r["poses"] for r in seeds[-3:])
            assert total - scratch["diffusion", n] == sum(r["delta"] for r in seeds[-3:])
            summary.append(dict(**key, poses=total, poses_per_episode=total/3072,
                                vs_diffusion=total-scratch["diffusion", n],
                                vs_gaussian=total-scratch["gaussian", n],
                                avg_return=mean(r["avg_return"] for r in seeds[-3:]),
                                mae=read(run / "validation.json")["mae"]))
    save(out / "per-seed.csv", seeds)
    save(out / "comparison.csv", summary)
    print(len(summary), "of 100 evaluations complete")


if __name__ == "__main__":
    root, reference = map(Path, sys.argv[1:])
    with (root / "report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        collect(root, reference)
