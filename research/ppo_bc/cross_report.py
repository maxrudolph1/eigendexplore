"""Audit complete cross-hand scores and write paired rollout comparisons."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import mean

from cross_study import BUDGETS, SEEDS, check, tasks


def read(path):
    return json.loads(path.read_text())


def write(root, name, rows):
    if not rows:
        return
    tmp = root / (name + ".tmp")
    with tmp.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(root / (name + ".csv"))


def report(root, final):
    root.mkdir(parents=True, exist_ok=True)
    per_seed, totals, mapping_stats = [], [], []
    references = {}
    wuji = Path(os.environ["WUJI20"])

    def collect(hand, method, n, updates, run, source="", variant="", low="", high=""):
        if not all((run / f"full-{seed}.json").is_file() for seed in SEEDS):
            if final:
                raise RuntimeError(run)
            return
        teacher = method == "teacher"
        if not teacher:
            config = read(run / "config.json")
            assert config["steps"] == updates and config["seed"] == 101 and config["samples"] == n
            assert config["ppo_training"] == read(Path(hand, "data/valid.json"))["ppo_training"]
        key = dict(source=source, target=hand, method=method, mapping=variant,
                   pre_min=low, fine_max=high, samples=n, target_updates=updates)
        for seed in SEEDS:
            data = read(run / f"full-{seed}.json")
            assert data["hand"] == hand and data["seed"] == seed and data["num_envs"] == 1024
            assert data["episode"] == "after_startup" and data["cap"] == 26000
            assert data["ppo_training"] == read(Path(hand, "data/valid.json"))["ppo_training"]
            m = data["metrics"]
            assert m["capped_fraction"] == 0 and all(math.isfinite(v) for v in m.values())
            poses = round(m["goals_per_episode"] * 1024)
            assert math.isclose(poses * 250, m["episode_cumulative/reach_goal_rew"] * 1024)
            per_seed.append(dict(**key, seed=seed, poses=poses, mean_return=m["mean_episodic_return"],
                                 success_rate=m["success_rate"], mean_length=m["mean_episode_length"]))
        block = per_seed[-3:]
        count = sum(r["poses"] for r in block)
        totals.append(dict(**key, poses=count, poses_per_episode=count/3072,
                           mean_return=mean(r["mean_return"] for r in block),
                           success_rate=mean(r["success_rate"] for r in block),
                           heldout_mae="" if teacher else read(run / "validation.json")["mae"]))
        if not source:
            references[hand, method, n, updates] = count

    for hand in ("allegro", "sharpa", "wuji"):
        if Path(hand, "data/valid.json").exists():
            collect(hand, "teacher", 0, 0, (wuji if hand == "wuji" else Path(hand)) / "teacher")
    for steps, path in ((20000, wuji), (40000, Path(os.environ["WUJI40"]))):
        for method, depth in (("diffusion", 4), ("gaussian", 0)):
            for n in BUDGETS + ((5000000, 10000000) if steps == 20000 else ()):
                collect("wuji", method, n, steps, path / method / str(n) / f"lstm-d{depth}")
    for task in tasks():
        if not (task.base / "complete").is_file():
            if final:
                raise RuntimeError(task.tag)
            continue
        if final:
            check(task)
        if task.method == "pre":
            if task.low == 0:
                manifest = read(task.dataset / "data/manifest.json")
                assert sum(r["usable"] for r in manifest["training"]) == 10000000
                row = dict(source=task.source, target=task.target, mapping=task.mapping,
                           supervised_joints=sum(manifest["action_mask"]), samples=manifest["usable"])
                for k in ("state_gap_mae_mm", "command_gap_mae_mm"):
                    row[k] = sum(r["usable"] * r[k] for r in manifest["training"]) / 10000000
                    row["valid_" + k] = manifest["validation"][k]
                mapping_stats.append(row)
            continue
        collect(task.target, task.method, task.samples, task.steps, task.run, task.source,
                task.mapping, task.low/4 if task.source else "", task.high/4 if task.source else "")
    for r in totals:
        for method in ("diffusion", "gaussian"):
            for steps in (20000, 40000):
                ref = references.get((r["target"], method, r["samples"], steps))
                r[f"vs_{method}_{steps}"] = r["poses"] - ref if r["source"] and ref is not None else ""
    selected = [r for r in totals if r["pre_min"] == r["fine_max"] == .25]
    if final:
        assert len(totals) == 575 and len(selected) == 50 and len(mapping_stats) == 10
    write(root, "comparison", totals)
    write(root, "per-seed", per_seed)
    write(root, "ambient", selected)
    write(root, "mappings", mapping_stats)
    print(len(selected), "of 50 quarter splits,", sum(bool(r["source"]) for r in totals), "of 500 transfers")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("--final", action="store_true")
    args = p.parse_args()
    output = args.report.resolve()
    os.chdir(os.environ["OUT"])
    report(output, args.final)
