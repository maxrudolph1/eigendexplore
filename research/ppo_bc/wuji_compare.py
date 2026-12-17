"""Compare completed Wuji BC runs on matched full first episodes."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIZES = [25000, 50000, 100000, 500000, 1000000, 5000000, 10000000]
SEEDS = (303, 404, 505)
METRICS = ["mean_episodic_return", "goals_per_episode", "mean_episode_length"]


def read(path):
    return json.loads(path.read_text())


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def episode_metrics(path, seed, protocol, teacher=None):
    result = read(path)
    assert result["hand"] == "wuji" and result["seed"] == seed
    assert result["num_envs"] == 1024 and result["cap"] == 26000
    assert protocol and result["ppo_training"] == protocol and result["episode"] == "after_startup"
    metrics = result["metrics"]
    assert metrics["capped_fraction"] == 0
    if teacher is not None:
        assert Path(result["checkpoint"]).name == teacher
        assert metrics["environment_steps"] == 1000734720
    count = metrics["goals_per_episode"] * result["num_envs"]
    assert count >= 0 and count == int(count)
    return dict(seed=seed, completed_poses=int(count), **{k: metrics[k] for k in METRICS})


def aggregate(rows):
    return dict(completed_poses=sum(r["completed_poses"] for r in rows),
                **{k: mean(r[k] for r in rows) for k in METRICS})


def compare(root):
    rows, summaries = [], []
    reference = None
    methods = [("diffusion", 4, "Diffusion (4 steps)", "#125879"),
               ("gaussian", 0, "Gaussian", "#D4681D")]
    for method, depth, _, _ in methods:
        for n in SIZES:
            if not (root / method / str(n) / "complete").exists():
                continue
            run = root / method / str(n) / f"lstm-d{depth}"
            cfg = read(run / "config.json")
            assert cfg["samples"] == n and cfg["denoise"] == depth and cfg["steps"] == 20000
            assert (cfg.get("distribution") == "gaussian") == (method == "gaussian")
            pair = root / "diffusion" / str(n) / "lstm-d4/intervals.pt"
            if method == "gaussian" and pair.exists():
                with ZipFile(pair) as a, ZipFile(run / "intervals.pt") as b:
                    assert a.read("intervals/data/0") == b.read("intervals/data/0")
            common = {k: v for k, v in cfg.items() if k not in ("samples", "segments", "distribution", "loss", "evaluation", "parameters", "denoise")}
            if reference is None:
                reference = common
            assert common == reference
            validation = read(run / "validation.json")
            summary = dict(method=method, samples=n, heldout_mae=validation["mae"], heldout_mse=validation["mse"])
            for seed in SEEDS:
                scores = episode_metrics(run / f"full-{seed}.json", seed, reference["ppo_training"])
                rows.append(dict(method=method, samples=n, **scores))
            summary.update(aggregate(rows[-len(SEEDS):]))
            summaries.append(summary)
    if not summaries:
        raise SystemExit("No completed evaluations")
    baseline = None
    if all((root / "teacher" / f"full-{seed}.json").is_file() for seed in SEEDS):
        teacher = [episode_metrics(root / "teacher" / f"full-{seed}.json", seed,
                                   reference["ppo_training"], reference["teacher"]) for seed in SEEDS]
        baseline = aggregate(teacher)
        write(root / "teacher.csv", teacher + [dict(seed="all", **baseline)])
        for summary in summaries:
            summary["poses_minus_teacher"] = summary["completed_poses"] - baseline["completed_poses"]
    write(root / "per-seed.csv", rows)
    write(root / "comparison.csv", summaries)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    for ax, (key, label) in zip(axes.flat, [
        ("goals_per_episode", "Completed poses per episode"),
        ("mean_episodic_return", "Return per episode"),
        ("completed_poses", "Total completed poses in 3,072 episodes"),
        ("heldout_mae", "Held-out action MAE"),
    ]):
        for method, _, name, color in methods:
            points = [r for r in summaries if r["method"] == method]
            xs = [r["samples"] for r in points]
            if key in METRICS:
                for seed in SEEDS:
                    ys = [r[key] for r in rows if r["seed"] == seed and r["method"] == method]
                    ax.scatter(xs, ys, color=color, s=16, alpha=.45, zorder=3)
            ax.plot(xs, [r[key] for r in points], "o-", color=color, label=name, lw=2)
        if baseline is not None and key in baseline:
            ax.axhline(baseline[key], color="#30343B", lw=1.6, linestyle="--",
                       label=f"PPO teacher ({baseline[key]:.3f})")
        ax.set_xscale("log")
        ax.set_xticks(SIZES)
        ax.set_xticklabels(["25k","50k","100k","500k","1M","5M","10M"])
        ax.minorticks_off()
        ax.set_title(label, loc="left")
        ax.grid(axis="y", alpha=.25)
        for side in ("right", "top"):
            ax.spines[side].set_visible(False)
    fig.suptitle("Wuji recurrent BC by training set size", fontsize=16)
    axes[0,0].legend(frameon=False)
    fig.text(.5, .025, "Unique training pairs (log scale)     |     Small dots show individual simulator seeds.", ha="center")
    fig.tight_layout(rect=(0, .06, 1, .94), pad=1.8)
    fig.savefig(root / "comparison.png", dpi=170)
    print((root / "comparison.csv").read_text())
    if len(summaries) != len(SIZES) * len(methods):
        raise SystemExit("Partial comparison only")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    compare(p.parse_args().root)
