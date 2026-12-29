"""E021. Export nonoverlapping 200-update training windows or replot the saved CSV."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = dict(IID="Independent noise", EigenDExplore="EigenDExplore",
            P="Posture PCA", T="Movement PCA",
            DP="Diffusion posture", DT="Diffusion movement")
SEEDS = range(101, 106)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def export(root):
    data = []
    for arm in ARMS:
        for seed in SEEDS:
            folder = root / "core" / str(seed) / arm
            config = json.loads((folder / "protocol.json").read_text())
            schedule = [x for x in config["command"] if x.startswith("max_iterations=")]
            if ((config["seed"], config["arm"], config["updates"]) != (seed, arm, 10000)
                    or config["identity"]["study"]["hand"] != "allegro"
                    or config["identity"]["num_envs"] != 3072 or config.get("resume")
                    or config["replica_step"] != 88000 or schedule != ["max_iterations=20360"]):
                raise ValueError(f"Expected a fresh E021 trial with the original decay horizon in {folder}")
            assert int((folder / "complete").read_text()) == 10000
            rows = read_rows(folder / "performance.jsonl")
            assert [r["environment_steps"] for r in rows] == list(range(983040, 491520001, 983040))
            times = {r["update"]: r["seconds"] for r in read_rows(folder / "progress.jsonl")}
            for end in range(10, 501, 10):
                batch = [r for r in rows[end-10:end] if r["episodes"]]
                if not batch:
                    raise ValueError(f"Mean poses per episode unavailable at update {end*20} in {folder}")
                weights = [r["episodes"] for r in batch]
                score = np.average([r["goals_per_episode"] for r in batch], weights=weights)
                assert 0 <= score <= 50  # Training uses 50, fixed play uses 30.
                data.append((arm, seed, end*20, sum(weights), score, times[end*20]/3600))
    with (HERE / "training.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["arm", "seed", "update", "episodes", "poses_per_episode", "hours"])
        writer.writerows(data)


def report():
    with (HERE / "training.csv").open() as f:
        rows = list(csv.DictReader(f))
    scores = {}
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True)
    colors = ["#485870", "#7855a5", "#b05820", "#007975", "#1a61ac", "#b03367"]
    for ax, (arm, name), color in zip(axes.flat, ARMS.items(), colors):
        series, hours = [], []
        for seed in SEEDS:
            group = [r for r in rows if r["arm"] == arm and int(r["seed"]) == seed]
            assert [int(r["update"]) for r in group] == list(range(200, 10001, 200))
            series.append([float(r["poses_per_episode"]) for r in group])
            hours.append([float(r["hours"]) for r in group])
        y, h = np.array(series), np.array(hours)
        scores[arm] = y[:, -1]
        print(arm, "final", y[:, -1].round(2), "mean", round(y[:, -1].mean(), 2),
              "hours", round(h[:, -1].mean(), 2))
        x = np.arange(1, 51)/5
        ax.plot(x, y.T, color=color, alpha=.32, lw=1)
        ax.plot(x, y.mean(0), color=color, lw=2.7)
        ax.set_title(name, loc="left", fontweight="bold", fontsize=12)
        ax.set_title(f"{y[:, -1].mean():.2f}", loc="right", color=color, fontweight="bold")
        ax.set(xlim=(0, 10), ylim=(0, 25), yticks=range(0, 26, 5))
        ax.grid(axis="y", color="#dfe4eb")
        ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=.075, right=.98, top=.81, bottom=.12, wspace=.12, hspace=.34)
    fig.text(.07,.93,"Allegro PPO training with exploration enabled", fontsize=19, weight="bold")
    fig.text(.07,.87,"Thin lines show five seeds. Bold lines show their mean. Labels give the final 200-update mean.", fontsize=12)
    fig.text(.018,.47,"Mean poses per episode", rotation=90, va="center", fontsize=12)
    fig.text(.52,.035,"PPO updates (thousands)", ha="center", fontsize=12)
    fig.savefig(HERE / "training.png", dpi=160)
    candidates = ["DP", "DT", "T", "P"]
    baselines = ["EigenDExplore", "IID"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, baseline in zip(axes, baselines):
        for i, arm in enumerate(candidates):
            diff = scores[arm] - scores[baseline]
            half = 2.776445105 * diff.std(ddof=1) / np.sqrt(5)
            color = "#16645c" if diff.mean() > half else "#445477"
            ax.scatter(diff, i + np.linspace(-.15, .15, 5), color=color, alpha=.45, s=25)
            ax.errorbar(diff.mean(), i, xerr=half, fmt="D", color=color, capsize=5, lw=2)
            print(arm, baseline, "wins", (diff > 0).sum(), "mean", round(diff.mean(), 2),
                  "interval", np.round([diff.mean()-half, diff.mean()+half], 2))
        ax.axvline(0, color="#263143", ls="--", lw=1)
        ax.set_title("Difference from " + baseline, loc="left", weight="bold")
        ax.set(xlim=(-11, 21), ylim=(3.5, -.5), xticks=range(-10,21,5))
        ax.set_yticks(range(4), [ARMS[a] for a in candidates])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=.15)
    fig.subplots_adjust(left=.17, right=.97, bottom=.21, top=.80)
    fig.text(.17,.93,"Final 200 training updates   /   dots show paired seeds, diamonds show means with 95% t intervals")
    fig.text(.57,.06,"Difference in mean poses per episode (positive favors the new method)", ha="center")
    fig.savefig(HERE / "baselines.png", dpi=160)
    for a in candidates:
        print(a, "beats both", np.array(list(SEEDS))[scores[a] > np.maximum(*[scores[b] for b in baselines])])
    for a, b in [("T","P"), ("DT","DP"), ("DP","IID")]:
        delta = scores[a] - scores[b]
        interval = delta.mean() + np.array([-1,1])*2.776445105*delta.std(ddof=1)/np.sqrt(5)
        print(a, b, delta.round(2), round(delta.mean(), 2), interval.round(2))
    print("peak", max(float(r["poses_per_episode"]) for r in rows))


if __name__ == "__main__":
    if len(sys.argv) == 2:
        export(Path(sys.argv[1]))
    report()
