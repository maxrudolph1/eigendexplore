"""E022. Freeze the final publisher pass before the Wuji retries, or replot locally."""
import ast
import csv
import json
import math
from pathlib import Path
from statistics import mean
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ARMS = {"IID": "IID", "EigenDExplore": "EigenDExplore", "P": "Posture PCA", "DP": "Diffusion posture"}
SEEDS = range(101, 105)
BATCH = 49152


def write(name, rows):
    with (HERE/name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def freeze(root):
    limits = {}
    for line in (root/"tracking/publish-165424.log").read_text().splitlines():
        if line == "Sun Dec 27 12:58:52 2026 live 35 done 0":
            break
        if line.startswith("synced "):
            key, count, update, neval = line[7:].rsplit(" ", 3)
            limits[ast.literal_eval(key)] = int(update), int(neval)
    else:
        raise ValueError("Missing pre-retry snapshot")
    assert len(limits) == 35 and sum(x[1] for x in limits.values()) == 123
    training, evaluation = [], []
    for (hand, seed, arm), (end, neval) in sorted(limits.items()):
        run = root/hand/"core"/str(seed)/arm
        rows = []
        with (run/"performance.jsonl").open() as f:
            for line in f:
                r = json.loads(line)
                rows.append(r)
                if r["environment_steps"] == end*BATCH:
                    break
        assert [r["environment_steps"] for r in rows] == list(range(20*BATCH, (end+1)*BATCH, 20*BATCH))
        for i in range(0, len(rows), 10):
            part = rows[i:i+10]
            episodes = sum(r["episodes"] for r in part)
            weighted = sum(r["episodes"]*r["goals_per_episode"] for r in part if r["episodes"])
            training.append(dict(hand=hand, train_seed=seed, arm=arm, start_update=i*20+1,
                                 update=(i+len(part))*20, episodes=episodes,
                                 goals_per_episode=weighted/episodes if episodes else None))
        # The live CSV grows. Select exactly the audited milestone prefix per run.
        with (root/"eval/checkpoints.csv").open() as f:
            selected = sorted((r for r in csv.DictReader(f) if
                               (r["hand"], int(r["train_seed"]), r["arm"]) == (hand, seed, arm)),
                              key=lambda r: int(r["update"]))[:neval]
        assert [int(r["update"]) for r in selected] == list(range(0, 2000*neval, 2000))
        for r in selected:
            folder = root/"eval"/hand/str(seed)/arm/r["update"]
            parts = [json.loads((folder/f"{s}.json").read_text()) for s in (303,404,505)]
            assert all(x["episodes"] == 1024 and x["deterministic"] and x["fixed_play"] for x in parts)
            assert int(r["episodes"]) == 3072 and int(r["environment_steps"]) == int(r["update"])*BATCH
            assert math.isclose(float(r["goals_per_episode"]), mean(x["goals_per_episode"] for x in parts))
            evaluation.append(r)
    write("training.csv", training)
    write("evaluation.csv", evaluation)


def values(name):
    with (HERE/name).open() as f:
        return {(int(r["update"]), r["arm"], int(r["train_seed"])): float(r["goals_per_episode"])
                for r in csv.DictReader(f) if r["hand"] == "allegro" and r["goals_per_episode"]}


def plot():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    panels = [("training.csv", "Training · exploration active", range(200, 17601, 200)),
              ("evaluation.csv", "Evaluation · actor mean", range(0, 8001, 2000))]
    for ax, (file, title, steps) in zip(axes, panels):
        data = values(file)
        for (arm, label), color in zip(ARMS.items(), ["#254b75","#c96a12","#785298","#00856b"]):
            ys = [mean(data[u,arm,s] for s in SEEDS) for u in steps]
            ax.plot([u*BATCH/1e6 for u in steps], ys, label=label, color=color, lw=2.2,
                    marker="o" if file == "evaluation.csv" else None, ms=5)
            print(file, arm, steps[-1], round(ys[-1], 5))
        ax.set(title=title, xlabel="Environment transitions (millions)", ylabel="Mean poses per episode")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Allegro   /   Paired training seeds 101–104", fontsize=15, weight="bold")
    fig.savefig(HERE/"allegro.png", dpi=175)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        freeze(Path(sys.argv[1]))
    plot()
