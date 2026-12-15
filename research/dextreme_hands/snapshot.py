"""Rebuild the December 15 training snapshot from complete performance windows."""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1]) if len(sys.argv) > 1 else None
out = Path(__file__).resolve().parents[2] / "docs/experiments"
colors = ["#005b86", "#c24b18", "#178365"]
step = 983040


path = out / "e006-e008-training.csv"
records = []
if root is None:
    with path.open() as f:
        records = list(csv.DictReader(f))


def curve(folder, count, label, ax, color):
    if root is None:
        rows = [
            dict(
                environment_steps=int(row["environment_steps"]),
                completed_goals=int(row["completed_goals"]),
            )
            for row in records
            if row["run"] == folder
        ]
    else:
        rows = [
            json.loads(line)
            for line in (root / folder / "performance.jsonl")
            .read_text()
            .splitlines()[:count]
        ]
        records.extend(
            (
                folder,
                r["environment_steps"],
                r["completed_goals"],
                r["mean_episodic_return"],
            )
            for r in rows
        )
    assert [r["environment_steps"] for r in rows] == list(
        range(step, (count + 1) * step, step)
    )
    ys = [r["completed_goals"] * 1000 / step for r in rows]
    xs = [r["environment_steps"] / 1e6 for r in rows]
    smooth = [sum(ys[i - 20 : i]) / 20 for i in range(20, count + 1)]
    ax.plot(xs[19:], smooth, label=label, color=color, lw=1.8)
    print(folder, count * step, "last 20 windows", smooth[-1])


def save(fig, name):
    for ax in fig.axes:
        ax.grid(axis="y", alpha=0.2)
        for edge in ("top", "right"):
            ax.spines[edge].set_visible(False)
        ax.set_ylim(bottom=0)
        ax.legend(
            frameon=False,
            ncol=2 if name == "e007-contacts" else 1,
            loc="upper center" if name == "e007-contacts" else "best",
        )
    fig.tight_layout(
        rect=(0, 0, 1, 0.9) if name == "e008-exploration" else (0, 0, 1, 1)
    )
    fig.savefig(out / (name + ".png"), dpi=160)
    plt.close(fig)


fig, ax = plt.subplots(figsize=(8, 3.6))
for i, (h, run) in enumerate(
    [
        ("Allegro", "allegro-control/allegro-150974"),
        ("Wuji", "wuji-150804"),
        ("Sharpa", "sharpa-150804"),
    ]
):
    curve(run, 850, h, ax, colors[i])
ax.set(
    title="Original contacts · 20-window trailing mean",
    xlabel="Environment steps (millions)",
    ylabel="Goals per 1,000 steps",
)
save(fig, "e006-hands")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.7))
for ax, h in zip(axes, ["wuji", "sharpa"]):
    for i, (method, label) in enumerate(
        [("joint_absolute", "Vanilla PPO"), ("eigendexplore", "EigenDExplore PPO")]
    ):
        curve(f"corrected-ppo/{h}-{method}-151078", 440, label, ax, colors[i])
    ax.set(title=h.title(), xlabel="Environment steps (millions)")
axes[0].set_ylabel("Goals per 1,000 steps")
fig.suptitle(
    "Selective exclusions · 20-window trailing mean · independent vertical scales"
)
save(fig, "e008-exploration")

if root is not None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["run", "environment_steps", "completed_goals", "mean_episodic_return"]
        )
        writer.writerows(records)

# Counts from docs/dextreme-hand-diagnostics.md, 400 first episodes per bar.
fig, ax = plt.subplots(figsize=(8, 3.5))
for i, (label, counts) in enumerate(
    [("Standard", [177, 234, 267, 262]), ("Selective exclusions", [304, 316, 255, 281])]
):
    ax.bar(
        [j + (i - 0.5) * 0.36 for j in range(4)],
        [n / 4 for n in counts],
        0.36,
        label=label,
        color=colors[i],
    )
ax.set_xticks(range(4))
ax.set_xticklabels(["Wuji · 206", "Wuji · 207", "Sharpa · 206", "Sharpa · 207"])
ax.set(
    ylabel="Active at tick 120 (%)",
    ylim=(0, 100),
    title="Frozen PPO · 400 episodes per condition and seed",
)
save(fig, "e007-contacts")
