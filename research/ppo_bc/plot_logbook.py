"""Rebuild the five distillation logbook figures from the committed score tables."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2] / "docs/ppo-distillation"
TEAL, NAVY, ORANGE = "#007b78", "#19354d", "#c15c18"
LABELS = {
    "teacher": "PPO teacher",
    "lstm-d0": "Direct BC",
    "lstm-d1": "1-step diffusion",
    "lstm-d2": "2-step diffusion",
    "lstm-d4": "4-step diffusion",
    "h16-direct-p1": "Direct MLP",
    "h16-d1-p1": "1-step MLP",
}


def read(name):
    with (ROOT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def base(title, note):
    fig, ax = plt.subplots(figsize=(9, 3.75))
    fig.subplots_adjust(top=0.76, left=0.21, bottom=0.14, right=0.91)
    fig.text(0.03, 0.895, title, weight="bold", color=NAVY, fontsize=15)
    fig.text(0.03, 0.815, note, color="#486273", fontsize=10)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=NAVY)
    ax.grid(axis="x", color="#e1eaef")
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, name):
    fig.savefig(ROOT / f"{name}.png", dpi=160)
    plt.close(fig)


def returns(name, title, rows, keys, limit):
    fig, ax = base(
        title,
        "Mean return per episode   /   Small dots show the three simulator seeds, 1,024 episodes each",
    )
    for i, key in enumerate(keys):
        scores = [
            float(r["mean_episodic_return"])
            for r in rows
            if r.get("policy", r.get("student")) == key and r.get("execute", "1") == "1"
        ]
        assert len(scores) == 3
        print(key, mean(scores))
        color = ORANGE if key == "teacher" else TEAL
        ax.barh(i, mean(scores), height=0.54, color=color, alpha=0.22)
        ax.scatter(scores, [i - 0.09, i, i + 0.09], s=28, color=color)
        ax.plot([mean(scores)] * 2, [i - 0.27, i + 0.27], color=NAVY, lw=2)
        ax.text(
            limit, i, f"{mean(scores):,.0f}", ha="right", va="center", color=NAVY, weight="bold"
        )
    ax.set_yticks(range(len(keys)), [LABELS[k] for k in keys])
    ax.set_xlim(0, limit)
    ax.invert_yaxis()
    save(fig, name)


direct = [r for r in read("direct") if r["eval_seed"] != "202"]
returns(
    "e009",
    "Feedforward policies at the 480-tick cutoff",
    direct + read("followup"),
    ["teacher", "h16-direct-p1", "h16-d1-p1"],
    1600,
)
returns(
    "e010", "Recurrent policies at the 480-tick cutoff", read("recurrent"), list(LABELS)[:5], 1600
)
returns(
    "e012",
    "Return through natural termination",
    read("full-seeds"),
    list(LABELS)[:5] + ["h16-d1-p1"],
    6000,
)

fig, ax = base(
    "Teacher return keeps increasing after 480 ticks",
    "Same 3,072 episodes throughout   /   Mean cumulative return by control tick",
)
ax.set_position([0.1, 0.14, 0.82, 0.6])
rows = read("teacher-duration")
ticks = list(range(480, 3841, 480))
values = [
    mean(
        float([r for r in rows if r["seed"] == seed and int(r["ticks"]) <= t][-1]["mean_return"])
        for seed in ("303", "404", "505")
    )
    for t in ticks
]
ax.plot(ticks, values, "o-", color=TEAL, lw=2.5)
ax.set_xticks(ticks)
ax.set_ylim(0, 5100)
for i in (0, -1):
    ax.annotate(
        f"{values[i]:,.0f}",
        (ticks[i], values[i]),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        weight="bold",
        color=NAVY,
    )
save(fig, "e011")

fig, ax = base(
    "Goals in the two selected video examples",
    "Seed 303   /   Up to 20 seconds per lane   /   Early terminations stop the count",
)
rows = read("video-examples")
keys = list(dict.fromkeys(r["policy"] for r in rows))
for lane, offset, color in [("9", -0.17, TEAL), ("0", 0.17, ORANGE)]:
    scores = [int(r["goals"]) for r in rows if r["lane"] == lane]
    bars = ax.barh(
        [i + offset for i in range(len(keys))], scores, 0.29, color=color, label=f"Lane {lane}"
    )
    ax.bar_label(bars, padding=4, fontsize=9)
ax.set_yticks(range(len(keys)), [LABELS[k] for k in keys])
ax.invert_yaxis()
ax.set_xlim(0, 16)
ax.legend(loc="lower right", frameon=False)
save(fig, "e013")
