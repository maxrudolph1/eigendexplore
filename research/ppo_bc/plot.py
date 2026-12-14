"""Plot the seed-202 screen only. Keep independent follow-up seeds separate."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("scores", type=Path)
args = parser.parse_args()
with args.scores.open() as f:
    screen = [row for row in csv.DictReader(f) if row["eval_seed"] == "202"]


def value(history, denoise, plan, execute):
    rows = [
        r
        for r in screen
        if tuple(int(r[key]) for key in ("history", "denoise", "plan", "execute"))
        == (history, denoise, plan, execute)
    ]
    if len(rows) != 1:
        raise ValueError((history, denoise, plan, execute))
    return float(rows[0]["success_rate"]) * 100


fig, axes = plt.subplots(1, 3, figsize=(12, 4.7), gridspec_kw={"width_ratios": [0.85, 1.2, 1.5]})
fig.subplots_adjust(left=0.067, right=0.98, top=0.76, bottom=0.24, wspace=0.23)
fig.text(0.04, 0.91, "How well does the diffusion student imitate PPO?", weight="bold", fontsize=16)
fig.text(
    0.04,
    0.84,
    "DeXtreme cube reorientation    /    1,024 episodes per point    /    Frozen students after 20,000 BC updates",
    fontsize=10,
)
for ax, title in zip(axes, ["Observation frames", "Denoising steps", "Targets executed per plan"]):
    ax.set_title(title, fontsize=11, loc="left", weight="bold", pad=10)
    ax.set_ylim(0, 75)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dbe2ec")
    ax.axhline(100 * 680 / 1024, ls="--", color="#495766", lw=1)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0, pad=5)
axes[0].set_ylabel("Episodes with a goal (%)")
axes[0].text(-0.42, 68, "PPO teacher   66.4%", fontsize=9, color="#495766")
for j, labels in enumerate([[1, 4, 16], [1, 2, 4, 8, 20]]):
    ys = [value(h, 4, 1, 1) if j == 0 else value(16, h, 1, 1) for h in labels]
    axes[j].bar(range(len(labels)), ys, color="#31578b", width=0.64)
    axes[j].set_xticks(range(len(labels)), labels)
    for i, y in enumerate(ys):
        axes[j].text(i, y + 1.5, f"{y:.1f}", ha="center", fontsize=9)
ax = axes[2]
for plan, color in [(2, "#c56331"), (4, "#19766a"), (8, "#31578b")]:
    ks = [k for k in [1, 2, 4, 8] if k <= plan]
    ys = [value(16, 4, plan, k) for k in ks]
    ax.plot(range(len(ys)), ys, "o-", color=color, lw=2, label=f"Predict {plan}", ms=6)
ax.set_xticks(range(4), [1, 2, 4, 8])
ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1, 0.87))
for a, subtitle in zip(
    axes, ["4 denoising steps, predict 1", "16 frames, predict 1", "16 frames, 4 denoising steps"]
):
    a.text(0.5, -0.25, subtitle, transform=a.transAxes, ha="center", fontsize=9)
fig.text(
    0.04,
    0.033,
    "Training seed 101 and evaluation seed 202. All students receive a new observation every simulator tick at 30 Hz.",
    fontsize=9,
    color="#495766",
)
fig.savefig(args.scores.with_name("screen.png"), dpi=160)
