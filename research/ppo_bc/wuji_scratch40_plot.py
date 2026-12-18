"""Show matched Wuji rollout counts alongside the earlier scratch baselines."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
with (root / "comparison.csv").open() as stream:
    counts = {(int(r["samples"]), r["method"], int(r["target_updates"])): int(r["poses"])
              for r in csv.DictReader(stream)}
fig, axes = plt.subplots(1, 5, figsize=(13, 4.8))
fig.subplots_adjust(left=.178, right=.99, top=.72, bottom=.18, wspace=.06)
fig.text(.03, .88, "Wuji   /   Completed poses over 3,072 rollout episodes", size=19, weight="bold")
fig.text(.03, .79, "40,000 total updates per policy. Hollow circles show scratch performance at 20,000 updates.", size=12)
for ax, n, title in zip(axes, sorted({key[0] for key in counts}), ["25k", "50k", "100k", "500k", "1M"]):
    ax.set_title(title, size=13, weight="bold")
    ax.set(xlim=(0, 1.55), ylim=(3.5, -.5), xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)
    scale = max(v for k, v in counts.items() if k[0] == n)
    for i, (method, name, color) in enumerate([
        ("diffusion", "Scratch diffusion", "#415574"), ("gaussian", "Scratch Gaussian", "#8396b2"),
        ("palm", "Ambient · original IK", "#14877d"), ("joint", "Ambient · angle IK", "#cb682e"),
    ]):
        v = counts[n, method, 40000 if i < 2 else 20000]
        ax.barh(i, v/scale, height=.52, color=color)
        if i < 2:
            ax.scatter(counts[n, method, 20000]/scale, i, s=40, color="white", edgecolor="#20344e", zorder=3)
        ax.text(1.53, i, f"{v:,}", ha="right", va="center", size=11)
        if ax is axes[0]:
            ax.text(-.08, i, name, ha="right", va="center", size=11)
fig.text(.03, .06, "Each column has its own scale. Ambient uses 20k source updates on the three noisiest steps and 20k Wuji updates on the cleanest.", size=10)
fig.savefig(root / "rollouts.png", dpi=165)
