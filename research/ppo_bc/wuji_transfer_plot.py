"""Show the full rollout matrix and flag missing comparisons."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

out, reference = map(Path, sys.argv[1:])
with (reference / "comparison.csv").open() as f:
    base = {(r['method'], int(r['samples'])): int(r['completed_poses']) for r in csv.DictReader(f)}
with (out / "comparison.csv").open() as f:
    scores = {(r["mapping"], float(r["pre_min"]), float(r["fine_max"]), int(r["samples"])): int(r["poses"])
              for r in csv.DictReader(f)}
budgets = [25000, 50000, 100000, 500000, 1000000]
splits = [(0, 1), (0, .25), (0, .5), (0, .75), (.25, 1), (.25, .25), (.5, 1), (.5, .5), (.75, 1), (.75, .75)]
fig, axes = plt.subplots(1, 2, figsize=(14, 8))
fig.subplots_adjust(left=.105, right=.975, bottom=.18, top=.79, wspace=.25)
fig.text(.025, .927, "Wuji transfer   /   Completed poses in 3,072 rollout episodes", fontsize=20, weight="bold")
fig.text(.025, .878, f"{len(scores)} of 100 policies evaluated    •    Seeds 303, 404, 505    •    One training seed    •    1,024 episodes per seed", fontsize=12)
cmap = LinearSegmentedColormap.from_list("gain", ["#a64a27", "#fffaf4", "#007665"])
for ax, (mapping, title) in zip(axes, [('palm', 'Original palm IK'), ('joint', 'Palm IK with joint-angle penalty')]):
    data = np.array([[scores.get((mapping, a, b, n), np.nan) for n in budgets] for a, b in splits] +
                    [[base[method, n] for n in budgets] for method in ['diffusion', 'gaussian']])
    gain = data/data[-2] - 1
    gain[-2:] = np.nan
    ax.set_facecolor("#eaf0f3")
    ax.imshow(gain, vmin=-.4, vmax=.4, cmap=cmap, aspect="auto")
    for (i, j), v in np.ndenumerate(data):
        if np.isfinite(v):
            ax.text(j, i, f"{v:,.0f}", ha="center", va="center", fontsize=11,
                    color="white" if abs(gain[i,j])>.24 else "#162731",
                    weight="bold" if v==np.nanmax(data[:,j]) else "normal")
    for y in [3.5,5.5,7.5,9.5]:
        ax.axhline(y,color="white",lw=2)
    ax.set_title(title, fontsize=14, pad=12, weight="bold")
    ax.set_xticks(range(5), ['25k','50k','100k','500k','1M'])
    ax.set_yticks(range(12), [f'{a:g} / {b:g}' for a,b in splits] + ['Diffusion','Gaussian'])
    ax.tick_params(length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
fig.text(.025,.083,"Rows give the lower pretraining cutoff / upper fine-tuning cutoff. The last two rows are scratch baselines.", fontsize=11)
fig.text(.025,.04,"Teal shows gains over scratch diffusion, rust shows losses. Color saturates at ±40%. Bold marks the best total per column.",fontsize=11)
fig.savefig(out / 'rollouts.tmp', format="png", dpi=150)
(out / 'rollouts.tmp').replace(out / 'rollouts.png')
