"""Plot the complete quarter split alongside the two 40k controls."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
with (root / "comparison.csv").open() as stream:
    rows = list(csv.DictReader(stream))
fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
pairs = [("wuji", "allegro"), ("sharpa", "allegro"), ("sharpa", "wuji"),
         ("allegro", "sharpa"), ("wuji", "sharpa")]
series = [("joint", "Ambient · joint + tips", "#007d72", "o"),
          ("palm", "Ambient · tips", "#51a7dc", "s"),
          ("diffusion", "Scratch diffusion", "#bf5516", "^"),
          ("gaussian", "Scratch Gaussian", "#7541a4", "D")]
for ax, (src, dst) in zip(axes.flat, pairs):
    for key, label, color, marker in series:
        data = sorted((int(r["samples"]), int(r["poses"])) for r in rows
                      if r["target"] == dst and (
                          (r["method"] == key and r["target_updates"] == "40000") or
                          (r["source"] == src and r["mapping"] == key and
                           r["pre_min"] == r["fine_max"] == "0.25")))
        assert [n for n, _ in data] == [25000, 50000, 100000, 500000, 1000000]
        ax.plot(range(5), [v for _, v in data], label=label, color=color,
                marker=marker, fillstyle="none", linewidth=1.8)
    ax.set_title(f"{src.title()} → {dst.title()}", loc="left")
    ax.set_xticks(range(5), ["25k", "50k", "100k", "500k", "1M"])
    if dst == "sharpa":
        ax.set_yticks(range(5))
        ax.set_ylim(-.2, 4.3)
    else:
        ax.set_yscale("log")
        ax.set_ylim(80, 110000)
    ax.grid(axis="y", alpha=.25)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
legend = axes[1, 2]
legend.axis("off")
legend.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper left", frameon=False)
legend.text(.03, .42, "Top row uses a log scale.\nBottom row uses a linear scale.\nSharpa teacher scored only 5 poses.",
            transform=legend.transAxes, va="top")
fig.suptitle("Completed poses in 3,072 episodes per policy   ·   0.25 split   ·   40k total updates")
fig.supxlabel("Target samples")
fig.savefig(root / "quarter.png", dpi=160)
