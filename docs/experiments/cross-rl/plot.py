"""Compare identical BC initializations before and after recurrent DPPO."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent


def read(name):
    with (root / name).open() as stream:
        return list(csv.DictReader(stream))


def score(rows, **filters):
    result, = [int(r["poses"]) for r in rows if all(r[k] == str(v) for k, v in filters.items())]
    return result


bc = read("../cross-hand/comparison.csv")
transfer = read("../wuji-transfer/comparison.csv")
rl = read("rollouts.csv")
before = [score(bc, target=h, method="diffusion", samples=100000, target_updates=20000)
          for h in ("allegro", "wuji")]
before.append(score(transfer, mapping="joint", samples=100000, pre_min=0.25, fine_max=0.25))
after = [score(rl, target=h, arm="target20") for h in ("allegro", "wuji")]
after.append(score(rl, source="allegro", target="wuji", mapping="joint", arm="adapt"))
fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
for offset, values, color, label in [(.17, before, "#176b80", "Before RL"),
                                      (-.17, after, "#b74c27", "After 100.7M DPPO steps")]:
    bars = ax.barh([2-i+offset for i in range(3)], values, height=.29, color=color, label=label)
    ax.bar_label(bars, labels=[f"{v:,}" for v in values], padding=4)
ax.set_yticks([2, 1, 0], ["Allegro BC", "Wuji BC", "Allegro → Wuji\nquarter split"])
ax.set_xlabel("Completed poses in 3,072 episodes")
ax.set_xlim(0, 7400)
ax.legend(loc="upper right", frameon=False)
ax.set_title("100k target examples   •   Three paired evaluations as of December 20", loc="left")
for edge in ("top", "right", "left"):
    ax.spines[edge].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.savefig(root / "paired.png", dpi=150)
print(before, after)
