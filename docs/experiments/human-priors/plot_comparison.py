"""Plot matched Allegro training windows and fixed-play evaluations."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

SEEDS = range(101, 106)
STUDIES = ("E021", "E022")
COLORS = {"IID": "#284e7f", "DP": "#b34c23"}
LABELS = {"IID": "IID", "DP": "Diffusion Posture"}


def average(rows):
    episodes = sum(int(row["episodes"]) for row in rows)
    if not episodes:
        raise ValueError("No completed episodes")
    return sum(int(row["episodes"]) * float(row["goals_per_episode"])
               for row in rows if int(row["episodes"])) / episodes


def contrast(title, values):
    assert len(values) == 5
    mu = mean(values)
    half = 2.776445105 * stdev(values) / math.sqrt(5)
    print(title, f"{mu:+.3f} [{mu - half:+.3f}, {mu + half:+.3f}]",
          "by seed", *(f"{v:+.3f}" for v in values))


def windows(data, study, arm, seed):
    end = 10000 if study == "E021" else 20000
    return {u: data[study, arm, seed, u] for u in range(200, end + 1, 200)}


def crossing(rows, threshold):
    # Report the end of the first of two consecutive qualifying windows.
    return next((u for u, r in rows.items() if u + 200 in rows and
                 min(float(r["goals_per_episode"]),
                     float(rows[u + 200]["goals_per_episode"])) >= threshold), None)


def paired(values):
    differences = []
    for study in STUDIES:
        iid, dp = ([values[study, arm, s] for s in SEEDS] for arm in ("IID", "DP"))
        print(study, "mean poses per episode, IID and DP", mean(iid), mean(dp))
        differences.append([x-y for x, y in zip(dp, iid)])
        contrast(study + " DP minus IID", differences[-1])
        for removed in SEEDS:
            means = [mean(values[study, a, s] for s in SEEDS if s != removed) for a in ("IID", "DP")]
            print("Excluding", removed, "IID and DP", *means)
    contrast("Change in margin", [y-x for x, y in zip(*differences)])


def inspect(data, fixed):
    for arm in ("DP", "IID"):
        for study in STUDIES:
            starts = []
            for threshold in (1, 5):
                times = [crossing(windows(data, study, arm, s), threshold) for s in SEEDS]
                print(study, arm, threshold, times, "median", median(times))
                starts.append(times)
            print("Median updates from one to five", median(b-a for a, b in zip(*starts)))
    for study in STUDIES:
        early = [data[study, "DP", s, 4000] for s in SEEDS]
        print(study, "DP training at 4000", [float(r["goals_per_episode"]) for r in early],
              "first ADR changes", [int(r["first_adr_change"]) for r in early])
        for arm in ("DP", "IID", "P"):
            rows = [data[study, arm, s, 10000] for s in SEEDS]
            fields = ("actor_lr", "independent_rms", "structured_share", "smoothed_rms", "clipping")
            print(study, arm, "at 10000", {key: mean(float(r[key]) for r in rows) for key in fields})
            print("Wider play ranges per seed", [int(r["wider_play_ranges"]) for r in rows])
    for length in (200, 1000, 2000):
        print("Training at 10000 over", length, "updates")
        paired({(t, a, s): average([data[t, a, s, u] for u in range(10200-length, 10001, 200)])
                for t in STUDIES for a in COLORS for s in SEEDS})
    dp, iid = ([float(data["E022", a, s, 20000]["goals_per_episode"]) for s in SEEDS]
               for a in ("DP", "IID"))
    print("E022 training mean poses per episode at 20000, IID and DP", mean(iid), mean(dp))
    contrast("E022 DP minus IID", [x-y for x, y in zip(dp, iid)])
    with Path(fixed).open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 60
    values = {}
    for t in STUDIES:
        for a in COLORS:
            for s in SEEDS:
                parts = [r for r in rows if (r["study"], r["arm"], int(r["seed"])) == (t, a, s)]
                assert sorted(int(r["eval_seed"]) for r in parts) == [303, 404, 505]
                assert all(int(r["episodes"]) == 1024 for r in parts)
                values[t, a, s] = average(parts)
            print(t, a, "fixed play by training seed", [values[t, a, s] for s in SEEDS])
    print("Fixed play at 10000")
    paired(values)
    scores = {(r["study"], r["arm"], int(r["seed"]), int(r["eval_seed"])): float(r["goals_per_episode"])
              for r in rows}
    for study in STUDIES:
        for s in SEEDS:
            dp, iid = (float(data[study, a, s, 10000]["goals_per_episode"]) for a in ("DP", "IID"))
            margins = [scores[study, "DP", s, e] - scores[study, "IID", s, e] for e in (303, 404, 505)]
            print(study, s, "DP minus IID in training", dp-iid, "and fixed play", *margins)
    return values


def plot(data, out):
    ink, pale = "#172f46", "#e2e8ee"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.titleweight": "bold"})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.6, 5.15),
                                 gridspec_kw={"width_ratios": [1.7, 1]})
    fig.subplots_adjust(left=.076, right=.97, top=.76, bottom=.20, wspace=.23)
    fig.text(.036, .925, "Allegro training across two learning-rate schedules", size=17, weight="bold")
    fig.text(.036, .861, "Each point on the curves averages five matched training seeds over 200 PPO updates.",
             color="#466074", size=11)
    for panel in (ax, bx):
        panel.set_axisbelow(True)
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, pad=6)
        panel.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.grid(axis="y", color=pale)
    ax.axvline(10000, color="#8899a7", lw=1.2)
    for a in COLORS:
        for t, line in zip(STUDIES, ("--", "-")):
            xs = list(windows(data, t, a, 101))
            ys = [mean(float(data[t, a, s, u]["goals_per_episode"]) for s in SEEDS) for u in xs]
            ax.plot(xs, ys, line, color=COLORS[a], lw=2.1, label=f"{LABELS[a]} · {t}")
            fill = "white" if t == "E021" else COLORS[a]
            ax.scatter(10000, ys[xs.index(10000)], s=40, color=fill, edgecolors=COLORS[a],
                       linewidths=1.6, zorder=5)
    ax.set(xlim=(0, 20000), xticks=range(0, 20001, 5000), ylim=(0, 16),
           yticks=range(0, 17, 4), xlabel="PPO update", ylabel="Training mean poses per episode")
    ax.set_title("A    E021 stopped at update 10,000", loc="left", pad=12)
    ax.legend(loc="lower right", ncol=1, fontsize=9, handlelength=3,
              edgecolor="none", facecolor="white", framealpha=.94)
    bx.set_title("B    Diffusion Posture by seed", loc="left", pad=12)
    bx.grid(axis="x", color=pale)
    for i, s in enumerate(SEEDS):
        u, v = (crossing(windows(data, t, "DP", s), 5) for t in STUDIES)
        bx.plot([u, v], [i, i], color="#bdc9d3", lw=3, zorder=1)
        for x, c, t in zip((u, v), ("white", COLORS["DP"]), STUDIES):
            bx.scatter(x, i, s=39, color=c, edgecolors=COLORS["DP"], linewidths=1.6,
                       label=t if i == 0 else None, zorder=2)
    bx.set(xlim=(3400, 12600), xticks=range(4000, 12001, 2000),
           yticks=range(5), yticklabels=[f"Seed {s}" for s in SEEDS],
           ylim=(5.2, -.55), xlabel="First qualifying PPO update")
    bx.legend(loc="lower center", ncol=2, frameon=False)
    fig.text(.036, .044, "B requires two consecutive windows with at least five mean poses per episode. "
             "The marker shows the end of the first window.", color="#466074", size=9.5)
    fig.savefig(out, dpi=165)
    plt.close(fig)


def plot_fixed(scores, out):
    fig, panels = plt.subplots(1, 2, figsize=(12.6, 5.65))
    fig.subplots_adjust(left=.093, right=.97, top=.78, bottom=.14, wspace=.24)
    fig.text(.036, .915, "Allegro fixed play at update 10,000", size=17, weight="bold")
    fig.text(.036, .858, "Mean poses per episode with exploration off. Each policy ran 3,072 full episodes.",
             color="#466074", size=11)
    positions = [0, 1, 2, 3, 4, 5.3]
    for study, panel, title in zip(STUDIES, panels, ("E021    Original study", "E022    Later study")):
        panel.set_title(title, loc="left", pad=8)
        panel.set_axisbelow(True)
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, pad=6)
        panel.grid(axis="x", color="#e2e8ee")
        panel.axhline(4.63, lw=1, color="#cbd7df")
        for offset, arm in zip((-.17, .17), COLORS):
            values = [scores[study, arm, s] for s in SEEDS]
            values.append(mean(values))
            bars = panel.barh([p+offset for p in positions], values, height=.28,
                              color=COLORS[arm], label=LABELS[arm])
            labels = panel.bar_label(bars, padding=4, fmt="%.2f", size=9, color=COLORS[arm])
            labels[-1].set_weight("bold")
        panel.set(ylim=(5.82, -.53), yticks=positions, xlim=(0, max(scores.values())*1.15),
                  yticklabels=[f"Seed {s}" for s in SEEDS] + ["Mean"])
        panel.get_yticklabels()[-1].set_weight("bold")
    fig.legend(*panels[0].get_legend_handles_labels(), ncol=2, frameon=False,
               loc="upper right", bbox_to_anchor=(.97,.98))
    fig.text(.5, .035, "Fixed-play mean poses per episode", ha="center")
    fig.savefig(out, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("training_plot", type=Path)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("fixed_plot", type=Path)
    args = parser.parse_args()
    with args.training.open() as source:
        rows = list(csv.DictReader(source))
    data = {(r["study"], r["arm"], int(r["seed"]), int(r["update"])): r for r in rows}
    assert len(data) == len(rows) == 2250
    scores = inspect(data, args.fixed)
    plot(data, args.training_plot)
    plot_fixed(scores, args.fixed_plot)
