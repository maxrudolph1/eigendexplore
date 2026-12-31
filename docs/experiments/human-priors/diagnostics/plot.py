"""Draw only episode-weighted training means. Keep the same-seed check separate."""

from statistics import mean

import matplotlib.pyplot as plt
from analysis import FRESH, HERE, MATCHED, curves
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator

INK = "#182e45"
MUTED = "#425870"
DP = "#006f69"
IID = "#b74719"
REPEAT = "#6641a1"
ORIGINAL = "#26548a"
EXTENDED = "#9c6224"


def style(ax):
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dbe3e9", linewidth=0.8)
    ax.tick_params(length=0, pad=5, labelsize=9, colors=MUTED)
    ax.set_xlabel("PPO updates", fontsize=9, labelpad=6, color=MUTED)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))


def legend(fig, y, items):
    lines = [Line2D([0], [0], lw=2.5, color=c, label=k, linestyle=ls) for k, c, ls in items]
    fig.legend(
        handles=lines,
        loc="upper right",
        bbox_to_anchor=(0.965, y),
        ncol=len(lines),
        frameon=False,
        handlelength=2,
        handletextpad=0.5,
        columnspacing=1.4,
        borderaxespad=0,
        fontsize=10,
    )


def seed101(data):
    """Compare the same training seed at the original 10,000-update stop."""
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.25), facecolor="white")
    fig.subplots_adjust(left=0.064, right=0.976, bottom=0.215, top=0.714, wspace=0.18)
    fig.text(0.055, 0.913, "Allegro training on seed 101", weight="bold", size=20)
    fig.text(
        0.055,
        0.854,
        "Each point pools all completed episodes in a 200-update window, including episodes with zero poses.",
        size=10.5,
        color=MUTED,
    )
    legend(fig, 0.96, [("Diffusion Posture", DP, "-"), ("IID", IID, "-")])
    settings = [
        ("E021", "E021  ·  A40", 20360),
        ("E022", "E022  ·  A40", 40691),
        ("Repeat", "Overnight repeat  ·  A100", 20360),
    ]
    x = range(200, 10001, 200)
    for ax, (study, name, horizon) in zip(axes, settings):
        style(ax)
        ax.text(0, 1.15, name, transform=ax.transAxes, weight="bold", size=13)
        ax.text(0, 1.06, f"{horizon:,}-update decay", transform=ax.transAxes, size=10, color=MUTED)
        ax.set_xlim(0, 12500)
        ax.set_ylim(-0.2, 16.25)
        ax.set_xticks([0, 2500, 5000, 7500, 10000])
        ax.set_yticks([0, 4, 8, 12, 16])
        for arm, color in [("DP", DP), ("IID", IID)]:
            y = [data[study, arm, 101][u] for u in x]
            ax.plot(x, y, lw=2.4, color=color)
            ax.scatter([10000], [y[-1]], s=24, color=color)
            ax.text(10400, y[-1], f"{y[-1]:.2f}", color=color, va="center", weight="bold", size=10.5)
        margin = data[study, "DP", 101][10000] - data[study, "IID", 101][10000]
        ax.text(
            0,
            -0.31,
            f"DP minus IID at 10,000   {margin:+.2f}",
            transform=ax.transAxes,
            weight="bold",
            size=10.5,
        )
    axes[0].set_ylabel("Mean poses per episode", color=INK, labelpad=6)
    fig.savefig(HERE / "seed101.png", dpi=135)
    plt.close(fig)


def plot():
    data = curves()
    end = max(data["Repeat", "DP", 101])
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    seed101(data)
    fig = plt.figure(figsize=(12, 8.6), facecolor="white")
    fig.text(0.073, 0.952, "Allegro training at the same update", fontsize=20, weight="bold")
    fig.text(
        0.073,
        0.918,
        "Five training seeds per study, averaged equally through update 9,000",
        color=MUTED,
        fontsize=11,
    )
    legend(fig, 0.966, [("Diffusion Posture", DP, "-"), ("IID", IID, "-")])
    top = fig.add_gridspec(1, 3, left=0.078, right=0.955, bottom=0.593, top=0.83, wspace=0.19)
    settings = [
        ("E021", "E021    ·    A40", "20,360 decay   /   seeds 101–105", MATCHED),
        ("E022", "E022    ·    A40", "40,691 decay   /   seeds 101–105", MATCHED),
        ("LS6", "Independent    ·    A100", "40,700 decay   /   seeds 106, 108–111", FRESH),
    ]
    for i, (study, title, subtitle, seeds) in enumerate(settings):
        ax = fig.add_subplot(top[0, i])
        style(ax)
        ax.text(0, 1.18, title, transform=ax.transAxes, fontsize=12, weight="bold")
        ax.text(0, 1.07, subtitle, transform=ax.transAxes, fontsize=9, color=MUTED)
        x = range(200, 9001, 200)
        y = []
        for arm, color in [("DP", DP), ("IID", IID)]:
            ys = [mean(data[study, arm, s][u] for s in seeds) for u in x]
            ax.plot(x, ys, color=color, lw=2.25)
            ax.scatter([9000], [ys[-1]], s=24, color=color)
            y.append(ys[-1])
        for j, color in enumerate([DP, IID]):
            dy = 0 if abs(y[0] - y[1]) > 1.5 else (0.52 if y[j] > y[1 - j] else -0.52)
            ax.text(
                9350,
                y[j] + dy,
                f"{y[j]:.2f}",
                ha="left",
                va="center",
                fontsize=10,
                color=color,
                weight="bold",
            )
        ax.set_xlim(0, 11100)
        ax.set_ylim(-0.3, 14)
        ax.set_yticks([0, 3, 6, 9, 12])
        ax.set_xticks([0, 3000, 6000, 9000])
        if i == 0:
            ax.set_ylabel("Mean poses per episode", color=INK, fontsize=10)
    fig.add_artist(Line2D([0.072, 0.955], [0.5, 0.5], transform=fig.transFigure, color="#ccd6e0", lw=1))
    fig.text(0.073, 0.451, "One fresh run per method on seed 101", fontsize=16, weight="bold")
    fig.text(
        0.073,
        0.417,
        f"Original decay on one shared A100 through update {end:,}. Log scale shows the early differences.",
        color=MUTED,
        fontsize=10,
    )
    legend(
        fig, 0.468, [("E021", ORIGINAL, "--"), ("E022", EXTENDED, ":"), ("A100 repeat", REPEAT, "-")]
    )
    bottom = fig.add_gridspec(1, 2, left=0.078, right=0.955, bottom=0.122, top=0.345, wspace=0.195)
    for i, arm in enumerate(["DP", "IID"]):
        ax = fig.add_subplot(bottom[0, i])
        style(ax)
        ax.text(
            0,
            1.115,
            "Diffusion Posture" if i == 0 else "IID",
            transform=ax.transAxes,
            fontsize=12,
            weight="bold",
        )
        ax.set_yscale("log")
        x = range(200, end + 1, 200)
        for name, color, ls in [
            ("E021", ORIGINAL, "--"),
            ("E022", EXTENDED, ":"),
            ("Repeat", REPEAT, "-"),
        ]:
            ys = [data[name, arm, 101][u] for u in x]
            assert min(ys) > 0
            ax.plot(x, ys, color=color, ls=ls, lw=2.15)
            ax.scatter([end], [ys[-1]], color=color, s=21)
        ticks = [0, *range(2000, end - 500, 2000), end]
        ax.set_xticks(ticks)
        ax.set_xlim(0, end * 1.025)
        ax.set_ylim(0.0002, 22)
        ax.set_yticks([0.001, 0.01, 0.1, 1, 10])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        if i == 0:
            ax.set_ylabel("Mean poses per episode", color=INK, fontsize=10)
    fig.text(
        0.073,
        0.027,
        "Each point pools completed episodes over 200 updates, including zero-pose episodes. All panels show training with exploration.",
        color=MUTED,
        fontsize=9.5,
    )
    fig.savefig(HERE / "training.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    plot()
