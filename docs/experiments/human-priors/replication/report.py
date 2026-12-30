"""Print matched training and fixed-play contrasts. Never pool diagnostic repeats."""

import json
import sys
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from check import evaluation
from plan import LONG, SEEDS, SHORT, STOP, plan, trial


def score(rows, update):
    window = [r for r in rows if (update - 200) * 49152 < r["environment_steps"] <= update * 49152]
    if len(window) != 10:
        return None
    assert [r["environment_steps"] for r in window] == [
        49152 * u for u in range(update - 180, update + 1, 20)
    ]
    episodes = sum(r["episodes"] for r in window)
    if not episodes:
        return None
    return sum(r["episodes"] * r["goals_per_episode"] for r in window if r["episodes"]) / episodes


def summarize(series):
    m = mean(series)
    print(f"{m:+.3f}", end="")
    if len(series) == 8:
        d = 2.36462425 * stdev(series) / sqrt(8)
        loo = [(sum(series) - x) / 7 for x in series]
        print(
            f"   95% t interval [{m - d:+.3f}, {m + d:+.3f}]   omit one [{min(loo):+.3f}, {max(loo):+.3f}]",
            end="",
        )
    print()


def contrast(values):
    # Each value comes from a different training seed.
    required = [("DP", SHORT), ("IID", SHORT), ("EigenDExplore", SHORT), ("DP", LONG), ("IID", LONG)]
    seeds = [s for s in SEEDS if all((s, a, h, 1) in values for a, h in required)]
    print("Matched seeds", seeds)
    if not seeds:
        return
    print("s     short DP   short IID   short Eigen   long DP   long IID   change in DP minus IID")
    d = []
    for s in seeds:
        a, b, c, e, f = [values[s, arm, h, 1] for arm, h in required]
        shift = (e - f) - (a - b)
        d.append((a, b, c, e, f, a - b, a - c, e - a, f - b, shift))
        print(f"{s} {a:10.3f} {b:11.3f} {c:13.3f} {e:9.3f} {f:10.3f} {shift:+15.3f}")
    if len(seeds) < len(SEEDS):
        print("Incomplete. No full-cohort estimates.")
        return
    for i, (key, series) in enumerate(
        zip(
            (
                "Short DP",
                "Short IID",
                "Short Eigen",
                "Long DP",
                "Long IID",
                "Short DP minus IID",
                "Short DP minus Eigen",
                "DP long minus short",
                "IID long minus short",
                "Change in DP minus IID",
            ),
            zip(*d),
        )
    ):
        print(key, end="  ")
        if i >= 5:
            print(f"{sum(x > 0 for x in series)}/8 positive", end="   ")
        summarize(series)
    for arm in ("DP", "IID"):
        diffs = [
            (s, values[s, arm, SHORT, 2] - values[s, arm, SHORT, 1])
            for s in seeds
            if (s, arm, SHORT, 2) in values
        ]
        print(arm, "same-seed repeat minus original", [(s, round(delta, 3)) for s, delta in diffs])


def main(root):
    training, fixed = {}, {}
    for _, _, _, seed, arm, h, rep in plan():
        key = seed, arm, h, rep
        run = root / "core" / trial(*key)
        scores = root / "play" / trial(*key)
        file = run / "performance.jsonl"
        rows = []
        if file.exists():
            with file.open() as f:
                rows = [json.loads(line) for line in f if line.endswith("\n")]
        n = rows[-1]["environment_steps"] // 49152 if rows else 0
        print(seed, arm, h, rep, n, "verified" if (scores / "verified").exists() else "unverified")
        if not (run / "complete").exists():
            continue
        assert n == int((run / "complete").read_text()) == STOP
        if not (root / "core" / str(seed) / "start.verified").exists():
            continue
        if (run / "training.verified").exists():
            value = score(rows, STOP)
            if value is not None:
                training[key] = value
        if (scores / "verified").exists():
            fixed[key] = evaluation(run, scores)
    for label, values in [
        ("Training, updates 9801 to 10000", training),
        ("Fixed play, update 10000", fixed),
    ]:
        print(label, "mean poses per episode, verified trials", len(values), "of 48")
        contrast(values)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
