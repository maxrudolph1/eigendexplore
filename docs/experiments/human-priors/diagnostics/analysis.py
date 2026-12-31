"""Paired Allegro training comparisons from checked-in window means."""

import csv
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, median, stdev

HERE = Path(__file__).resolve().parent
ARMS = ("DP", "IID", "EigenDExplore")
MATCHED = tuple(range(101, 106))
FRESH = (106, 108, 109, 110, 111)


def read(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def curves():
    data = {}
    for name, default in [
        ("../allegro-training.csv", None),
        ("independent.csv", "LS6"),
        ("repeat.csv", "Repeat"),
    ]:
        for r in read(name):
            if r["arm"] not in ("DP", "IID"):
                continue
            key = r.get("study", default), r["arm"], int(r["seed"])
            series = data.setdefault(key, {})
            assert int(r["episodes"]) > 0 and int(r["update"]) == (len(series) + 1) * 200
            series[int(r["update"])] = float(r["goals_per_episode"])
    for arm in ("DP", "IID"):
        assert set(data["Repeat", arm, 101]) == set(range(200, 10001, 200))
    return data


def paired(a, b):
    assert len(a) == len(b) == 5
    diffs = [x - y for x, y in zip(a, b)]
    m = mean(diffs)
    half = 2.7764451052 * stdev(diffs) / sqrt(5)
    return f"{m:+.3f} [{m - half:+.3f}, {m + half:+.3f}], wins {sum(d > 0 for d in diffs)}/5"


def main():
    data = curves()
    hist = {(r["study"], r["arm"], int(r["seed"])): r for r in read("history.csv")}
    archive = {
        (r["arm"], int(r["seed"]), int(r["update"])): float(r["goals_per_episode"])
        for r in read("independent.csv")
    }

    def trial(study, arm, seed, t):
        if study == "LS6":
            return archive[arm, seed, t]
        v = float(hist[study, arm, seed][f"train_{t}"])
        if arm in ("DP", "IID") and t <= 10000:
            assert isclose(v, data[study, arm, seed][t], rel_tol=1e-9)
        return v

    print(
        "Training mean poses per episode. DP, IID, EigenDExplore, DP minus IID, DP minus EigenDExplore"
    )
    for study, seeds, stop in [
        ("E021", MATCHED, 10000),
        ("E022", MATCHED, 29800),
        ("LS6", FRESH, 9200),
    ]:
        for n in (800, 2000, 4000, 6000, 9000, 9200, 10000, 20000, 29800):
            if n > stop:
                continue
            a, b, c = [[trial(study, arm, s, n) for s in seeds] for arm in ARMS]
            print(study, n, *(f"{mean(x):.5f}" for x in (a, b, c)), paired(a, b), paired(a, c))

    for study, seeds in [("E021", MATCHED), ("E022", MATCHED), ("LS6", FRESH)]:
        margins = {
            n: mean(data[study, "DP", s][n] - data[study, "IID", s][n] for s in seeds)
            for n in data[study, "DP", seeds[0]]
        }
        first = min(n for n, v in margins.items() if v > 0)
        last = max(n for n, v in margins.items() if v <= 0)
        print(
            study, "first positive DP margin", first, "last nonpositive", last, "through", max(margins)
        )

    for arm in ("DP", "IID"):
        behind = [
            n
            for n in range(200, 10001, 200)
            if all(data["E021", arm, s][n] > data["E022", arm, s][n] for s in MATCHED)
        ]
        print(arm, "E022 behind on every seed at", behind)

    print("Descriptive timing adjustment. Each E022 seed is read at 10,000 plus its onset delay.")
    for level in ("0.01", "0.1", "1", "5"):
        adjusted = []
        for a in ("DP", "IID"):
            delays = [
                int(hist["E022", a, s]["onset_" + level]) - int(hist["E021", a, s]["onset_" + level])
                for s in MATCHED
            ]
            v = [data["E022", a, s][10000 + d] for s, d in zip(MATCHED, delays)]
            print(
                level, a, "delays", delays, "median", median(delays), "adjusted mean", round(mean(v), 4)
            )
            adjusted.append(v)
        print("Adjusted margin", round(mean(adjusted[0]) - mean(adjusted[1]), 4))

    print("Seed 101 alone. Separate training mean poses per episode for DP and IID")
    for n in (2000, 4000, 6000, 6200, 7800, 8000, 10000):
        for study in ("E021", "E022", "Repeat"):
            a, b = [data[study, m, 101][n] for m in ("DP", "IID")]
            print(study, n, f"{a:.6f} {b:.6f} {a - b:+.6f}")

    print("A100 repeat. Episode-weighted training means over the final updates, DP then IID")
    repeat = read("repeat.csv")
    for width in (200, 1000, 2000):
        scores = []
        for arm in ("DP", "IID"):
            rows = [r for r in repeat if r["arm"] == arm and int(r["update"]) > 10000 - width]
            assert len(rows) == width // 200
            episodes = sum(int(r["episodes"]) for r in rows)
            scores.append(
                sum(int(r["episodes"]) * float(r["goals_per_episode"]) for r in rows) / episodes
            )
        a, b = scores
        print(width, f"{a:.6f} {b:.6f} {a - b:+.6f}")


if __name__ == "__main__":
    main()
