"""Two waves on each three-GPU node. Each row receives its own process and directory."""

import csv
import sys
from pathlib import Path

SEEDS = tuple(range(126, 134))
SHORT = 20360
LONG = 40691
STOP = 10000
PLAY = (303, 404, 505)


def plan():
    for i, seed in enumerate(SEEDS):
        # Balance which schedule runs first, independently of which arm repeats.
        short_wave = (i // 2) % 2
        repeat = ("DP", "IID")[i % 2]
        for wave in (0, 1):
            if wave == short_wave:
                group = [("DP", SHORT, 1), ("IID", SHORT, 1), ("EigenDExplore", SHORT, 1)]
            else:
                group = [("DP", LONG, 1), ("IID", LONG, 1), (repeat, SHORT, 2)]
            # Move each arm to another GPU for the second schedule.
            if wave != short_wave:
                # DP repeat in slot 2 needs shift 2. IID repeat needs shift 1.
                shift = 2 if repeat == "DP" else 1
            else:
                shift = 0
            for slot, (arm, horizon, rep) in enumerate(group):
                yield (i, wave, (i + slot + shift) % 3, seed, arm, horizon, rep)


def trial(seed, arm, horizon, rep):
    return Path(str(seed)) / arm / str(horizon) / str(rep)


if __name__ == "__main__":
    rows = list(plan())
    assert len(rows) == len({r[:3] for r in rows}) == len({r[3:] for r in rows}) == len(SEEDS) * 6
    assert all(sum(1 for r in rows if r[4] == a and r[6] == 2) == 4 for a in ("DP", "IID"))
    for seed in SEEDS:
        for arm in ("DP", "IID"):
            devices = [gpu for _, _, gpu, s, a, _, _ in rows if (s, a) == (seed, arm)]
            assert len(set(devices)) == len(devices)
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerows(rows)
