"""Extract equally spaced training windows from the independent six-arm LS6 study."""

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean


def rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.endswith("\n")]


def windows(folder, stop, repeat=False):
    cfg = json.loads((folder / "protocol.json").read_text())
    assert cfg["identity"]["num_envs"] == 3072
    assert cfg["identity"]["study"]["hand"] == "allegro"
    assert cfg["seed"] == (101 if repeat else int(folder.parent.name)) and cfg["arm"] == folder.name
    assert cfg["replica_step"] == 88000
    horizon = 20360 if repeat else 40700
    assert "max_iterations=" + str(horizon) in cfg["command"]
    assert not cfg.get("resume") and not cfg.get("resuming")
    if not repeat:
        assert len(cfg["jobs"]) == 1
    perf = rows(folder / "performance.jsonl")[: stop // 20]
    prog = rows(folder / "progress.jsonl")[: stop // 20 + 2]
    assert [r["environment_steps"] for r in perf] == [i * 49152 for i in range(20, stop + 1, 20)]
    assert [r["update"] for r in prog] == [1, 2] + list(range(20, stop + 1, 20))
    assert all(r["fallback"] == 0 for r in prog)
    assert stop % 200 == 0
    for i in range(0, stop // 20, 10):
        batch = perf[i : i + 10]
        n = sum(r["episodes"] for r in batch)
        s = sum(r["episodes"] * r["goals_per_episode"] for r in batch if r["episodes"])
        points = prog[i + 2 : i + 12] if i else prog[:12]
        sizes = [20] * 10 if i else [1, 1, 18] + [20] * 9

        yield (
            cfg["seed"],
            cfg["arm"],
            horizon,
            (i + 10) * 20,
            n,
            s / n if n else None,
            sum(r["clipping"] * k for r, k in zip(points, sizes)) / 200,
            (sum(r["smoothed_rms"] ** 2 * k for r, k in zip(points, sizes)) / 200) ** 0.5,
            mean(r["kl"] for r in prog[i + 2 : i + 12]),
        )


def table(folders, stop, repeat=False):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "seed",
            "arm",
            "horizon",
            "update",
            "episodes",
            "goals_per_episode",
            "clipping",
            "smoothed_rms",
            "kl",
        )
    )
    for folder in folders:
        writer.writerows(windows(folder, stop, repeat))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--repeat-stop", type=int)
    args = parser.parse_args()
    if args.repeat_stop:
        table([args.study / "DP", args.study / "IID"], args.repeat_stop, True)
        sys.exit(0)
    core = args.study / "core"
    folders = sorted(p.parent for p in core.glob("*/*/protocol.json"))
    assert len(folders) == 30
    assert {int(f.parent.name) for f in folders} == {106, 108, 109, 110, 111}
    assert all(
        {f.name for f in folders if f.parent == p} == {"DP", "DT", "P", "T", "IID", "EigenDExplore"}
        for p in {f.parent for f in folders}
    )
    # The slowest trial reached 9,320. Keep the last complete common window.
    table(folders, 9200)
