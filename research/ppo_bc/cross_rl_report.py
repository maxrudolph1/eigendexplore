"""Check complete DPPO rollouts and compare with matched target controls."""
import argparse
import csv
import json
import math
from pathlib import Path


def report(root, final):
    rows = {}
    for run in sorted((root / "runs").iterdir()):
        files = {f.name for f in run.iterdir()}
        if "complete" not in files:
            continue
        cfg = json.loads((run / "config.json").read_text())
        last = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])
        assert last["update"] == cfg["steps"] == 6144 and last["frames"] == 100663296
        assert cfg["seed"] == 101 and (run / "checkpoint.pt").stat().st_size > 0
        hand = cfg["hand"]
        row = dict(source=cfg["source_hand"], target=hand, mapping=cfg["mapping"], arm=cfg["arm"])
        counts, returns, success = [], [], []
        for seed in (303, 404, 505):
            result = json.loads((run / f"full-{seed}.json").read_text())
            assert result["seed"] == seed and result["hand"] == hand
            assert result["num_envs"] == 1024 and result["episode"] == "after_startup"
            assert result["cap"] == 26000 and result["ppo_training"] == cfg["ppo_training"]
            assert Path(result["checkpoint"]).samefile(run / "checkpoint.pt")
            m = result["metrics"]
            assert m["capped_fraction"] == 0 and all(math.isfinite(v) for v in m.values())
            n = round(m["goals_per_episode"] * 1024)
            assert math.isclose(250 * n, 1024 * m["episode_cumulative/reach_goal_rew"])
            row[f"poses_{seed}"] = n
            counts.append(n)
            returns.append(m["mean_episodic_return"])
            success.append(m["success_rate"])
        row.update(poses=sum(counts), mean_return=sum(returns)/3, success_rate=sum(success)/3)
        key = (hand, row["arm"], row["source"], row["mapping"])
        assert key not in rows
        rows[key] = row
    if final:
        hands = ("allegro", "wuji", "sharpa")
        expected = {(h, a, "none", "none") for h in hands for a in ("random", "target20", "target40")}
        expected.update((h, a, s, m) for h in hands for s in hands if h != s
                        for a in ("full", "high", "adapt") for m in ("joint", "palm"))
        assert set(rows) == expected
    for row in rows.values():
        for arm in ("random", "target20", "target40"):
            ref = rows.get((row["target"], arm, "none", "none"))
            row["vs_" + arm] = row["poses"] - ref["poses"] if ref else ""
    if rows:
        tmp = root / "rl-results.tmp"
        with tmp.open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(next(iter(rows.values()))), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows.values())
        tmp.replace(root / "rl-results.csv")
    print(len(rows), "of 45 policies evaluated")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    report(args.root, args.final)
