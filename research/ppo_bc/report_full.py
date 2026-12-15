"""Validate complete first-episode scores for all PPO distillation checkpoints."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from summarize import write_table


def trials():
    yield "teacher", 1
    for depth in (0, 1, 2, 4):
        yield f"lstm-d{depth}", 1
    yield "h16-direct-p1", 1
    path = Path(__file__).resolve().parents[2] / "docs/ppo-distillation/scores.csv"
    with path.open() as f:
        yield from sorted({(r["student"], int(r["execute"])) for r in csv.DictReader(f)})


def read_score(path, name, k, seed):
    result = json.loads(path.read_text())
    m = result["metrics"]
    teacher = name == "teacher"
    assert result["condition"] == ("joint_absolute" if teacher else name), path
    assert result["seed"] == seed and result["num_envs"] == 1024, path
    assert result["cap"] == 12000 and m["capped_fraction"] == 0, path
    assert m["environment_steps"] == (1000734720 if teacher else 0), path
    assert teacher or result["execute"] == k, path
    assert all(map(math.isfinite, m.values())), path
    assert math.isclose(m["goals_per_episode"] * 250, m["episode_cumulative/reach_goal_rew"]), path
    total = sum(v for key, v in m.items() if key.startswith("episode_cumulative/"))
    assert math.isclose(total, m["mean_episodic_return"], rel_tol=1e-5, abs_tol=1e-3), path
    return dict(
        policy=name,
        execute=k,
        seed=seed,
        episodes=1024,
        successes=round(m["success_rate"] * 1024),
        **m,
    )


def report(root, teacher, partial):
    results, table = [], []
    for name, k in trials():
        group = []
        for seed in (303, 404, 505):
            path = (
                teacher / f"{seed}.json"
                if name == "teacher"
                else root / name / f"full-k{k}-s{seed}.json"
            )
            if partial and not path.exists():
                continue
            group.append(read_score(path, name, k, seed))
        results.extend(group)
        if len(group) != 3:
            continue
        metrics = {
            key: mean(r[key] for r in group)
            for key in (
                "mean_episodic_return",
                "goals_per_episode",
                "mean_episode_length",
                "success_rate",
            )
        }
        table.append(
            dict(
                policy=name,
                execute=k,
                episodes=3072,
                successes=sum(r["successes"] for r in group),
                **metrics,
            )
        )
        print(name, k, *(round(x, 4) for x in metrics.values()))
    print(len(results) - 3, "student evaluations validated")
    if not partial:
        assert len(table) == 27 and len(results) == 81
        write_table(root / "full-seeds.csv", results)
        write_table(root / "full-summary.csv", table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("teacher", type=Path, help="Directory with full teacher results named SEED.json")
    p.add_argument("--partial", action="store_true", help="Check progress without writing tables")
    args = p.parse_args()
    report(args.root, args.teacher, args.partial)
