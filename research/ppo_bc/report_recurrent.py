"""Join the matched recurrent BC evaluations and existing PPO teacher scores."""

import argparse
import json
from pathlib import Path
from statistics import mean

from summarize import write_table


def read(path):
    return json.loads(path.read_text())


def rows(root):
    reference = read(root / "lstm-d0/config.json")
    for name in ("teacher", "lstm-d0", "lstm-d1", "lstm-d2", "lstm-d4"):
        folder = root / name
        teacher = name == "teacher"
        validation = {}
        if not teacher:
            cfg = read(folder / "config.json")
            fit = json.loads((folder / "metrics.jsonl").read_text().splitlines()[-1])
            validation = read(folder / "validation.json")
            assert cfg == dict(reference, denoise=validation["depth"])
            assert fit["update"] == cfg["steps"]
            assert name == f"lstm-d{cfg['denoise']}"
        for seed in (303, 404, 505):
            prefix = "teacher" if teacher else "eval-k1"
            result = read(folder / f"{prefix}-s{seed}.json")
            assert (result["seed"], result["num_envs"], result["cap"]) == (seed, 1024, 480)
            metrics = result["metrics"]
            assert metrics["environment_steps"] == (1000734720 if teacher else 0)
            yield dict(
                policy=name,
                seed=seed,
                episodes=result["num_envs"],
                successes=round(result["num_envs"] * metrics["success_rate"]),
                valid_mae=validation.get("mae"),
                valid_mse=validation.get("mse"),
                **metrics,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    results = list(rows(args.root))
    write_table(args.root / "recurrent.csv", results)
    for name in dict.fromkeys(r["policy"] for r in results):
        group = [r for r in results if r["policy"] == name]
        print(
            name,
            sum(r["successes"] for r in group),
            *(
                mean(r[k] for r in group)
                for k in ("success_rate", "mean_episodic_return", "goals_per_episode")
            ),
        )
