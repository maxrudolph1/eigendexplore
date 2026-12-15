"""Join completed BC fit and simulator evaluation records."""

import argparse
import csv
import json
from pathlib import Path


def scores(root, pattern="h*-d[0-9]*-p*"):
    for f in sorted(root.glob(f"{pattern}/eval-k*-s*.json")):
        cfg = json.loads((f.parent / "config.json").read_text())
        fit = json.loads((f.parent / "metrics.jsonl").read_text().splitlines()[-1])
        result = json.loads(f.read_text())
        if fit["update"] != cfg["steps"]:
            raise ValueError("Incomplete fit")
        row = {
            "student": f.parent.name,
            "history": cfg["history"],
            "denoise": cfg["denoise"],
            "plan": cfg["plan"],
            "execute": result["execute"],
            "train_seed": cfg["seed"],
            "eval_seed": result["seed"],
            "episodes": result["num_envs"],
            "successes": round(result["num_envs"] * result["metrics"]["success_rate"]),
        }
        row.update(fit)
        row.update(result["metrics"])
        for key, path in [
            ("train_url", f.parent / "wandb-url.txt"),
            ("eval_url", f.with_suffix(".url")),
        ]:
            row[key] = path.read_text().strip() if path.exists() else ""
        yield row


def followup(root):
    """Report the matched 16-frame, single-target comparison separately."""
    for name in ("teacher", "h16-d1-p1", "h16-d2-p1", "h16-d4-p1"):
        prefix = "teacher" if name == "teacher" else "eval-k1"
        for seed in (303, 404, 505):
            f = root / name / f"{prefix}-s{seed}.json"
            result = json.loads(f.read_text())
            if result["seed"] != seed or result["num_envs"] != 1024:
                raise ValueError(f"Inconsistent follow-up evaluation in {f}")
            yield {
                "policy": name,
                "seed": seed,
                "episodes": result["num_envs"],
                "successes": round(result["num_envs"] * result["metrics"]["success_rate"]),
                **result["metrics"],
                "url": f.with_suffix(".url").read_text().strip(),
            }


def write_table(path, rows):
    with path.open("w") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--followup", action="store_true", help="Also export the matched repeats")
    args = parser.parse_args()
    rows = list(scores(args.root))
    direct = list(scores(args.root, "h*-direct-p*"))
    if not rows and not direct:
        raise SystemExit("No completed evaluations")
    if rows:
        write_table(args.root / "scores.csv", rows)
    if direct:
        write_table(args.root / "direct.csv", direct)
    if args.followup:
        write_table(args.root / "followup.csv", list(followup(args.root)))
    print("student  K  seed  first MAE  successes  return  goals/episode")
    for r in rows + direct:
        print(
            r["student"],
            r["execute"],
            r["eval_seed"],
            round(r["first_mae"], 4),
            r["successes"],
            round(r["mean_episodic_return"], 2),
            round(r["goals_per_episode"], 3),
        )
