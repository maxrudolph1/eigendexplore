"""Refresh a self-contained view of the shared evaluation and native training summaries."""
import csv
import datetime
import json
import sys
import time
from pathlib import Path

from track_1b import CONTROLS, controls, diffusion, performance
from performance import INTERVAL as BLOCK


def blocks(reader, control):
    batch = []
    for row in reader:
        if row is None:
            yield None
            continue
        batch.append(row)
        if row["environment_steps"] % BLOCK:
            continue
        if control:
            # Equal weight per observed PPO epoch. The native means are rolling estimates.
            if len(batch) == 20 and all({"mean_episodic_return", "mean_episode_length",
                    "episode_cumulative/reach_goal_rew"} <= item.keys() for item in batch):
                def avg(key):
                    return sum(item[key] for item in batch) / 20
                yield dict(environment_steps=row["environment_steps"],
                           mean_episodic_return=avg("mean_episodic_return"),
                           mean_episode_length=avg("mean_episode_length"),
                           goals_per_episode=avg("episode_cumulative/reach_goal_rew") / 250)
        elif row["episodes"]:
            yield {k: row[k] for k in ("environment_steps", "mean_episodic_return",
                                        "mean_episode_length", "goals_per_episode")}
        batch = []


def write(folder, series):
    scores = {}
    for p in sorted((folder / "results").glob("*.json")):
        item = json.loads(p.read_text())
        scores.setdefault(item["condition"], []).append(item["metrics"])
    for rows in scores.values():
        rows.sort(key=lambda row: row["environment_steps"])
    measured = {name for name in series if (folder.parent / name / "performance.jsonl").exists()}
    fields = ["environment_steps", "mean_episodic_return", "mean_episode_length", "goals_per_episode"]
    if measured and len(measured) == len(series):
        sample = next((rows[0] for rows in series.values() if rows), {})
        fields.extend(k for k in sample if k not in fields)
    tmp = folder / "training.tmp"
    with tmp.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=["condition", *fields], extrasaction="ignore")
        writer.writeheader()
        for name, rows in series.items():
            writer.writerows(dict(condition=name, **row) for row in rows)
    tmp.replace(folder / "training.csv")
    template = Path(__file__).with_name("comparison_1b.html").read_text()
    if measured and len(measured) != len(series):
        series = {name: [{k: r[k] for k in fields} for r in rows] for name, rows in series.items()}
    tmp = folder / "report.tmp"
    tmp.write_text(template.replace("__DATA__", json.dumps([scores, series], allow_nan=False))
                   .replace("__TIME__", datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")))
    tmp.replace(folder / "report.html")
    return sum(1 for rows in scores.values() if rows[-1]["environment_steps"] == 1000734720)


def main(root):
    readers, series = {}, {}
    while True:
        for path in root.glob("*/performance.jsonl"):
            if path.parent.name not in readers:
                readers[path.parent.name] = performance(path.parent)
        for path in root.glob("*-ft*/metrics.jsonl"):
            if path.parent.name not in readers:
                readers[path.parent.name] = blocks(diffusion(path.parent), False)
        for name in CONTROLS:
            event = next((root / name).glob("*/summaries/events.out.tfevents.*"), None)
            if event and name not in readers:
                readers[name] = blocks(controls(event), True)
        for name, reader in readers.items():
            series.setdefault(name, []).extend(iter(lambda: next(reader), None))
        if write(root / "evaluation", series) == 12:
            return
        time.sleep(60)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
