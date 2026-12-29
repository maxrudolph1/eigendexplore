"""Collect paired training and evaluation results from the frozen study directory."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

import torch
import yaml

from study import (ARMS, FRESH, HORIZONS, PLAY, STOP, check_play, compare_initial, load,
                   location, tasks)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from allegro_dynamics import series


def write(path, rows):
    if not rows:
        return
    temp = path.with_suffix(".partial")
    with temp.open("w") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def endpoint(scores, seed):
    a, b = (scores[seed, "DP", h] for h in HORIZONS)
    c, d = (scores[seed, "IID", h] for h in HORIZONS)
    return dict(seed=seed, cohort="fresh" if seed in FRESH else "repeat",
                DP_20360=a, DP_40691=b, IID_20360=c, IID_40691=d,
                DP_change=b-a, IID_change=d-c, margin_20360=a-c, margin_40691=b-d,
                change_in_margin=(b-d)-(a-c))


def contrasts(name, scores):
    print(name, "mean poses per episode")
    rows = []
    for s in sorted({key[0] for key in scores}):
        if all(scores.get((s, a, h)) is not None for a in ARMS for h in HORIZONS):
            rows.append(endpoint(scores, s))
    sample = [r for r in rows if r["cohort"] == "fresh"]
    print("Matched fresh seeds", [r["seed"] for r in sample])
    if len(sample) == len(FRESH):
        for field in list(sample[0])[2:]:
            xs = [r[field] for r in sample]
            radius = 2.776445105 * stdev(xs) / math.sqrt(len(xs))
            m = mean(xs)
            print(field, f"{m:+.4f} [{m-radius:+.4f}, {m+radius:+.4f}]")
        print("Change in margin omitting each fresh seed in order",
              [round(mean(r["change_in_margin"] for r in sample if r["seed"] != s), 4) for s in FRESH])
    return [dict(metric=name, **r) for r in rows]


def crossing(windows, threshold):
    for current, following in zip(windows, windows[1:]):
        pair = [r["goals_per_episode"] for r in (current, following)]
        if None not in pair and min(pair) >= threshold:
            return current["update"]
    return None


def prior_scores(root):
    # Each archived evaluation batch had exactly 1,024 completed episodes.
    by_study = dict(zip(("E021", "E022"), HORIZONS))
    with (root / "fixed-10000.csv").open() as f:
        fixed = list(csv.DictReader(f))
    assert len(fixed) == 60 and all(int(r["episodes"]) == 1024 for r in fixed)
    result = {}
    for row in fixed:
        key = (int(row["seed"]), row["arm"], by_study[row["study"]])
        result.setdefault(key, []).append(float(row["goals_per_episode"]))
    assert all(len(x) == 3 for x in result.values())
    with (root / "allegro-training.csv").open() as f:
        training = {(int(r["seed"]), r["arm"], by_study[r["study"]]): float(r["goals_per_episode"])
                    for r in csv.DictReader(f) if int(r["update"]) == STOP and r["arm"] in ARMS}
    return {"fixed_10000": {k: mean(v) for k, v in result.items()}, "train_10000": training}


def gather(root):
    torch.set_num_threads(1)
    prior = prior_scores(root)
    plan = list(tasks())
    assert (root / "plan/tasks.tsv").read_text().splitlines() == ["\t".join(map(str, x)) for x in plan]
    job = (root / "core-job").read_text().strip()
    preset = root / "code/src/action_bench/presets/dextreme.yaml"
    ranges = yaml.safe_load(preset.read_text())["play_adr_ranges"]
    train, fixed, paired, repeats, onset = [], [], [], [], []
    outcomes = {k: {} for k in ("fixed_10000", "train_10000", "train_4000")}
    initial = {}
    for idx, key in enumerate(plan):
        seed, arm, horizon = key
        run = location(root, "core", *key)
        scores = location(root, "scores", *key)
        if not (run / "complete").exists():
            print("Missing training", idx, key)
            continue
        state = load(run, 0, horizon)
        if seed in initial:
            compare_initial(initial[seed], state)
        else:
            initial[seed] = state
        log = root / "logs" / f"core-{job}_{idx}.log"
        windows = list(series("decay", seed, arm, run, log, horizon, STOP, ranges))
        onset.append(dict(seed=seed, arm=arm, horizon=horizon, first_one=crossing(windows, 1),
                          first_five=crossing(windows, 5), first_adr_change=windows[0]["first_adr_change"]))
        prog = {r["update"]: r for r in map(json.loads, (run / "progress.jsonl").read_text().splitlines())}
        for win in windows:
            u = win["update"]
            win["horizon"] = horizon
            win["sampled_kl"] = mean(prog[k]["kl"] for k in range(u-180, u+1, 20))
            train.append(win)
            if u in (4000, STOP):
                outcomes[f"train_{u}"][key] = win["goals_per_episode"]
        if not (scores / "verified").is_file():
            print("Missing fixed play", idx, key)
            continue
        batches = []
        for play in PLAY:
            data = json.loads((scores / f"{play}.json").read_text())
            check_play(run, data, play)
            value = data["metrics"]["goals_per_episode"]
            batches.append((data["num_envs"], value))
            fixed.append(dict(seed=seed, arm=arm, horizon=horizon, eval_seed=play,
                              episodes=data["num_envs"], goals_per_episode=value))
        outcomes["fixed_10000"][key] = sum(n*x for n, x in batches) / sum(n for n, x in batches)
    for name, values in outcomes.items():
        paired.extend(contrasts(name, values))
        for k, value in values.items():
            if name in prior and k[0] not in FRESH and value is not None:
                old = prior[name][k]
                repeats.append(dict(metric=name, seed=k[0], arm=k[1], horizon=k[2],
                                    archived=old, repeat=value, change=value-old))
    out = root / "results"
    out.mkdir(exist_ok=True)
    for name, rows in (("training", train), ("evaluation", fixed), ("paired", paired),
                       ("repeats", repeats), ("onset", onset)):
        write(out / f"{name}.csv", rows)
    print("Training windows", len(train), "fixed-play batches", len(fixed))
    if len(fixed) != len(plan) * len(PLAY):
        raise SystemExit("Incomplete comparison. Inspect status.py and the per-task logs.")


if __name__ == "__main__":
    gather(Path(__file__).resolve().parent)
