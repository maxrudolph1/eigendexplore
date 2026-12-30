"""Check the original training windows and export paired diagnostics from W&B.

Use an empty private cache or the files from an earlier read. No run is started.
Only the training series is read. E022 evaluation entries use different steps.
"""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PREFIX = {"E021": "priors-20261222-core", "E022": "cross_hand_rl_12262026-allegro"}
ARMS = ("DP", "IID", "P", "EigenDExplore")
SEEDS = range(101, 106)


def download(cache):
    import wandb

    cache.mkdir(exist_ok=True, parents=True)
    api = wandb.Api(timeout=90)
    for study, prefix in PREFIX.items():
        for seed in SEEDS:
            for arm in ARMS:
                name = f"{prefix}-{arm}-s{seed}"
                path = cache / (name + ".jsonl")
                if path.exists():
                    continue
                run = api.run("maxrudolph/human-priors/" + name)
                cfg = run.config
                assert (cfg["seed"], cfg["arm"], cfg["replica_step"]) == (seed, arm, 88000)
                assert cfg["schedule_updates"] == (20360 if study == "E021" else 40691)
                fields = [
                    "update",
                    "environment_steps",
                    "train/episodes",
                    "train/goals_per_episode",
                    "ppo/kl",
                    "ppo/clipping",
                    "ppo/smoothed_rms",
                    "ppo/fallback",
                ]
                rows = [{k: r.get(k) for k in fields} for r in run.scan_history(page_size=1000)]
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def trajectory(cache, study, arm, seed):
    prefix = PREFIX[study]
    path = cache / f"{prefix}-{arm}-s{seed}.jsonl"
    data = [json.loads(line) for line in path.read_text().splitlines()]
    stop = 10000 if study == "E021" else 29800
    raw = [r for r in data if r.get("ppo/kl") is not None and r["update"] <= stop]
    assert [r["update"] for r in raw] == [1, 2] + list(range(20, stop + 1, 20))
    assert all(r["environment_steps"] == 49152 * r["update"] for r in raw)
    assert all(r["ppo/fallback"] == 0 for r in raw)
    training = {}
    for n in range(200, stop + 1, 200):
        i = n // 20 - 10
        w = raw[i + 2 : i + 12]
        episodes = sum(r["train/episodes"] for r in w)
        assert episodes > 0
        weighted = sum(
            r["train/goals_per_episode"] * r["train/episodes"] for r in w if r["train/episodes"]
        )
        # The first two updates are reported separately for clipping and RMS.
        full = w if i else raw[:12]
        lengths = [20] * 10 if i else [1, 1, 18] + [20] * 9
        clip = sum(t * r["ppo/clipping"] for t, r in zip(lengths, full)) / 200
        rms = math.sqrt(sum(t * r["ppo/smoothed_rms"] ** 2 for t, r in zip(lengths, full)) / 200)
        # KL is sampled at the reported update, not pooled over episodes.
        training[n] = {
            "episodes": episodes,
            "goals_per_episode": weighted / episodes,
            "clipping": clip,
            "smoothed_rms": rms,
            "kl": mean(r["ppo/kl"] for r in w),
        }
    return training, raw[0]["ppo/clipping"]


def onset(curve, level):
    for n in range(200, max(curve), 200):
        if min(curve[k]["goals_per_episode"] for k in (n, n + 200)) >= level:
            return n
    return None


def export(cache, output):
    with (HERE.parent / "allegro-training.csv").open() as f:
        saved = {(r["study"], r["arm"], int(r["seed"]), int(r["update"])): r for r in csv.DictReader(f)}
    assert len(saved) == 2250
    rows = []
    for study in PREFIX:
        for arm in ARMS:
            for seed in SEEDS:
                curve, first = trajectory(cache, study, arm, seed)
                for update, w in curve.items():
                    key = study, arm, seed, update
                    if key in saved:
                        row = saved.pop(key)
                        assert int(row["episodes"]) == w["episodes"]
                        for field in ("goals_per_episode", "clipping", "smoothed_rms"):
                            assert math.isclose(
                                float(row[field]), w[field], rel_tol=1e-9, abs_tol=1e-12
                            ), (key, field)
                out = {"study": study, "arm": arm, "seed": seed, "first_clipping": first}
                for t in (0.01, 0.1, 1, 5):
                    out[f"onset_{t}"] = onset(curve, t)
                out["kl_8001_10000"] = mean(curve[u]["kl"] for u in range(8200, 10001, 200))
                for t in (800, 2000, 4000, 6000, 9000, 9200, 10000, 14000, 18000, 20000, 29800):
                    out[f"train_{t}"] = curve[t]["goals_per_episode"] if t in curve else None
                rows.append(out)
    assert not saved
    with output.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Reproduced all 2,250 stored training windows across 30 runs.")
    for study in PREFIX:
        for arm in ARMS:
            group = [r for r in rows if r["study"] == study and r["arm"] == arm]
            print(study, arm, "mean sampled KL", round(mean(r["kl_8001_10000"] for r in group), 6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        download(args.cache)
    export(args.cache, args.output)
