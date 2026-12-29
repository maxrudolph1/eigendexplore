"""Collect the Allegro IID and Diffusion Posture comparison at update 10,000."""
import csv
import json
from pathlib import Path
import sys

import numpy as np


def read_score(old, study, scores, experiment, seed, arm, play):
    original = experiment == "E021"
    root = old if original else study / "allegro"
    ck = root / "core" / str(seed) / arm / "update-10000.pth"
    # The original evaluation grid already scored training seeds 101–104.
    if not original and seed < 105:
        path = study / "eval/allegro" / str(seed) / arm / "10000" / f"{play}.json"
        row = json.loads(path.read_text())
        assert (row["arm"], row["train_seed"], row["eval_seed"]) == (arm, seed, play)
        assert row["update"] == 10000 and row["fixed_play"] and row["deterministic"]
        assert row["action_ema"] == 0.1878 and row["success_limit"] == 30
        n = row["episodes"]
        metrics = row
    else:
        path = scores / experiment / str(seed) / arm / f"{play}.json"
        row = json.loads(path.read_text())
        assert row["seed"] == play and row["episode"] == "first"
        assert row["ppo_training"] is None and row["cap"] == 12000
        n = row["num_envs"]
        metrics = row["metrics"]
        assert metrics["capped_fraction"] == 0
    assert n == 1024 and row["hand"] == "allegro"
    assert Path(row["checkpoint"]).resolve() == ck.resolve() and ck.is_file()
    assert metrics["environment_steps"] == 491520000
    assert 0 <= metrics["goals_per_episode"] <= 30
    # The frozen actor receives 16 joints, object pose, goal pose, relative
    # rotation and the previous command. Physics can vary at the first step.
    obs = np.load(path.with_suffix(".initial.npy"))
    ref = np.load(study / "eval/allegro/101/DP/10000" / f"{play}.initial.npy")
    assert obs.shape == ref.shape == (1024, 50) and np.isfinite(obs).all()
    assert np.array_equal(obs[:, 23:30], ref[:, 23:30])
    return dict(study=experiment, arm=arm, seed=seed, eval_seed=play,
                episodes=n, goals_per_episode=metrics["goals_per_episode"],
                identical_initial_observations=int((obs == ref).all(axis=1).sum()))


def main(old, study, scores):
    rows = [read_score(old, study, scores, experiment, seed, arm, play)
            for experiment in ("E021", "E022")
            for arm in ("IID", "DP")
            for seed in range(101, 106) for play in (303, 404, 505)]
    writer = csv.DictWriter(sys.stdout, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
