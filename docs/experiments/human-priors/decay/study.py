"""Plan the matched Allegro decay comparison and check its archived inputs and outputs."""
import argparse
import json
import math
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np
import torch
import yaml

SEEDS = (106, 103, 107, 108, 105, 109, 110)
FRESH = (106, 107, 108, 109, 110)
HORIZONS = (20360, 40691)
ARMS = ("DP", "IID")
PLAY = (303, 404, 505)
STOP = 10000
FRAMES = 3072 * 16


def tasks():
    # Rotate assignment order within successive blocks to vary queue position.
    group = [("DP", 20360), ("IID", 40691), ("IID", 20360), ("DP", 40691)]
    for i, seed in enumerate(SEEDS):
        j = i % len(group)
        for arm, horizon in group[j:] + group[:j]:
            yield seed, arm, horizon


def location(root, stage, seed, arm, horizon):
    return root / stage / str(seed) / arm / str(horizon)


def protocol(run, seed, arm, horizon, stop, ref):
    p = json.loads((run / "protocol.json").read_text())
    assert (p["hand"], p["seed"], p["arm"]) == ("allegro", seed, arm)
    assert (p["updates"], p["schedule_updates"], p["resume"]) == (stop, horizon, None)
    assert Path(p["output"]) == run.resolve() and Path(p["plan"]).samefile(ref["plan"])
    assert p["identity"] == dict(ref["identity"], seed=seed, arm=arm)
    assert p["split"] == ref["split"] and p["replica_step"] == ref["replica_step"] == 88000
    assert p["dppo"] == ref["dppo"]
    expected = []
    for arg in ref["command"]:
        arg = arg.replace("-s103", f"-s{seed}")
        if arg.startswith("seed="):
            arg = f"seed={seed}"
        if arg.startswith("+train.params.config.train_dir="):
            arg = f"+train.params.config.train_dir={run.resolve()}"
        if arg.startswith("max_iterations="):
            arg = f"max_iterations={horizon}"
        expected.append(arg)
    assert p["command"] == expected, (run, p["command"], expected)


def reference(horizon, arm):
    source = Path(os.environ["O"]) if horizon == 20360 else Path(os.environ["S"]) / "allegro"
    return source / "core" / "103" / arm


def configuration(run):
    path, = (run / "runs").glob("*/config.yaml")
    return yaml.safe_load(path.read_text())


def plan(root):
    archive = Path(os.environ["S"])
    for f in ("ema.pt", "paired.npz", "fit.json", "validation.json"):
        assert (root / "inputs" / f).read_bytes() == (archive / "allegro" / f).read_bytes()
        assert (root / "inputs" / f).read_bytes() == (Path(os.environ["O"]) / f).read_bytes()
    for f in (archive / "code").rglob("*.py"):
        rel = f.relative_to(archive)
        if rel != Path("code/research/human_priors/launch.py"):
            assert f.read_bytes() == (root / rel).read_bytes(), rel
    entries = list(tasks())
    assert len(set(entries)) == len(entries) == 28
    for seed, arm, h in entries:
        trial = location(root, "plan/dry", seed, arm, h)
        for stage in ("core", "scores"):
            location(root, stage, seed, arm, h).parent.mkdir(parents=True, exist_ok=True)
        launch = root / "code/research/human_priors/launch.py"
        template = Path(os.environ["O"]) / "joint_absolute/launch.json"
        argv = [str(launch), str(template), str(trial), arm, str(seed), str(STOP),
                "--hand", "allegro", "--schedule-updates", str(h),
                "--paired", str(root / "inputs/paired.npz"), "--ema", str(root / "inputs/ema.pt")]
        cwd = Path.cwd()
        try:
            with patch.object(sys, "argv", argv), patch("os.execve") as launch_host:
                runpy.run_path(str(launch), run_name="__main__")
                launch_host.assert_called_once()
        finally:
            os.chdir(cwd)
        for source in HORIZONS:
            ref = json.loads((reference(source, arm) / "protocol.json").read_text())
            protocol(trial, seed, arm, h, STOP, ref)
    with (root / "plan/tasks.tsv").open("x") as out:
        for entry in entries:
            print(*entry, sep="\t", file=out)
    print("Checked 28 launch commands against both studies")


def load(run, update, horizon):
    ck = torch.load(run / f"update-{update}.pth", weights_only=False, mmap=True, map_location="cpu")
    assert ck["epoch"] == update and ck["frame"] == update * FRAMES
    rate = 1e-6 + (1e-4 - 1e-6) * (1 - update / horizon)
    assert math.isclose(ck["optimizer"]["param_groups"][0]["lr"], rate, rel_tol=1e-10)
    assert ck["assymetric_vf_optimizer"]["param_groups"][0]["lr"] == 5e-5
    return ck


def compare_initial(a, b):
    for part in ("optimizer", "assymetric_vf_optimizer", "env_state"):
        assert a[part] == b[part], part
    for part in ("model", "assymetric_vf_nets"):
        assert a[part].keys() == b[part].keys()
        for key, x in a[part].items():
            assert torch.equal(x, b[part][key]), (part, key)


def check_run(root, stage, seed, arm, horizon):
    stop = 2 if stage == "smoke" else STOP
    run = location(root, stage, seed, arm, horizon)
    baseline = reference(horizon, arm)
    ref = json.loads((baseline / "protocol.json").read_text())
    protocol(run, seed, arm, horizon, stop, ref)
    cfg = configuration(baseline)
    cfg["seed"] = seed
    for name in ("experiment", "full_experiment_name"):
        cfg[name] = cfg[name].replace("-s103", f"-s{seed}")
    cfg["train"]["params"]["config"]["train_dir"] = str(run)
    assert cfg == configuration(run), ("Hydra difference", run)
    assert int((run / "complete").read_text()) == stop
    assert float((run / "ratio-error").read_text()) <= 1e-4
    prog = list(map(json.loads, (run / "progress.jsonl").read_text().splitlines()))
    assert [r["update"] for r in prog] == [1, 2] + list(range(20, stop+1, 20))
    assert all(math.isfinite(v) for r in prog for v in r.values())
    initial = load(run, 0, horizon)
    if seed in (103, 105):
        old = baseline.parents[1] / str(seed) / arm
        compare_initial(initial, load(old, 0, horizon))
    end = load(run, stop, horizon)
    assert all(torch.isfinite(t).all() for t in end["model"].values())
    key = "a2c_network.mu.weight"
    assert not torch.equal(initial["model"][key], end["model"][key])
    assert (run / "coordinates.npz").read_bytes() == (baseline / "coordinates.npz").read_bytes()
    print("Verified", stage, seed, arm, horizon, "through", stop,
          "actor lr", end["optimizer"]["param_groups"][0]["lr"])
    return initial


def check_play(run, data, play):
    assert data["hand"] == "allegro" and Path(data["checkpoint"]) == run / "update-10000.pth"
    assert data["seed"] == play and data["num_envs"] == 1024
    assert data["ppo_training"] is None and data["episode"] == "first" and data["cap"] == 12000
    scores = data["metrics"]
    assert scores["capped_fraction"] == 0 and scores["environment_steps"] == STOP * FRAMES
    assert 0 <= scores["goals_per_episode"] <= 30


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "smoke", "training", "evaluation"))
    parser.add_argument("task", type=int, nargs="?")
    args = parser.parse_args()
    root = Path(os.environ["LR"]).resolve()
    torch.set_num_threads(1)
    if args.action == "plan":
        plan(root)
    elif args.action == "smoke":
        first = None
        for arm in ARMS:
            for h in HORIZONS:
                init = check_run(root, "smoke", 103, arm, h)
                if first is None:
                    first = init
                else:
                    compare_initial(first, init)
        print("All four smoke runs started identically")
    else:
        seed, arm, h = list(tasks())[args.task]
        if args.action == "training":
            check_run(root, "core", seed, arm, h)
        else:
            run = location(root, "core", seed, arm, h)
            dest = location(root, "scores", seed, arm, h)
            for play in PLAY:
                data = json.loads((dest / f"{play}.json").read_text())
                check_play(run, data, play)
                start = np.load(dest / f"{play}.initial.npy")
                assert start.shape == (1024, 50) and np.isfinite(start).all()
            print("Verified all three fixed-play batches", seed, arm, h)
