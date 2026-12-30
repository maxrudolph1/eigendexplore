"""Read and validate a trusted Allegro trial, including the saved optimizer rates."""

import json
import math
import sys
from pathlib import Path

from plan import PLAY, STOP


def checkpoint(run, n):
    import torch

    state = torch.load(run / f"update-{n}.pth", map_location="cpu", weights_only=False, mmap=True)
    assert state["epoch"] == n and state["frame"] == n * 49152
    return state


def training(run, seed, arm, horizon, stop=STOP):
    import torch

    torch.set_num_threads(2)
    p = json.loads((run / "protocol.json").read_text())
    assert (p["seed"], p["arm"], p["updates"], p["schedule_updates"]) == (seed, arm, stop, horizon)
    assert p["identity"]["num_envs"] == 3072 and p["hand"] == "allegro" and p["resume"] is None
    assert p["replica_step"] == 88000 and p["dppo"].startswith("fb6c91f")
    assert p["identity"]["host_commit"].startswith("aeed298")
    assert p["identity"]["study"]["method"] == (
        "eigendexplore" if arm == "EigenDExplore" else "joint_absolute"
    )
    assert p["command"].count("max_iterations=" + str(horizon)) == 1
    assert int((run / "complete").read_text()) == stop
    assert 0 <= float((run / "ratio-error").read_text()) <= 1e-4
    progress = [json.loads(line) for line in (run / "progress.jsonl").read_text().splitlines()]
    assert [r["update"] for r in progress] == [1, 2] + list(range(20, stop + 1, 20))
    assert all(math.isfinite(v) for r in progress for v in r.values())
    assert all(r["fallback"] == 0 and r["collection_fps"] > 0 for r in progress)
    rows = [json.loads(line) for line in (run / "performance.jsonl").read_text().splitlines()]
    expected = list(range(20, stop + 1, 20)) if stop >= 20 else [stop]
    assert [r["environment_steps"] for r in rows] == [n * 49152 for n in expected]
    assert all(
        (r["goals_per_episode"] is None and r["episodes"] == 0)
        or (
            r["episodes"] > 0
            and 0 <= r["goals_per_episode"] <= 50
            and math.isclose(r["goals_per_episode"], r["episode_cumulative/reach_goal_rew"] / 250)
        )
        for r in rows
    )
    initial = checkpoint(run, 0)
    for n in sorted(set(range(1000, stop + 1, 1000)) | {stop}):
        ck = checkpoint(run, n)
        expected = 1e-6 + (1e-4 - 1e-6) * (1 - n / horizon)
        assert math.isclose(ck["optimizer"]["param_groups"][0]["lr"], expected)
        assert ck["assymetric_vf_optimizer"]["param_groups"][0]["lr"] == 5e-5
    assert all(torch.isfinite(v).all() for v in ck["model"].values())
    key = "a2c_network.mu.weight"
    assert not torch.equal(ck["model"][key], initial["model"][key])


def compare_start(runs):
    import torch

    torch.set_num_threads(2)

    def body(model):
        return {k: v for k, v in model.items() if "eigendexplore" not in k}

    ref = checkpoint(runs[0], 0)
    for run in runs[1:]:
        now = checkpoint(run, 0)
        torch.testing.assert_close(body(now["model"]), body(ref["model"]), atol=0, rtol=0)
        torch.testing.assert_close(now["assymetric_vf_nets"], ref["assymetric_vf_nets"], atol=0, rtol=0)


def play_batch(path, ck, seed, n=STOP):
    result = json.loads(path.read_text())
    assert result["seed"] == seed and result["hand"] == "allegro"
    assert result["episode"] == "first" and result["ppo_training"] is None
    assert result["cap"] == 12000 and result["num_envs"] == 1024
    assert path.with_suffix(".initial.npy").stat().st_size > 0
    assert Path(result["checkpoint"]).samefile(ck)
    metrics = result["metrics"]
    assert metrics["environment_steps"] == n * 49152 and metrics["capped_fraction"] == 0
    assert 0 <= metrics["goals_per_episode"] <= 30
    return result["num_envs"], metrics["goals_per_episode"]


def evaluation(run, scores):
    batches = [play_batch(scores / f"{s}.json", run / f"update-{STOP}.pth", s) for s in PLAY]
    return sum(n * v for n, v in batches) / sum(n for n, v in batches)


if __name__ == "__main__":
    mode, folder, *args = sys.argv[1:]
    if mode == "train":
        training(Path(folder), int(args[0]), args[1], int(args[2]))
    elif mode == "play":
        evaluation(Path(folder), Path(args[0]))
    elif mode == "starts":
        compare_start([Path(folder)] + list(map(Path, args)))
    else:
        raise ValueError(mode)
