"""Check episode boundaries, simulator counts and equivalence across rank layouts."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import math
import torch
import torch.distributed as dist

from performance import INTERVAL, TERMS, Performance
from track_1b import performance


def fixture(folder, world, rank):
    # Four global lanes, with one episode crossing the first boundary.
    lanes = 4 // world
    sl = slice(rank * lanes, (rank + 1) * lanes)
    meter = Performance(folder, lanes, "cpu", interval=8)
    for t in range(4):
        parts = {name: torch.zeros(lanes) for name in TERMS}
        parts["rot_rew"] = torch.arange(1, 5, dtype=torch.float32)[sl]
        if t == 1:
            parts["reach_goal_rew"] = torch.tensor([250., 0., 0., 0.])[sl]
        ends = torch.tensor([t == 2, t == 1, False, t in (0, 3)])[sl]
        meter.add(sum(parts.values()), ends, {"episode_cumulative": parts})
    if rank == 0:
        a, b = [json.loads(line) for line in meter.path.read_text().splitlines()]
        assert a["episodes"] == 2 and a["mean_episodic_return"] == 4
        assert a["completed_goals"] == 0 and a["goals_per_1000_steps"] == 125
        assert b["episodes"] == 2 and b["mean_episodic_return"] == (253 + 12) / 2
        assert b["mean_episode_length"] == 3 and b["success_rate"] == 0.5
        assert b["completed_goals"] == 1 and b["goals_per_1000_steps"] == 0
        assert b["episode_cumulative/reach_goal_rew"] == 125


def check_runs(root):
    schema = None
    for folder in sorted(root.glob("*/performance.jsonl")):
        reader = performance(folder.parent)
        rows = list(iter(lambda: next(reader), None))
        assert [r["environment_steps"] for r in rows] == [INTERVAL, INTERVAL * 2]
        for row in rows:
            schema = schema or row.keys()
            assert schema == row.keys()
            terms = sum(row["episode_cumulative/" + k] for k in TERMS)
            assert abs(row["mean_episodic_return"] - terms) < 1e-4
            assert math.isclose(row["episode_cumulative/reach_goal_rew"], row["goals_per_episode"] * 250)
        native = folder.parent / "metrics.jsonl"
        if native.exists():
            original = [json.loads(line) for line in native.read_text().splitlines()]
            assert len(original) == len(rows)
            for raw, row in zip(original, rows):
                for k in ("environment_steps", "episodes"):
                    assert row[k] == raw[k]
                assert abs(raw["mean_step_reward"] - row["mean_step_reward"]) < 1e-5
                assert abs(raw["episode_return_sum"] / raw["episodes"] - row["mean_episodic_return"]) < 1e-4
                assert raw["episode_length_sum"] / raw["episodes"] == row["mean_episode_length"]
        print(folder.parent.name, "verified", len(rows), "windows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distributed", type=Path)
    parser.add_argument("--runs", type=Path)
    args = parser.parse_args()
    if args.distributed:
        dist.init_process_group("gloo")
        fixture(args.distributed, dist.get_world_size(), dist.get_rank())
        dist.destroy_process_group()
    else:
        with TemporaryDirectory() as folder:
            fixture(Path(folder), 1, 0)
    if args.runs:
        check_runs(args.runs)
