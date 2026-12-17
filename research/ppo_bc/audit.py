"""Audit completed shards without training on any held-out data."""

import argparse
import json
from pathlib import Path

import torch


def audit(path):
    meta = json.loads(path.with_suffix(".json").read_text())
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    states, actions = data["states"], data["actions"]
    shape = (meta["ticks"], meta["lanes"])
    n = len(meta["joint_names"])
    assert states.shape == (*shape, 2 * n + 18) and actions.shape == (*shape, n)
    assert meta["policy_fields"][-1] == "last_actions"
    assert meta["transitions"] == shape[0] * shape[1]
    done = data["terminated"] | data["timeout"]
    assert done.sum().item() == meta["done_ticks"]
    assert not (data["terminated"] & data["timeout"]).any()
    assert torch.isfinite(data["reward"]).all()
    for x, a in zip(states.split(128), actions.split(128)):
        assert torch.isfinite(x).all() and a.abs().max() <= 1
    # The host exposes the previous normalized command in the next observation.
    delta = (states[1:, :, -n:] - actions[:-1]).abs()
    assert delta.max() == 0, "Action labels shifted relative to observations"
    assert data["goal"].sum().item() == meta["goals"]
    return {
        "shard": path.name,
        "transitions": meta["transitions"],
        "last_action_mae": float(delta.mean()),
        "last_action_max": float(delta.max()),
        "goals": meta["goals"],
        "done_ticks": meta["done_ticks"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    args = p.parse_args()
    results = [audit(path) for path in sorted(args.data.glob("*.pt"))]
    assert len(results) == 4
    print(json.dumps(results, indent=2, allow_nan=False))
