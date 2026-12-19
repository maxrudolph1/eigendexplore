"""Build a matched 10M pretraining split for a directed hand pair."""
import argparse
import json
import os
from pathlib import Path
import time
from zipfile import is_zipfile

import numpy as np
import torch

from cross_hand import Chains
from wuji_pretrain import convert


def build(root, source, target, variant, workers):
    fingers = 4 if "allegro" in (source, target) else 5
    def load(hand):
        names = json.loads((root / hand / "joints.json").read_text())
        return Chains(hand, os.environ[hand.upper()+"_URDF"], names, fingers)
    src, dst = load(source), load(target)
    teacher = Path(os.environ[source.upper()+"_TEACHER"])
    penalty = {"palm": 0., "joint": 12.}[variant]
    out = root / f"{source}-{target}" / variant / "data"
    out.mkdir(parents=True, exist_ok=True)
    n = len(dst.names)
    records = []
    remaining = 10000000
    for i in range(-1, 10):
        stem = "valid" if i < 0 else f"train-{i}"
        raw = root / source / "source" / (stem+".npz")
        while not raw.exists() or not is_zipfile(raw):
            time.sleep(10)
        with np.load(raw) as d:
            done = d["done"]
            assert done.shape == ((256, 128) if i < 0 else (1024, 1024))
            budget = min(remaining, done.size - int(done[:-1].sum()))
        path = out / (stem+".pt")
        if not path.exists():
            tensors, meta = convert(src, dst, raw, teacher, workers, budget, penalty)
            torch.save(tensors, path.with_suffix(".tmp"))
            path.with_suffix(".json").write_text(json.dumps(meta, allow_nan=False, indent=2))
            path.with_suffix(".tmp").replace(path)
            del tensors
        meta = json.loads(path.with_suffix(".json").read_text())
        if i == -1:
            protocol = meta["ppo_training"]
        assert meta["ppo_training"] == protocol and meta["seed"] == (910 if i < 0 else 810+i)
        assert meta["source_joint_names"] == src.names and meta["joint_names"] == dst.names
        assert meta["usable"] == budget and meta["angle_prior_mm_per_rad"] == penalty
        data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        x, y, end = data["states"], data["actions"], data["done"]
        assert torch.equal(end, torch.from_numpy(done[:len(end)]))
        valid = torch.ones_like(end)
        valid[1:] = ~end[:-1]
        valid &= valid.flatten().cumsum(0).view_as(end) <= budget
        assert torch.equal(valid, data["valid"]) and valid.sum().item() == budget
        assert torch.equal(data["action_mask"], torch.from_numpy(dst.mask))
        assert torch.equal(x[1:, :, -n:], y[:-1]) and not x[0, :, -n:].any()
        assert x.shape[-1] == 2*n+18 and not x[..., n:n+18].any()
        assert (x.abs() <= 1).all() and (y.abs() <= 1).all()
        record = dict(file=path.name, **{k:meta[k] for k in (
            "seed","ticks","lanes","usable","state_gap_mae_mm","command_gap_mae_mm","largest_state_step_rad")})
        if i < 0:
            validation = record
        else:
            records.append(record)
            remaining -= budget
        print("Verified", record, "remaining", remaining, flush=True)
        del x, y, data
    assert not remaining
    manifest = dict(source=source, target=target, mapping=variant, usable=10000000,
                    action_mask=dst.mask.tolist(), training=records, validation=validation, ppo_training=protocol)
    tmp = out / "manifest.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, allow_nan=False))
    tmp.replace(out / "manifest.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("target")
    p.add_argument("variant", choices=("palm", "joint"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    build(Path(os.environ["OUT"]), args.source, args.target, args.variant, args.workers)
