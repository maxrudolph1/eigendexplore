"""Build a verified ten-million-label Wuji dataset while Allegro capture runs."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from allegro_to_wuji import SOURCE, TARGET
from cross_hand import Chains
from wuji_pretrain import convert


def verify(path, protocol, seed, remaining):
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["ppo_training"] != protocol or meta["seed"] != seed or meta["joint_names"] != TARGET:
        raise ValueError(f"Provenance mismatch in {path}")
    x, y = data["states"], data["actions"]
    shape = (meta["ticks"], meta["lanes"])
    assert x.shape == (*shape, 58) and y.shape == (*shape, 20)
    assert (x.abs() <= 1).all() and (y.abs() <= 1).all()
    assert torch.equal(x[1:, :, -20:], y[:-1]) and not x[0, :, -20:].any()
    assert not x[..., 20:38].any() and torch.equal(data["action_mask"], torch.arange(20) < 16)
    assert torch.equal(data["input_mask"], (torch.arange(58) < 20) | (torch.arange(58) >= 38))
    valid = torch.ones_like(data["done"])
    valid[1:] = ~data["done"][:-1]
    expected = valid & (valid.flatten().cumsum(0).reshape(shape) <= remaining)
    assert torch.equal(expected, data["valid"]) and expected.sum().item() == meta["usable"]
    return dict(file=path.name, **{k: meta[k] for k in (
        "seed", "ticks", "lanes", "usable", "state_gap_mae_mm", "command_gap_mae_mm")})


def build(args):
    src, dst = Chains("allegro", args.allegro, SOURCE, 4), Chains("wuji", args.wuji, TARGET, 4)
    protocol = json.loads(args.validation.with_suffix(".json").read_text())["ppo_training"]
    def check_angle(path):
        if json.loads(path.with_suffix(".json").read_text()).get("angle_prior_mm_per_rad", 0.) != args.angle_penalty:
            raise ValueError("Angle penalty mismatch")
    check_angle(args.validation)
    heldout = verify(args.validation, protocol, 910, 10_000_000)
    out = args.root / "train"
    out.mkdir(exist_ok=True)
    remaining = 10_000_000
    records = []
    for index in range(10):
        raw = args.root / "source" / f"train-{index}.npz"
        target = out / f"train-{index}.pt"
        while not raw.with_suffix(".ready").exists():
            time.sleep(5)
        with np.load(raw) as d:
            done = d["done"]
            assert done.shape == (1024, 1024)
            budget = min(remaining, done.size - int(done[:-1].sum()))
        if not target.exists():
            print("Mapping", raw.name, budget, time.ctime(), flush=True)
            tensors, meta = convert(src, dst, raw, args.checkpoint, args.workers, budget, args.angle_penalty)
            tmp = target.with_suffix(".tmp")
            torch.save(tensors, tmp)
            target.with_suffix(".json").write_text(json.dumps(meta, indent=2, allow_nan=False))
            tmp.replace(target)
            del tensors
        check_angle(target)
        record = verify(target, protocol, 810 + index, remaining)
        assert record["usable"] == budget
        records.append(record)
        remaining -= budget
        print("Verified", target.name, "remaining", remaining, time.ctime(), flush=True)
        if not remaining:
            break
    if remaining:
        raise RuntimeError(f"Need {remaining} more usable pairs")
    summary = dict(usable=sum(r["usable"] for r in records), training=records,
                   validation=heldout, ppo_training=protocol)
    (out / "manifest.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print("Complete", summary["usable"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("allegro", "wuji", "checkpoint", "root", "validation"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--angle-penalty", type=float, default=0.)
    build(parser.parse_args())
