"""Pretrain a four-step hand actor on complete retargeted lane histories."""
import argparse
import json
from pathlib import Path

import torch

from budgets import BudgetStreams
from recurrent import Policy, fit


def prepare(data, device):
    manifest = json.loads((data / "manifest.json").read_text())
    rows, lengths = [], []
    for index, record in enumerate(manifest["training"]):
        path = data / record["file"]
        meta = json.loads(path.with_suffix(".json").read_text())
        signature = (meta["joint_names"], meta.get("angle_prior_mm_per_rad", 0.), meta["hz"])
        if not index:
            expected = signature
        if (signature != expected or meta["seed"] != 810 + index
                or meta["ppo_training"] != manifest["ppo_training"]):
            raise ValueError(path)
        shard = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        n = len(meta["joint_names"])
        mask = torch.tensor(manifest["action_mask"]) if "action_mask" in manifest else torch.arange(20) < 16
        fields = torch.arange(2*n + 18)
        if (mask.shape != (n,) or not mask.any() or not torch.equal(shard["action_mask"], mask)
                or shard["actions"].shape[-1] != n or shard["states"].shape[-1] != 2*n+18
                or not torch.equal(shard["input_mask"], (fields < n) | (fields >= n+18))
                or int(shard["valid"].sum()) != record["usable"]):
            raise ValueError(path)
        ticks, lanes = shard["valid"].shape
        lengths.extend([ticks] * lanes)
        rows.append(shard)
    if len(rows) != 10 or sum(r["usable"] for r in manifest["training"]) != 10_000_000:
        raise ValueError("Expected ten million labels")
    streams = BudgetStreams.__new__(BudgetStreams)
    def gather(key):
        return torch.cat([r[key].transpose(0, 1).flatten(0, 1) for r in rows]).to(device)
    streams.x, streams.y, streams.labels = map(gather, ("states", "actions", "valid"))
    lengths = torch.tensor(lengths)
    ends = lengths.cumsum(0)
    streams.intervals = torch.stack((ends - lengths, ends), 1)[torch.randperm(len(ends))]
    start, stop = streams.intervals.T
    streams.initialize(start, stop - start, device, 16, 128)
    return streams, shard["action_mask"].to(device), expected


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--low", type=int, required=True, choices=range(4))
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    args.samples = 10_000_000
    torch.manual_seed(101)
    torch.backends.cuda.matmul.allow_tf32 = True
    streams, mask, (names, penalty, hz) = prepare(args.data, args.device)
    std, mean = torch.std_mean(streams.x[streams.labels], dim=0)
    std.clamp_min_(1e-4)
    n = len(names)
    if streams.x[:, n:n+18].count_nonzero():
        raise ValueError("Missing task inputs must be zero")
    policy = Policy(4, args.device, n)
    cfg = dict(stage="pretrain", denoise=4, low=args.low, high=4, seed=101,
               steps=args.steps, batch=128, unroll=16, lr=3e-4, joint_names=names,
               hz=hz, angle_prior_mm_per_rad=penalty, supervised_joints=int(mask.sum()),
               train_seeds=list(range(810, 820)))
    manifest = json.loads((args.data / "manifest.json").read_text())
    if "source" in manifest:
        cfg.update(source_hand=manifest["source"], target_hand=manifest["target"], mapping=manifest["mapping"])
    fit(args, streams, policy, cfg, mean, std, mask)
