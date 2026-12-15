"""Check frozen versus partially trainable actors on held-out PPO states."""

import argparse
from pathlib import Path

import torch

from student import normalize, restore

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
root = parser.parse_args().root
x = torch.load(root / "data/valid.pt", weights_only=True, mmap=True, map_location="cpu")
torch.set_num_threads(2)
with torch.no_grad():
    for path in sorted(root.glob("h*-d[0-9]*-p*/checkpoint.pt")):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ck["config"]
        assert ck["update"] == cfg["steps"]
        states = x["states"][: cfg["history"], :64].transpose(0, 1).contiguous()
        obs = {"policy": states[:, -1], "critic": torch.zeros(len(states), 80)}
        cond = {"state": normalize(states, ck["mean"], ck["std"])}
        ref = None
        for suffix in dict.fromkeys([cfg["denoise"], 1, min(2, cfg["denoise"])]):
            actor = restore(ck, obs, "cpu", suffix).eval()
            torch.manual_seed(101)
            output = actor(cond, deterministic=True).trajectories
            assert output.shape == (len(states), cfg["plan"], 16)
            if ref is None:
                ref = output
            torch.testing.assert_close(output, ref)
            sample, logp = actor(cond, logprob_horizon=1)
            assert torch.isfinite(logp).all()
            for i in range(suffix):
                index = torch.full((len(states),), i, dtype=torch.long)
                p = actor.get_logprobs_subsample(
                    cond, sample.chains[:, i], sample.chains[:, i + 1], index
                )
                torch.testing.assert_close(p[:, :1], logp[:, i], atol=1e-4, rtol=1e-4)
        print(path.parent.name, "passed")
