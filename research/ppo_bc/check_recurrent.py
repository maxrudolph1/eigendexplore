"""Verify PPO architecture, memory handling and held-out action errors."""

import argparse
import json
from pathlib import Path

import torch

from recurrent import Actor, RecurrentStudent, Streams
from student import normalize


@torch.no_grad()
def check(root, teacher, depths):
    device = "cuda:0"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    split = root / "data/valid.pt"
    carry = bool(json.loads(split.with_suffix(".json").read_text()).get("ppo_training"))
    data = torch.load(split, weights_only=True, map_location=device)
    weights = torch.load(teacher, weights_only=False, map_location="cpu")["model"]
    state = {k.split("_orig_mod.")[-1]: v for k, v in weights.items()}
    actor = Actor(data["actions"].shape[-1]).to(device).eval()
    actor.load_state_dict(
        {
            k: state["a2c_network." + ("rnn." if k.startswith("rnn.") else "") + k]
            for k in actor.state_dict()
        }
    )
    mean = state["running_mean_std.running_mean"].float().to(device)
    std = (state["running_mean_std.running_var"].float() + 1e-5).sqrt().to(device)
    done = data["terminated"] | data["timeout"]
    valid = torch.ones_like(done)
    valid[1:] = ~done[:-1]
    memory = None
    outputs = []
    for x, end in zip(data["states"], done):
        z, memory = actor.encode(normalize(x, mean, std)[None], memory)
        outputs.append(actor(None, None, {"state": z})[:, 0].clamp(-1, 1))
        if not carry:
            memory = tuple(m.masked_fill(end[None, :, None], 0) for m in memory)
    replay = torch.stack(outputs)
    err = (replay - data["actions"]).abs()
    print("teacher replay MAE/max", err.mean().item(), err.max().item())
    assert err.mean() < 1e-4
    streams = Streams([split], device, 16, carry=carry)
    lanes = torch.arange(1024, device=device)
    for _ in range(80):
        start = streams.cursor.clone()
        z, y, mask = streams.advance(actor, lanes, mean, std)
        pred = actor(None, None, {"state": z}).view_as(y).clamp(-1, 1)
        t = (start + streams.offset).clamp_max(len(done) - 1)
        expected = valid[t, lanes] & (start + streams.offset < len(done))
        if not carry:
            expected[1:] &= ~done[t[:-1], lanes].cummax(0).values
        assert torch.equal(mask, expected)
        torch.testing.assert_close(pred[mask], replay[t, lanes][mask], rtol=0, atol=1e-3)
    print("PPO weights and stream checks passed")
    for depth in depths:
        dest = root / f"lstm-d{depth}"
        ck = torch.load(dest / "checkpoint.pt", map_location="cpu", weights_only=True)
        assert ck["update"] == ck["config"]["steps"]
        torch.manual_seed(654)
        student = RecurrentStudent(ck, {"policy": data["states"][0]}, device, 1)
        errors = []
        for x, y, end in zip(data["states"], data["actions"], done):
            obs = {"policy": x}
            student.observe(obs)
            errors.append(student(obs)[:, 0] - y)
            if not carry:
                student.memory = tuple(m.masked_fill(end[None, :, None], 0) for m in student.memory)
        error = torch.stack(errors)[valid]
        row = {
            "depth": depth,
            "count": len(error),
            "mae": error.abs().mean().item(),
            "mse": error.square().mean().item(),
        }
        print(row)
        (dest / "validation.json").write_text(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("teacher", type=Path)
    p.add_argument("--depths", type=int, nargs="+", default=[0, 1, 2, 4])
    args = p.parse_args()
    check(args.root, args.teacher, args.depths)
