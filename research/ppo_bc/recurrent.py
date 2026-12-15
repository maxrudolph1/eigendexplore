"""Matched PPO action-mean architecture for recurrent direct and diffusion BC."""

import argparse
import json
import time
from pathlib import Path

import torch
from model.diffusion.diffusion import DiffusionModel
from torch import nn

from student import normalize


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.LSTM(50, 1024)
        self.layer_norm = nn.LayerNorm(1024)
        self.actor_mlp = nn.Sequential(
            nn.Linear(1024, 512), nn.ELU(), nn.Linear(512, 512), nn.ELU()
        )
        self.mu = nn.Linear(512, 16)

    def encode(self, states, memory):
        z, memory = self.rnn(states, memory)
        return self.layer_norm(z.flatten(0, 1)), memory

    def forward(self, x, t, cond):
        # Fixed additive conditioning keeps every layer identical to the PPO mean policy.
        z = cond["state"]
        if x is not None:
            offset = torch.cat((x[:, 0], cond["times"][t]), dim=1)
            z = torch.cat((z[:, :32] + offset, z[:, 32:]), dim=1)
        return self.mu(self.actor_mlp(z))[:, None]


class Policy:
    def __init__(self, depth, device):
        self.actor = Actor().to(device)
        self.depth = depth
        if depth:
            self.times = torch.eye(16, device=device)
            self.ddpm = DiffusionModel(
                self.actor,
                1,
                1024,
                16,
                denoising_steps=depth,
                predict_epsilon=False,
                denoised_clip_value=None,
                randn_clip_value=float("inf"),
                device=device,
            )

    def predict(self, z):
        if not self.depth:
            return self.actor(None, None, {"state": z})
        x = torch.randn(len(z), 1, 16, device=z.device)
        for i in reversed(range(self.depth)):
            t = torch.full((len(z),), i, device=z.device)
            mu, logvar = self.ddpm.p_mean_var(x, t, {"state": z, "times": self.times})
            std = (0.5 * logvar).exp().clamp_min(1e-3) if i else 0
            x = mu + std * torch.randn_like(x)
        return x

    def loss(self, z, y, valid):
        y = y.reshape(-1, 1, 16)
        if self.depth:
            t = torch.randint(self.depth, (len(z),), device=z.device)
            noisy = self.ddpm.q_sample(y, t, torch.randn_like(y))
            pred = self.actor(noisy, t, {"state": z, "times": self.times})
        else:
            pred = self.actor(None, None, {"state": z})
        error = (pred - y).square().mean((1, 2))
        return (error * valid.flatten()).sum() / valid.sum().clamp_min(1)


class RecurrentStudent:
    """First-episode scoring. Inactive lanes are masked by score_1b."""

    def __init__(self, ck, obs, device, execute):
        if ck["update"] != ck["config"]["steps"]:
            raise ValueError("Recurrent BC checkpoint is incomplete")
        if execute != 1 or obs["policy"].shape[-1] != 50:
            raise ValueError("Expected one target and 50 policy inputs")
        self.policy = Policy(ck["config"]["denoise"], device)
        self.policy.actor.load_state_dict(ck["actor"])
        self.policy.actor.eval()
        self.mean, self.std = ck["mean"].to(device), ck["std"].to(device)
        self.memory = None

    def observe(self, obs):
        x = normalize(obs["policy"], self.mean, self.std)
        self.z, self.memory = self.policy.actor.encode(x[None], self.memory)

    def __call__(self, obs):
        return self.policy.predict(self.z).clamp(-1, 1)


class Streams:
    """Advance truncated sequences in each lane, stopping at its first reset."""

    def __init__(self, paths, device, length):
        shards = [torch.load(p, weights_only=True, map_location=device) for p in paths]
        self.x = torch.cat([d["states"] for d in shards], 1)
        self.y = torch.cat([d["actions"] for d in shards], 1)
        self.done = torch.cat([d["terminated"] | d["timeout"] for d in shards], 1)
        self.ticks, self.lanes = self.done.shape
        self.offset = torch.arange(length, device=device)[:, None]
        self.cursor = torch.zeros(self.lanes, device=device, dtype=torch.long)
        self.memory = self.x.new_zeros(2, self.lanes, 1024)

    def advance(self, actor, lanes, mean, std):
        start = self.cursor[lanes]
        t = (start + self.offset).clamp_max(self.ticks - 1)
        end = self.done[t, lanes] | (t == self.ticks - 1)
        stop = torch.where(end, t + 1, self.ticks).amin(0)
        valid = start + self.offset < stop
        # The teacher resets memory immediately after done. Its first command
        # is ignored by the simulator, but that observation updates memory.
        valid[0] &= (start == 0) | ~self.done[start - 1, lanes]
        x = normalize(self.x[t, lanes], mean, std)
        h, c = self.memory[:, lanes].unbind()
        z, memory = actor.encode(x, (h[None].contiguous(), c[None].contiguous()))
        reset = start + len(self.offset) >= stop
        self.cursor[lanes] = torch.minimum(start + len(self.offset), stop) % self.ticks
        self.memory[:, lanes] = torch.cat(memory).detach().masked_fill(reset[None, :, None], 0)
        return z, self.y[t, lanes], valid


def train(args):
    device = "cuda:0"
    torch.manual_seed(101)
    torch.backends.cuda.matmul.allow_tf32 = True
    paths = sorted(args.data.glob("train-*.pt"))
    val = args.data / "valid.pt"
    meta = [json.loads(p.with_suffix(".json").read_text()) for p in paths + [val]]
    if [m["split"] for m in meta] != ["train"] * 3 + ["valid"]:
        raise ValueError("Invalid training or validation split")
    if [m["seed"] for m in meta] != [810, 811, 812, 910]:
        raise ValueError("Expected original demonstration splits")
    for key in ("sha256", "joint_names", "policy_fields", "hz", "schema"):
        if any(m[key] != meta[0][key] for m in meta):
            raise ValueError(key)
    streams = Streams(paths, device, 16)
    std, mean = torch.std_mean(streams.x, dim=(0, 1))
    std.clamp_min_(1e-4)
    policy = Policy(args.denoise, device)
    actor = policy.actor
    cfg = dict(
        architecture="ppo_lstm",
        denoise=args.denoise,
        plan=1,
        seed=101,
        steps=args.steps,
        batch=128,
        unroll=16,
        lr=3e-4,
        train_seeds=[810, 811, 812],
        valid_seed=910,
        parameters=sum(p.numel() for p in actor.parameters()),
        **{k: meta[0][k] for k in ("teacher", "sha256", "joint_names", "policy_fields", "hz")},
    )
    args.out.mkdir(exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    opt = torch.optim.AdamW(actor.parameters(), lr=cfg["lr"], fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=3e-5)
    rng = torch.Generator(device=device).manual_seed(101)
    started = time.monotonic()
    examples = torch.zeros((), dtype=torch.long, device=device)
    groups = streams.lanes // cfg["batch"]
    for step in range(1, args.steps + 1):
        idx = (step - 1) % groups
        if idx == 0:
            order = torch.randperm(streams.lanes, generator=rng, device=device).view(groups, -1)
        z, y, valid = streams.advance(actor, order[idx], mean, std)
        examples += valid.sum()
        loss = policy.loss(z, y, valid)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        opt.step()
        schedule.step()
        if step in (1, 100, args.steps) or step % 1000 == 0:
            row = {
                "update": step,
                "loss": loss.item(),
                "examples": examples.item(),
                "seconds": time.monotonic() - started,
            }
            line = json.dumps(row, allow_nan=False)
            print(line, flush=True)
            with (args.out / "metrics.jsonl").open("a") as f:
                print(line, file=f)
            if step == args.steps or step % 5000 == 0:
                torch.save(
                    {
                        "config": cfg,
                        "actor": actor.state_dict(),
                        "mean": mean,
                        "std": std,
                        "update": step,
                    },
                    args.out / "checkpoint.tmp",
                )
                (args.out / "checkpoint.tmp").replace(args.out / "checkpoint.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--denoise", type=int, choices=[0, 1, 2, 4], required=True)
    p.add_argument("--steps", type=int, default=20000)
    args = p.parse_args()
    if args.steps < 1:
        p.error("Positive update count required")
    train(args)
