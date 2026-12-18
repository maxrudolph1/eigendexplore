"""Matched PPO action-mean architecture for recurrent direct and diffusion BC."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from model.diffusion.diffusion import DiffusionModel
from torch import nn

from student import normalize


class Actor(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.rnn = nn.LSTM(2 * n + 18, 1024)
        self.layer_norm = nn.LayerNorm(1024)
        self.actor_mlp = nn.Sequential(
            nn.Linear(1024, 512), nn.ELU(), nn.Linear(512, 512), nn.ELU()
        )
        self.mu = nn.Linear(512, n)

    def encode(self, states, memory):
        z, memory = self.rnn(states, memory)
        return self.layer_norm(z.flatten(0, 1)), memory

    def forward(self, x, t, cond):
        # Fixed additive conditioning keeps every layer identical to the PPO mean policy.
        z = cond["state"]
        if x is not None:
            offset = torch.cat((x[:, 0], cond["times"][t]), dim=1)
            width = offset.shape[1]
            z = torch.cat((z[:, :width] + offset, z[:, width:]), dim=1)
        return self.mu(self.actor_mlp(z))[:, None]


class Policy:
    def __init__(self, depth, device, n, gaussian=False):
        self.n = n
        self.actor = Actor(n).to(device)
        self.depth = depth
        self.gaussian = gaussian
        if gaussian:
            if depth:
                raise ValueError("Gaussian BC requires denoise=0")
            # rl_games continuous_a2c_logstd with fixed_sigma uses a learned
            # state-independent log standard deviation for each action.
            self.actor.sigma = nn.Parameter(torch.zeros(n, device=device))
        if depth:
            self.times = torch.eye(n, device=device)
            self.ddpm = DiffusionModel(
                self.actor,
                1,
                1024,
                n,
                denoising_steps=depth,
                predict_epsilon=False,
                denoised_clip_value=None,
                randn_clip_value=float("inf"),
                device=device,
            )

    def predict(self, z):
        if not self.depth:
            return self.actor(None, None, {"state": z})
        x = torch.randn(len(z), 1, self.n, device=z.device)
        for i in reversed(range(self.depth)):
            t = torch.full((len(z),), i, device=z.device)
            mu, logvar = self.ddpm.p_mean_var(x, t, {"state": z, "times": self.times})
            std = (0.5 * logvar).exp().clamp_min(1e-3) if i else 0
            x = mu + std * torch.randn_like(x)
        return x

    def loss(self, z, y, valid, low=0, high=None, action_mask=None):
        y = y.reshape(-1, 1, self.n)
        if self.depth:
            t = torch.randint(low, high or self.depth, (len(z),), device=z.device)
            noisy = self.ddpm.q_sample(y, t, torch.randn_like(y))
            pred = self.actor(noisy, t, {"state": z, "times": self.times})
        else:
            pred = self.actor(None, None, {"state": z})
        if self.gaussian:
            log_std = self.actor.sigma
            residual = (pred - y) * torch.exp(-log_std)
            error = (0.5 * residual.square() + log_std + 0.5 * math.log(2 * math.pi)).mean((1, 2))
        else:
            squared = (pred - y).square()
            if action_mask is not None:
                mask = valid.reshape(-1, 1, 1) & action_mask
                return (squared * mask).sum() / mask.sum().clamp_min(1)
            error = squared.mean((1, 2))
        return (error * valid.flatten()).sum() / valid.sum().clamp_min(1)


class RecurrentStudent:
    """First-episode scoring. Inactive lanes are masked by score_1b."""

    def __init__(self, ck, obs, device, execute):
        if ck["update"] != ck["config"]["steps"]:
            raise ValueError("Recurrent BC checkpoint is incomplete")
        n = len(ck["config"]["joint_names"])
        if execute != 1 or obs["policy"].shape[-1] != 2 * n + 18:
            raise ValueError("Expected one target and matching policy inputs")
        self.policy = Policy(ck["config"]["denoise"], device, n,
                             gaussian=ck["config"].get("distribution") == "gaussian")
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
    """Advance truncated sequences in each lane, following the teacher reset convention."""

    def __init__(self, paths, device, length, carry=False):
        self.carry = carry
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
        end = t == self.ticks - 1
        if not self.carry:
            end |= self.done[t, lanes]
        stop = torch.where(end, t + 1, self.ticks).amin(0)
        valid = start + self.offset < stop
        # Keep post-terminal inputs for recurrent context only.
        valid &= (t == 0) | ~self.done[t - 1, lanes]
        x = normalize(self.x[t, lanes], mean, std)
        h, c = self.memory[:, lanes].unbind()
        z, memory = actor.encode(x, (h[None].contiguous(), c[None].contiguous()))
        reset = start + len(self.offset) >= stop
        self.cursor[lanes] = torch.minimum(start + len(self.offset), stop) % self.ticks
        self.memory[:, lanes] = torch.cat(memory).detach().masked_fill(reset[None, :, None], 0)
        return z, self.y[t, lanes], valid


def train(args):
    device = args.device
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
    protocol = meta[0].get("ppo_training")
    if any(m.get("ppo_training") != protocol for m in meta) or (args.samples and not protocol):
        raise ValueError("Expected matched PPO training data")
    if args.samples is None:
        streams = Streams(paths, device, 16, carry=bool(protocol))
        std, mean = torch.std_mean(streams.x, dim=(0, 1))
    else:
        from budgets import BudgetStreams
        streams = BudgetStreams(paths, device, 16, args.samples, 128, 101)
        std, mean = torch.std_mean(streams.x[streams.labels], dim=0)
    std.clamp_min_(1e-4)
    n = len(meta[0]["joint_names"])
    if streams.x.shape[-1] != 2 * n + 18 or streams.y.shape[-1] != n:
        raise ValueError("Demonstration dimensions disagree with joint order")
    policy = Policy(args.denoise, device, n, gaussian=args.gaussian)
    actor = policy.actor
    cfg = dict(
        architecture="ppo_lstm",
        ppo_training=protocol,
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
    if args.gaussian:
        cfg.update(distribution="gaussian", loss="gaussian_nll", evaluation="clipped_mean")
    if args.pretrained:
        ck = torch.load(args.pretrained, weights_only=True, map_location=device)
        source = ck["config"]
        if (source["joint_names"] != cfg["joint_names"] or source["denoise"] != 4
                or ck["update"] != source["steps"] or source["stage"] != "pretrain"
                or args.denoise != 4 or args.high < source["low"]):
            raise ValueError("Incompatible pretraining checkpoint or uncovered noise levels")
        actor.load_state_dict(ck["actor"])
        cfg.update(stage="finetune", source=source, high=args.high, low=0)
    elif args.high is not None:
        raise ValueError("Restricted fine-tuning requires a source checkpoint")
    fit(args, streams, policy, cfg, mean, std)


def fit(args, streams, policy, cfg, mean, std, action_mask=None):
    device = mean.device
    actor = policy.actor
    args.out.mkdir(exist_ok=False)
    if args.samples is not None:
        cfg.update(samples=args.samples, subset_seed=101, segments=len(streams.intervals))
        torch.save(streams.intervals, args.out / "intervals.pt")
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    opt = torch.optim.AdamW(actor.parameters(), lr=cfg["lr"], fused=device.type == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=3e-5)
    rng = torch.Generator(device=device).manual_seed(101)
    started = time.monotonic()
    examples = torch.zeros((), dtype=torch.long, device=device)
    groups = streams.lanes // cfg["batch"]
    for step in range(1, args.steps + 1):
        idx = (step - 1) % groups
        if args.samples is None and idx == 0:
            order = torch.randperm(streams.lanes, generator=rng, device=device).view(groups, -1)
        z, y, valid = streams.advance(actor, None if args.samples is not None else order[idx], mean, std)
        examples += valid.sum()
        loss = policy.loss(z, y, valid, cfg.get("low", 0), cfg.get("high"), action_mask)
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
    p.add_argument("--samples", type=int, help="Exact nested budget of usable action labels")
    p.add_argument("--gaussian", action="store_true", help="Fit the PPO diagonal Gaussian by likelihood")
    p.add_argument("--pretrained", type=Path)
    p.add_argument("--high", type=int, choices=range(1, 5))
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if args.pretrained and args.high is None:
        p.error("Specify the exclusive upper noise index with --high")
    if args.steps < 1:
        p.error("Positive update count required")
    train(args)
