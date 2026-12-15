"""Train direct or diffusion MLPs from time-major PPO demonstrations."""

import argparse
import json
import time
from pathlib import Path

import torch

from student import DirectMLP, diffusion, normalize


class Windows:
    def __init__(self, paths, history, plan, device):
        shards = [torch.load(p, weights_only=True, map_location=device) for p in paths]
        # Stack lanes across shards. No time window can straddle two files.
        self.x = torch.cat([d["states"] for d in shards], 1)
        self.y = torch.cat([d["actions"] for d in shards], 1)
        done = torch.cat([d["terminated"] | d["timeout"] for d in shards], 1)
        ticks, lanes = done.shape
        # Native resets are deferred to the next step. Drop the command made on
        # terminal observations. Pad short histories by repeating the first state.
        starts = torch.arange(ticks, device=device)[:, None]
        self.first = torch.where(done, starts + 2, 0).cummax(0).values
        self.first = torch.cat([torch.zeros_like(self.first[:1]), self.first[:-1]])
        valid = starts >= self.first
        if plan > 1:
            valid[: -plan + 1] &= ~done.unfold(0, plan, 1)[:, :, :-1].any(-1)
            valid[-plan + 1 :] = False
        self.indices = valid.flatten().nonzero().flatten()
        self.lanes = lanes
        self.past = torch.arange(1 - history, 1, device=device)
        self.future = torch.arange(plan, device=device)
        if not len(self.indices):
            raise ValueError("No valid samples")

    def sample(self, batch):
        i = self.indices[torch.randint(len(self.indices), (batch,), device=self.x.device)]
        t, lane = (i // self.lanes)[:, None], (i % self.lanes)[:, None]
        hist = torch.maximum(t + self.past, self.first[t, lane])
        return self.x[hist, lane], self.y[t + self.future, lane]


def train(args):
    device = "cuda:0"
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    paths = sorted(args.data.glob("train-*.pt"))
    valid_path = args.data / "valid.pt"
    meta = [json.loads(p.with_suffix(".json").read_text()) for p in paths + [valid_path]]
    if not paths or len({m["seed"] for m in meta}) != len(meta):
        raise ValueError("Need independent training and validation seeds")
    for key in ("sha256", "joint_names", "policy_fields", "hz", "schema"):
        if any(m[key] != meta[0][key] for m in meta):
            raise ValueError("Inconsistent " + key)
    if [m["split"] for m in meta] != ["train"] * len(paths) + ["valid"]:
        raise ValueError("Invalid split")
    train_set = Windows(paths, args.history, args.plan, device)
    valid = Windows([valid_path], args.history, args.plan, device)
    std, mean = torch.std_mean(train_set.x, dim=(0, 1))
    std.clamp_min_(1e-4)
    cfg = {
        "seed": args.seed,
        "plan": args.plan,
        "history": args.history,
        "denoise": args.denoise,
        "width": mean.numel(),
        "objective": "action_mse" if args.direct else "x0",
        "hidden": [512, 512],
        "steps": args.steps,
        "batch": args.batch,
        "lr": 0.0003,
        "teacher": meta[0]["teacher"],
        "sha256": meta[0]["sha256"],
        "policy_fields": meta[0]["policy_fields"],
        "joint_names": meta[0]["joint_names"],
        "train_seeds": [m["seed"] for m in meta[:-1]],
        "valid_seed": meta[-1]["seed"],
        "train_windows": len(train_set.indices),
        "valid_windows": len(valid.indices),
    }
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    model = DirectMLP(cfg).to(device) if args.direct else diffusion(cfg, device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=3e-5)
    # Fixed validation examples and noise at all checkpoints.
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(543)
        x_val, y_val = valid.sample(8192)
        val_cond = {"state": normalize(x_val, mean, std)}
    started = time.monotonic()
    for step in range(1, args.steps + 1):
        x, y = train_set.sample(args.batch)
        loss = model.loss(y, {"state": normalize(x, mean, std)})
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        schedule.step()
        if step == 1 or step % 1000 == 0 or step == args.steps:
            with torch.no_grad(), torch.random.fork_rng(devices=[0]):
                torch.manual_seed(654)
                val_loss = model.loss(y_val, val_cond).item()
                if args.direct:
                    pred = model(val_cond)
                else:
                    # Start from pure noise without teacher actions as input.
                    noise = torch.randn_like(y_val)
                    t = torch.full((len(noise),), args.denoise - 1, device=device)
                    pred = model.network(noise, t, val_cond)
                pred = pred.clamp(-1, 1)
                error = (pred - y_val).abs()
                row = {
                    "update": step,
                    "examples": step * args.batch,
                    "train_loss": loss.item(),
                    "valid_loss": val_loss,
                    "first_mae": error[:, 0].mean().item(),
                    "plan_mae": error.mean().item(),
                    "seconds": time.monotonic() - started,
                }
                line = json.dumps(row, allow_nan=False)
                print(line, flush=True)
                with (args.out / "metrics.jsonl").open("a") as f:
                    print(line, file=f)
                if step % 10000 == 0 or step == args.steps:
                    torch.save(
                        {
                            "actor": model.network.state_dict(),
                            "mean": mean,
                            "std": std,
                            "config": cfg,
                            "update": step,
                        },
                        args.out / "checkpoint.tmp",
                    )
                    (args.out / "checkpoint.tmp").replace(args.out / "checkpoint.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--direct", action="store_true", help="Regress actions without diffusion")
    mode.add_argument("--denoise", type=int, default=4)
    for key, default in (
        ("plan", 1),
        ("history", 1),
        ("steps", 20000),
        ("batch", 2048),
        ("seed", 101),
    ):
        p.add_argument("--" + key, type=int, default=default)
    args = p.parse_args()
    if min(args.history, args.plan, args.denoise, args.steps, args.batch) < 1:
        p.error("Positive sizes required")
    if args.direct:
        args.denoise = 0
    train(args)
