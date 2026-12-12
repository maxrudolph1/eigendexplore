"""Train and evaluate a joint-target diffusion BC policy on a frozen manifest."""

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from data import load
from dppo_source import DEFAULT_DPPO, dppo_source
from policy import Diffusion, PoseDenoiser, add_dppo


def save(path, state):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def batch(dataset, index, device):
    state, prev, target = dataset.batch(index)
    return {"state": torch.from_numpy(state.copy()).to(device),
            "previous_actions": torch.from_numpy(prev.copy()).to(device)}, torch.from_numpy(target.copy()).to(device)


@torch.no_grad()
def evaluate(model, dataset, device, width, seed, count):
    model.eval()
    rng = np.random.default_rng(seed)
    index = rng.choice(len(dataset), min(count, len(dataset)), replace=False)
    cond, target = batch(dataset, index, device)
    results = {}
    error = (cond["state"][:, -1:, :] - target) * width
    results["hold_last_mae_rad"] = error.abs().mean().item()
    results["hold_last_rmse_rad"] = error.square().mean().sqrt().item()
    for mode in ("state", "state_previous"):
        c = cond if mode == "state_previous" and model.network.previous else {"state": cond["state"]}
        gen = torch.Generator(device=device).manual_seed(seed)
        loss = model.loss(target, c, gen)
        pred = model.sample(c, torch.Generator(device=device).manual_seed(seed + 1))
        error = (pred - target) * width
        results[mode] = {"noise_mse": loss.item(), "mae_rad": error.abs().mean().item(),
                         "rmse_rad": error.square().mean().sqrt().item(),
                         "first_step_mae_rad": error[:, 0].abs().mean().item()}
    results["n_eval"] = len(index)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--dppo", type=Path, default=DEFAULT_DPPO)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--architecture", required=True, choices=("unet", "dppo_mlp"))
    p.add_argument("--history", type=int, default=4)
    p.add_argument("--previous", type=int, default=4)
    p.add_argument("--horizon", type=int, default=8)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--denoise", type=int, default=20)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-count", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    if min(a.history, a.horizon, a.stride, a.denoise, a.steps, a.batch, a.eval_every, a.eval_count, a.threads) < 1 or a.previous < 0:
        p.error("Invalid window, sample rate, or training size")
    a.dppo = dppo_source(a.dppo)
    add_dppo(a.dppo)
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    sets, (names, limits) = load(a.manifest, a.history, a.previous, a.horizon, a.stride)
    width = torch.as_tensor((limits[:, 1] - limits[:, 0]) / 2, device=device)
    model_config = dict(architecture=a.architecture, history=a.history, previous=a.previous,
                        horizon=a.horizon, action_dim=len(names), task_dim=0)
    model = Diffusion(PoseDenoiser(**model_config), a.denoise).to(device)
    ema = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr)
    revision = subprocess.check_output(["git", "-C", str(a.dppo), "rev-parse", "HEAD"], text=True).strip()
    source_hash = hashlib.sha256()
    for name in ("diffusion/unet.py", "diffusion/mlp_diffusion.py", "diffusion/modules.py",
                 "diffusion/sampling.py", "common/mlp.py", "common/modules.py"):
        source_hash.update((a.dppo / "model" / name).read_bytes())
    config = {**model_config, "denoise": a.denoise, "hz": 6, "stride": a.stride,
              "seed": a.seed, "batch": a.batch, "lr": a.lr, "dppo_revision": revision,
              "dppo_source_sha256": source_hash.hexdigest(),
              "manifest_sha256": hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
              "training_source_sha256": {
                  name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                  for name in ("train.py", "policy.py", "data.py")
              }}
    config["eval_seed"] = a.seed + 10000
    a.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    generator = torch.Generator(device=device).manual_seed(a.seed)
    checkpoint = a.output / "last.pt"
    start, best = 0, float("inf")
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["config"] != config or state["joint_names"] != names or state["joint_limits"] != limits.tolist():
            raise ValueError("Checkpoint does not match data or model configuration")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["numpy_rng"]
        generator.set_state(state["torch_rng"])
        start, best = state["step"], state["best"]
    print(json.dumps({"train_windows": len(sets["train"]), "val_windows": len(sets["val"]),
                      "parameters": sum(x.numel() for x in model.parameters()), "resume_step": start}), flush=True)
    running, since = [], time.monotonic()
    for step in range(start + 1, a.steps + 1):
        model.train()
        cond, target = batch(sets["train"], rng.integers(len(sets["train"]), size=a.batch), device)
        if a.previous:
            cond["previous_mask"] = (torch.rand((a.batch, 1), device=device, generator=generator) > .2)
        else:
            cond.pop("previous_actions")
        loss = model.loss(target, cond, generator)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), .005 if step >= 200 else .05)
        running.append(loss.item())
        if step % a.eval_every and step != a.steps:
            continue
        row = evaluate(ema, sets["val"], device, width, config["eval_seed"], a.eval_count)
        row.update(step=step, train_noise_mse=float(np.mean(running)), elapsed_s=time.monotonic() - since,
                   last_grad_norm=norm.item())
        running.clear()
        criterion = row["state_previous"]["mae_rad"]
        improved = criterion < best
        best = min(best, criterion)
        state = {"config": config, "joint_names": names, "joint_limits": limits.tolist(),
                 "model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                 "step": step, "best": best, "numpy_rng": rng.bit_generator.state,
                 "torch_rng": generator.get_state(), "metrics": row}
        if improved:
            save(a.output / "best.pt", state)
        save(checkpoint, state)
        with (a.output / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    print("Training complete", flush=True)


if __name__ == "__main__":
    main()
