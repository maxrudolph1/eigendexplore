"""Load an EMA BC checkpoint and predict future Allegro joint targets in radians."""

import argparse
from pathlib import Path

import numpy as np
import torch

from dppo_source import DEFAULT_DPPO, dppo_source
from policy import Diffusion, PoseDenoiser, add_dppo


class JointPolicy:
    def __init__(self, checkpoint, dppo=DEFAULT_DPPO, device="cpu", task_dim=0):
        add_dppo(dppo_source(dppo))
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.config = saved["config"]
        self.names = saved["joint_names"]
        self.device = torch.device(device)
        cfg = self.config
        kwargs = {key: cfg[key] for key in ("architecture", "history", "previous", "horizon", "action_dim", "task_dim")}
        if task_dim:
            if kwargs["task_dim"] not in (0, task_dim):
                raise ValueError("Task feature size differs from the checkpoint")
            kwargs["task_dim"] = task_dim
        self.model = Diffusion(PoseDenoiser(**kwargs), cfg["denoise"]).to(self.device).eval()
        loaded = self.model.load_state_dict(saved["ema"], strict=False)
        if loaded.unexpected_keys or any(not key.startswith("network.task_encoder.") for key in loaded.missing_keys):
            raise ValueError(f"Incompatible model checkpoint: {loaded}")
        limits = torch.tensor(saved["joint_limits"], device=self.device)
        self.middle = limits.mean(1)
        self.width = (limits[:, 1] - limits[:, 0]) / 2

    def normalize(self, q):
        return (torch.as_tensor(q, dtype=torch.float32, device=self.device) - self.middle) / self.width

    @torch.no_grad()
    def predict(self, state, previous_actions=None, task=None, seed=None):
        cond = {"state": self.normalize(state)}
        if previous_actions is not None:
            cond["previous_actions"] = self.normalize(previous_actions)
        if task is not None:
            cond["task"] = torch.as_tensor(task, dtype=torch.float32, device=self.device)
        generator = None if seed is None else torch.Generator(device=self.device).manual_seed(seed)
        result = self.model.sample(cond, generator)
        return (result * self.width + self.middle).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--dppo", type=Path, default=DEFAULT_DPPO)
    parser.add_argument("--input", required=True, type=Path, help="NPZ with state and optional previous_actions")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(2)
    policy = JointPolicy(args.checkpoint, args.dppo)
    with np.load(args.input, allow_pickle=False) as data:
        if "joint_names" in data and data["joint_names"].tolist() != policy.names:
            parser.error("Input joint order differs from the checkpoint")
        prediction = policy.predict(data["state"], data.get("previous_actions"), seed=args.seed)
    np.savez_compressed(args.output, qpos=prediction, joint_names=np.array(policy.names))


if __name__ == "__main__":
    main()
