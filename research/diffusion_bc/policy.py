"""DPPO-compatible trajectory denoisers with optional conditioning adapters."""

import sys
from pathlib import Path

import torch
from torch import nn


def add_dppo(path):
    path = str(Path(path).resolve())
    if path not in sys.path:
        sys.path.insert(0, path)


class PoseDenoiser(nn.Module):
    def __init__(self, architecture, history, previous, horizon, action_dim, task_dim=0):
        super().__init__()
        cond_dim = history * action_dim
        self.history, self.previous, self.task_dim = history, previous, task_dim
        self.action_dim, self.horizon = action_dim, horizon
        if previous:
            self.previous_encoder = self.adapter(previous * action_dim, cond_dim)
        if task_dim:
            self.task_encoder = self.adapter(task_dim, cond_dim)
        if architecture == "unet":
            from model.diffusion.unet import Unet1D
            if horizon % 4:
                raise ValueError("DPPO U-Net needs horizon divisible by four")
            self.network = Unet1D(
                action_dim=action_dim, cond_dim=cond_dim, diffusion_step_embed_dim=16,
                dim=64, dim_mults=(1, 2, 4), kernel_size=5, n_groups=8,
                smaller_encoder=False, cond_predict_scale=True, groupnorm_eps=1e-4,
            )
        elif architecture == "dppo_mlp":
            from model.diffusion.mlp_diffusion import DiffusionMLP
            self.network = DiffusionMLP(action_dim=action_dim, horizon_steps=horizon, cond_dim=cond_dim)
        else:
            raise ValueError(f"Unknown architecture {architecture}")

    @staticmethod
    def adapter(in_features, out_features):
        encoder = nn.Sequential(nn.Linear(in_features, 128), nn.Mish(), nn.Linear(128, out_features))
        nn.init.zeros_(encoder[-1].weight)
        nn.init.zeros_(encoder[-1].bias)
        return encoder

    def forward(self, x, time, cond, **kwargs):
        state = cond["state"]
        if state.shape != (len(x), self.history, self.action_dim):
            raise ValueError("Unexpected state history shape")
        flattened = state.flatten(1)
        if "previous_actions" in cond:
            if not self.previous or cond["previous_actions"].shape != (len(x), self.previous, self.action_dim):
                raise ValueError("Unexpected previous-action history shape")
            encoded = self.previous_encoder(cond["previous_actions"].flatten(1))
            flattened = flattened + encoded * cond.get("previous_mask", 1)
        if "task" in cond:
            if not self.task_dim or cond["task"].shape != (len(x), self.task_dim):
                raise ValueError("Unexpected task conditioning shape")
            flattened = flattened + self.task_encoder(cond["task"])
        return self.network(x, time, {"state": flattened.reshape_as(state)}, **kwargs)


class Diffusion(nn.Module):
    def __init__(self, network, steps):
        super().__init__()
        from model.diffusion.sampling import cosine_beta_schedule
        self.network = network
        self.steps = steps
        betas = cosine_beta_schedule(steps)
        alpha = 1 - betas
        cumulative = alpha.cumprod(0)
        previous = torch.cat([torch.ones(1), cumulative[:-1]])
        self.register_buffer("cumulative", cumulative)
        self.register_buffer("variance", betas * (1 - previous) / (1 - cumulative))
        self.register_buffer("coef0", betas * previous.sqrt() / (1 - cumulative))
        self.register_buffer("coeft", alpha.sqrt() * (1 - previous) / (1 - cumulative))

    def loss(self, target, cond, generator=None):
        t = torch.randint(self.steps, (len(target),), device=target.device, generator=generator)
        noise = torch.randn(target.shape, device=target.device, generator=generator)
        a = self.cumulative[t, None, None]
        noisy = a.sqrt() * target + (1 - a).sqrt() * noise
        return nn.functional.mse_loss(self.network(noisy, t, cond), noise)

    @torch.no_grad()
    def sample(self, cond, generator=None):
        state = cond["state"]
        x = torch.randn((len(state), self.network.horizon, self.network.action_dim),
                        device=state.device, generator=generator)
        for i in reversed(range(self.steps)):
            t = torch.full((len(x),), i, device=x.device, dtype=torch.long)
            epsilon = self.network(x, t, cond)
            a = self.cumulative[i]
            x0 = ((x - (1 - a).sqrt() * epsilon) / a.sqrt()).clamp(-1, 1)
            x = self.coef0[i] * x0 + self.coeft[i] * x
            if i:
                x = x + self.variance[i].sqrt() * torch.randn(x.shape, device=x.device, generator=generator)
        return x.clamp(-1, 1)
