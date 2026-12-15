"""PPO-distilled actors and shared BC / DPPO reconstruction."""

import torch
from model.diffusion.diffusion import DiffusionModel
from model.diffusion.mlp_diffusion import DiffusionMLP


class DirectMLP(torch.nn.Module):
    """Regress joint commands directly from normalized observation history."""

    def __init__(self, cfg):
        super().__init__()
        h1, h2 = cfg["hidden"]
        self.network = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(cfg["history"] * cfg["width"], h1),
            torch.nn.Mish(),
            torch.nn.Linear(h1, h2),
            torch.nn.Mish(),
            torch.nn.Linear(h2, 16 * cfg["plan"]),
            torch.nn.Unflatten(1, (cfg["plan"], 16)),
        )

    def forward(self, cond):
        return self.network(cond["state"])

    def loss(self, targets, cond):
        return torch.nn.functional.mse_loss(self(cond), targets)


def network(cfg):
    return DiffusionMLP(16, cfg["plan"], cfg["history"] * cfg["width"], mlp_dims=[512, 512])


def diffusion(cfg, device):
    return DiffusionModel(
        network(cfg),
        cfg["plan"],
        cfg["width"] * cfg["history"],
        16,
        denoising_steps=cfg["denoise"],
        predict_epsilon=False,
        denoised_clip_value=None,
        randn_clip_value=float("inf"),
        device=device,
    )


def normalize(states, mean, std):
    return ((states - mean) / std).clamp(-5, 5)


def restore(ck, obs, device, suffix=None):
    """Rebuild the frozen and tunable copies with identical clean prediction semantics."""
    from env.dexterous_dppo import build_model

    cfg = ck["config"]
    if cfg["objective"] != "x0" or obs["policy"].size(-1) != cfg["width"]:
        raise ValueError("Incompatible student schema")
    actor = network(cfg)
    actor.load_state_dict(ck["actor"])
    n = cfg["denoise"]
    if suffix is not None and not 1 <= suffix <= n:
        raise ValueError("Invalid suffix")
    model = build_model(obs, 16, device, actor, cfg["plan"], n, suffix or n)
    model.predict_epsilon = False
    model.denoised_clip_value = None
    return model


class Student:
    def __init__(self, ck, obs, device, execute):
        cfg = ck["config"]
        if not 1 <= execute <= cfg["plan"]:
            raise ValueError("Execution length must fit the plan")
        self.direct = cfg["objective"] == "action_mse"
        if self.direct:
            if cfg["denoise"] != 0 or obs["policy"].size(-1) != cfg["width"]:
                raise ValueError("Incompatible direct student schema")
            self.model = DirectMLP(cfg).to(device).eval()
            self.model.network.load_state_dict(ck["actor"])
        else:
            self.model = restore(ck, obs, device).eval()
        self.mean, self.std = ck["mean"].to(device), ck["std"].to(device)
        self.history, self.execute = cfg["history"], execute
        self.state = None

    def observe(self, obs):
        # First-episode evaluation. Update history at every tick, even within a chunk.
        x = normalize(obs["policy"], self.mean, self.std)[:, None]
        if self.state is None:
            self.state = x.repeat(1, self.history, 1)
        else:
            self.state = torch.cat((self.state[:, 1:], x), dim=1)

    def __call__(self, obs):
        cond = {"state": self.state}
        actions = (
            self.model(cond) if self.direct else self.model(cond, deterministic=True).trajectories
        )
        return actions[:, : self.execute].clamp(-1, 1)
