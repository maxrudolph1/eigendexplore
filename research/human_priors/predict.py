"""Shared clean forecast for both conditional priors."""
import torch

from research.diffusion_bc.policy import Diffusion, PoseDenoiser
from .noise import factor


def load_ema(path, device, width):
    with torch.random.fork_rng(devices=[]):
        model = Diffusion(PoseDenoiser('unet', 4, 0, 8, width), 20)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval().requires_grad_(False).to(device)


@torch.no_grad()
def predict(model, history, rng):
    state = history.repeat_interleave(4, dim=0)
    device = state.device
    x = torch.randn(len(state), 8, history.shape[-1], generator=rng, device=device)
    for i in range(19, 14, -1):
        t = torch.full((len(x),), i, device=device, dtype=torch.long)
        eps = model.network(x, t, {'state': state})
        a = model.cumulative[i]
        clean = ((x - (1-a).sqrt()*eps)/a.sqrt()).clamp(-1, 1)
        if i == 15:
            return clean[:, 0].reshape(-1, 4, history.shape[-1])
        x = model.coef0[i]*clean + model.coeft[i]*x
        x = x + model.variance[i].sqrt()*torch.randn(x.shape, device=device, generator=rng)


class History:
    def __init__(self, env, bundle, cfg, data, rng):
        self.smoke = cfg['updates'] == 2
        self.rng, self.bundle = rng, bundle
        self.lower = env.hand_dof_lower_limits
        self.span = env.hand_dof_upper_limits - self.lower
        self.movement = cfg['arm'] == 'DT'
        device = env.dof_pos.device
        self.width = len(data["names"])
        self.model = load_ema(cfg["ema"], device, self.width)
        self.mean = torch.as_tensor(data['mean'], device=device)
        self.poses = torch.zeros(env.num_envs, 4, self.width, device=device)
        self.raw = torch.zeros(env.num_envs, self.width, 4, device=device)
        self.age = torch.zeros(env.num_envs, dtype=torch.long, device=device)
        self.reset = torch.ones_like(self.age, dtype=torch.bool)
        previous = env.hand_state_reset_fn

        def reset(indices):
            if previous is not None:
                previous(indices)
            self.reset[indices] = True
        env.hand_state_reset_fn = reset

    def step(self, obs):
        b = self.bundle
        idx = torch.where(self.reset | (self.age == 0))[0]
        if len(idx):
            radians = self.lower + .5*(obs[idx, :self.width]+1)*self.span
            q = (radians[:, b.layout_from_host]*b.coordinate_signs - b.midpoint)/b.half_range
            shifted = torch.cat((self.poses[idx, 1:], q[:, None]), dim=1)
            h = torch.where(self.reset[idx, None, None], q[:, None], shifted)
            self.poses[idx] = h
            predicted = predict(self.model, h, self.rng)
            raw = factor(predicted, q if self.movement else self.mean.expand_as(q))
            self.raw[idx] = (raw*b.coordinate_signs[:, None])[:, b.host_from_layout]
        if self.smoke and self.reset.any():
            observed = self.poses[self.reset]
            torch.testing.assert_close(observed, observed[:, -1:].expand_as(observed))
        self.age.masked_fill_(self.reset, 0).add_(1).remainder_(5)
        self.reset.zero_()
        return self.raw
