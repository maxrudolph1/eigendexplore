"""Research-only hooks for the pinned Python 3.8 DeXtreme trainer."""
import json
import os
import runpy
import time
from pathlib import Path
from types import SimpleNamespace

import isaacgym
import isaacgymenvs
import numpy as np
import torch
from rl_games.algos_torch.a2c_continuous import A2CAgent

from .noise import Gaussian

root = Path(os.environ['ACTION_BENCH_RUN_DIR'])
cfg = json.loads((root/'protocol.json').read_text())
arm = cfg['arm']
matched = arm in ('P', 'T', 'DP', 'DT')
native_make = isaacgymenvs.make
native_init = A2CAgent.init_tensors
native_epoch = A2CAgent.train_epoch
native_grad = A2CAgent.calc_gradients


def make(*args, **kwargs):
    global env
    env = native_make(*args, **kwargs)
    from research.ls6.performance import Performance
    performance = Performance(root, env.num_envs, env.rl_device,
                              start=cfg.get('start_update', 0) * 49152, stop=cfg['updates'] * 49152)
    step, reset = env.step, env.reset
    resetting = False

    def measured_reset(*args, **kwargs):
        nonlocal resetting
        resetting = True
        try:
            return reset(*args, **kwargs)
        finally:
            resetting = False

    def measured_step(actions):
        result = step(actions)
        if not resetting:
            performance.add(*result[1:])
        return result
    env.reset = measured_reset
    env.step = measured_step
    return env


class FactorStorage:
    # The pinned host allocates one column per basis row and shuffles these
    # entries with the RNN sequences. Each row here stores one scalar of F.


    def policy_kl(self, mu, sigma, raw, old_mu, old_sigma, old_raw, reduce):
        a = Gaussian(mu, sigma, raw.view(-1, mu.shape[-1], 4))
        b = Gaussian(old_mu, old_sigma, old_raw.view(-1, mu.shape[-1], 4))
        kl = a.kl(b)
        return kl.mean() if reduce else kl


def init(self):
    # The native runner enables TF32, which changes the Gaussian likelihood ratios.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    net = self.model.a2c_network
    device = env.dof_pos.device
    assert self.has_central_value and self.is_rnn and self.horizon_length == 16
    self.totals = torch.zeros(5, device=device)
    self.policy_rng = torch.Generator(device=device).manual_seed(cfg['seed']+10000)
    self.prior_rng = torch.Generator(device=device).manual_seed(cfg['seed']+20000)
    data = np.load(cfg['paired'])
    limits = torch.as_tensor(data['limits'], device=device)
    width = env.dof_pos.shape[-1]
    if cfg['hand'] == 'allegro':
        bundle = env.hand_action_transform.__self__.module
    else:
        # Corrected hosts scale absolute actions directly in URDF joint order.
        names = cfg['identity']['host_joints']
        layout = data['names'].tolist()
        if len(layout) != width or set(names) != set(layout) or env.hand_action_transform is not None:
            raise ValueError('Prior and corrected host disagree on joints or control')
        order = torch.tensor([names.index(j) for j in layout], device=device)
        lo, hi = env.hand_dof_lower_limits[order], env.hand_dof_upper_limits[order]
        bundle = SimpleNamespace(layout_from_host=order, host_from_layout=order.argsort(),
                                 coordinate_signs=torch.ones_like(lo), joint_lower=lo, joint_upper=hi,
                                 midpoint=(lo+hi)/2, half_range=(hi-lo)/2)
    torch.testing.assert_close(limits[:, 0], bundle.joint_lower)
    torch.testing.assert_close(limits[:, 1], bundle.joint_upper)
    host_limits = (limits*bundle.coordinate_signs[:, None]).sort(1).values[bundle.host_from_layout]
    # PhysX uses the wider caps URDF range for observations. The target
    # bundle uses the retargeting limits. Verify both maps independently.
    assert (env.hand_dof_upper_limits > env.hand_dof_lower_limits).all()
    for sign, expected in [(-1, host_limits[:, 0]), (1, host_limits[:, 1])]:
        if cfg['hand'] == 'allegro':
            targets = bundle.decode(torch.full_like(env.dof_pos, sign), env.dof_pos)
        else:
            targets = env.hand_dof_lower_limits if sign == -1 else env.hand_dof_upper_limits
        torch.testing.assert_close(targets, expected.expand_as(targets))
    np.savez(root/'coordinates.npz', target=host_limits.cpu().numpy(),
             lower=env.hand_dof_lower_limits.cpu().numpy(), upper=env.hand_dof_upper_limits.cpu().numpy(),
             signs=bundle.coordinate_signs.cpu().numpy(), order=bundle.layout_from_host.cpu().numpy())
    if matched:
        net.eigendexplore = FactorStorage()
        net.eigendexplore.basis = torch.empty(width * 4, device=device)
        if arm in ('P', 'T'):
            fixed = torch.as_tensor(data[arm], device=device)
            self.raw = (fixed*bundle.coordinate_signs[:, None])[bundle.host_from_layout].expand(env.num_envs,-1,-1)
        else:
            from .predict import History
            self.history = History(env, bundle, cfg, data, self.prior_rng)
    native_init(self)
    forward = self.model.forward

    def policy(inputs):
        train = inputs.get('is_train', True)
        if not matched:
            if train:
                return forward(inputs)
            state = torch.cuda.get_rng_state(device)
            torch.cuda.set_rng_state(self.policy_rng.get_state(), device)
            try:
                return forward(inputs)
            finally:
                self.policy_rng.set_state(torch.cuda.get_rng_state(device))
                torch.cuda.set_rng_state(state, device)
        obs = inputs['obs']
        if not train and hasattr(self, 'history'):
            self.raw = self.history.step(obs)
        mu, logstd, value, states = net(dict(inputs, obs=self.model.norm_obs(obs)))
        sigma = logstd.exp() * (.5**.5)
        g = Gaussian(mu, sigma, self.raw)
        out = dict(mus=mu, sigmas=sigma.expand_as(mu), eigen_sigmas=self.raw.flatten(1), rnn_states=states)
        if train:
            out.update(prev_neglogp=-g.log_prob(inputs['prev_actions']), entropy=g.entropy(), values=value)
        else:
            action = g.sample(self.policy_rng)
            out.update(actions=action, neglogpacs=-g.log_prob(action), values=self.model.denorm_value(value))
        return out
    def measured_policy(inputs):
        verify = (cfg['updates'] == 2 and not inputs.get('is_train', True)
                  and not getattr(self, 'mean_checked', False))
        if verify:
            plain = dict(inputs, obs=self.model.norm_obs(inputs['obs']))
            reference = net(plain)[0]
        out = policy(inputs)
        if verify:
            torch.testing.assert_close(out['mus'], reference, atol=0, rtol=0)
            self.mean_checked = True
        if not inputs.get('is_train', True):
            action, mean = out['actions'], out['mus']
            delta = (action.clamp(-1, 1)-mean.clamp(-1, 1))*env.act_moving_average
            self.totals[0] += (action.abs()>1).float().mean()
            self.totals[1] += delta.square().mean()
            if matched:
                norm = self.raw.flatten(1).norm(dim=-1)
                self.totals[2] += (norm < 1e-6).float().mean()
                self.totals[3] += (norm < .01).float().mean()
            self.totals[4] += 1
        return out
    self.model.forward = measured_policy
    start = cfg.get('start_update', 0)
    if self.epoch_num != start or self.frame != start * 49152:
        raise ValueError('Restored epoch or frame counter disagrees with the run protocol')
    if start:
        # Anchor the extended linear decay at the restored optimizer LR.
        scheduler = self.scheduler
        remaining = scheduler.max_steps - start
        scheduler.start_lr = scheduler.min_lr + (self.last_lr - scheduler.min_lr) * scheduler.max_steps / remaining
        self.policy_rng.manual_seed(cfg['seed'] + 10000 + start)
        self.prior_rng.manual_seed(cfg['seed'] + 20000 + start)
    else:
        self.save(str(root/'update-0'))
    self.started = time.monotonic()


@torch.no_grad()
def check_rollout(self, batch):
    # Check the stored distribution after recurrent sequence shuffling.
    mu, sigma, action = (batch[k][:256] for k in ('mu', 'sigma', 'actions'))
    cov = torch.diag_embed(sigma.square())
    if matched:
        raw = batch['eigen_sigma'][:256].reshape(-1, mu.shape[-1], 4)
        cov = Gaussian(mu, sigma, raw).cov
    elif arm == 'EigenDExplore':
        basis = self.model.a2c_network.eigendexplore.basis
        u = batch['eigen_sigma'][:256, :, None]*basis
        cov = cov + u.mT @ u
    ref = torch.distributions.MultivariateNormal(mu, covariance_matrix=cov)
    ratio = (ref.log_prob(action) + batch['old_logp_actions'][:256]).exp()
    torch.testing.assert_close(ratio, torch.ones_like(ratio), atol=1e-4, rtol=0)
    (root/'ratio-error').write_text(str((ratio-1).abs().max().item()))


def gradients(self, batch):
    if not getattr(self, 'checked_rollout', False):
        check_rollout(self, batch)
        self.checked_rollout = True
    if matched:
        rollout = self.raw
        self.raw = batch['eigen_sigma'].view(-1, rollout.shape[1], 4)
    try:
        return native_grad(self, batch)
    finally:
        if matched:
            self.raw = rollout


def epoch(self):
    result = native_epoch(self)
    n = self.epoch_num
    if n <= 2 or n % 20 == 0 or n == cfg['updates']:
        record = dict(update=n, seconds=time.monotonic()-self.started, collection_fps=49152/result[1],
                      peak_bytes=torch.cuda.max_memory_allocated(), kl=float(torch.stack(result[8]).mean()))
        clip, rms2, fallback, small = (self.totals[:4]/self.totals[4]).tolist()
        self.totals.zero_()
        record.update(clipping=clip, smoothed_rms=rms2**.5, fallback=fallback, small=small)
        print(record)
        with (root/'progress.jsonl').open('a') as f:
            f.write(json.dumps(record, allow_nan=False)+'\n')
    if n % 1000 == 0 or n == cfg['updates']:
        # rl_games increments its frame counter after train_epoch returns.
        state = self.get_full_state_weights()
        state['frame'] = n * 49152
        torch.save(state, root/f'update-{n}.pth')
    if n == cfg['updates']:
        (root/'complete').write_text(str(n))
        raise SystemExit(0)
    return result


if __name__ == '__main__':
    isaacgymenvs.make = make
    A2CAgent.init_tensors = init
    A2CAgent.train_epoch = epoch
    A2CAgent.calc_gradients = gradients
    runpy.run_module('isaacgymenvs.train', run_name='__main__', alter_sys=True)
