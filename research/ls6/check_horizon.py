"""Verify short-horizon discounting, reset masking and measured simulator runs."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from env.dexterous_dppo import collect
from horizon import clock


class Actor:
    def __call__(self, cond, logprob_horizon):
        assert logprob_horizon == 1
        target = torch.ones(2, 1, 1)
        return SimpleNamespace(chains=target, trajectories=target), target

    def critic(self, inputs):
        return torch.ones(2, 1)


class Task:
    def __init__(self):
        self.commands = []
        self.obs = dict(policy=torch.ones(2, 1), critic=torch.ones(2, 1))

    def step(self, action):
        self.commands.append(action)
        done = torch.tensor([len(self.commands) == 2, False])
        return self.obs, torch.ones(2), done, torch.zeros_like(done), {}


def check_collect():
    task = Task()
    gamma = .998
    _, batch, reward, *_ = collect(task, Actor(), task.obs, torch.eye(1), 0, 2,
                                   torch.zeros(2), torch.zeros(2, dtype=torch.long),
                                   ticks_per_target=5, tick_gamma=gamma)
    assert len(task.commands) == 10
    assert torch.cat(task.commands, 1)[0].tolist() == [1, 1, 0, 0, 0, 1, 1, 1, 1, 1]
    assert reward == 1
    adv = sum(gamma**i for i in range(5)) + gamma**5 - 1
    torch.testing.assert_close(batch[4], torch.tensor([gamma, adv * (1 + (gamma*.95)**5), adv, adv]))


def check_prefix():
    class Plan(Actor):
        def __call__(self, cond, logprob_horizon):
            assert logprob_horizon == 4
            targets = torch.arange(1, 9).float().view(1, 8, 1).repeat(2, 1, 1) / 8
            return SimpleNamespace(chains=targets, trajectories=targets), targets[:, :4]

    task = Task()
    _, batch, reward, *_ = collect(task, Plan(), task.obs, torch.eye(1), 0, 2,
                                   torch.zeros(2), torch.zeros(2, dtype=torch.long),
                                   act_steps=4, tick_gamma=.998)
    commands = torch.cat(task.commands, 1) * 8
    assert commands.tolist() == [[1, 2, 0, 0, 1, 2, 3, 4], [1, 2, 3, 4] * 2]
    assert batch[5].tolist() == [2, 4, 4, 4] and reward == 1


def check_masked_loss():
    from model.diffusion.diffusion_ppo import PPODiffusion

    # The first lane terminated at target two. Both lanes discard the last four.
    likelihoods = torch.zeros(2, 8, 1, requires_grad=True)
    policy = SimpleNamespace(
        get_logprobs_subsample=lambda *a, **kw: (likelihoods, torch.zeros(1)),
        critic=lambda obs: torch.zeros(2), norm_adv=False, gamma_denoising=1.,
        clip_advantage_lower_quantile=0., clip_advantage_upper_quantile=1.,
        ft_denoising_steps=1, clip_ploss_coef=.1, clip_vloss_coef=None,
    )
    loss = PPODiffusion.loss(
        policy, {}, None, None, torch.zeros(2, dtype=torch.long),
        torch.zeros(2), torch.zeros(2), torch.ones(2), torch.zeros(2, 4, 1),
        reward_horizon=4, executed_steps=torch.tensor([2, 4]),
    )[0]
    loss.backward()
    expected = torch.zeros_like(likelihoods)
    expected[0, :2] = -.25
    expected[1, :4] = -.125
    torch.testing.assert_close(likelihoods.grad, expected)


def check_real(folder):
    cfg, bc, update = clock(folder)
    rows = [json.loads(x) for x in (folder / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == cfg["iterations"]
    duration = bc["act_steps"] * bc["ticks_per_target"]
    if cfg.get("scratch_architecture"):
        assert all(cfg[key] is None for key in ("bc_checkpoint", "bc_source", "demonstrations", "actor_weights", "prior"))
        assert bc["initialization"] == "scratch" and bc["ticks_per_target"] == 1
        assert bc["ft_denoising_steps"] == bc["denoising_steps"] == 20
        assert duration * cfg["rollout_steps"] == 16
    else:
        assert bc["history_stride"] == 5
    default = {"unet": 16, "dppo_mlp": 8}[bc["architecture"]]
    assert bc["horizon"] == (cfg.get("prediction_horizon") or default)
    assert 1 <= bc["act_steps"] <= bc["horizon"]
    assert bc["replan_hz"] * duration == 30
    assert all(r["environment_steps"] == i * update for i, r in enumerate(rows, 1))
    assert all(r["policy_decisions"] * duration == r["environment_steps"] for r in rows)
    ck = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert ck["iteration"] == len(rows)
    assert all(torch.isfinite(w).all() for key in ("actor", "critic") for w in ck[key].values())
    if (folder / "performance.jsonl").exists():
        perf = json.loads((folder / "performance.jsonl").read_text())
        assert perf["environment_steps"] == rows[-1]["environment_steps"] == 983040
        assert perf["episodes"] == sum(r["episodes"] for r in rows)
        assert perf["completed_goals"] == sum(r["completed_goals"] for r in rows)
        assert abs(perf["mean_step_reward"] - sum(r["mean_step_reward"] for r in rows)/len(rows)) < 1e-5
    print(folder.name, bc["replan_hz"], "Hz", rows[-1]["environment_steps"], "steps")


if __name__ == "__main__":
    check_collect()
    check_prefix()
    check_masked_loss()
    for folder in sys.argv[1:]:
        check_real(Path(folder))
