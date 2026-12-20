"""Recurrent DeXtreme fine-tuning using DPPO's four-transition sampler and PPO loss."""
import argparse
import json
import os
from pathlib import Path
import time
import traceback

import isaacgym  # Must precede torch.
import torch
from torch import nn

from model.diffusion.diffusion_ppo import PPODiffusion
from play_env import make_dextreme
from recurrent import Actor
from student import normalize


class Critic(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 512), nn.LayerNorm(512), nn.ELU(),
                                 nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 1))

    def forward(self, obs):
        # One privileged value per decision shared by all four denoising transitions.
        return self.net(obs["privileged"]).flatten().repeat_interleave(obs.get("repeat", 1))


def load_actor(args, names, env, mean, std):
    actor = Actor(args.n).to(args.device)
    if args.arm == "random":
        return actor, mean, std, None
    ck = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    cfg = ck["config"]
    if (cfg["denoise"] != 4 or cfg["joint_names"] != names or ck["update"] != cfg["steps"]
            or cfg["steps"] != (40000 if args.arm == "target40" else 20000)):
        raise ValueError("Incompatible checkpoint")
    direct = args.arm in ("full", "high")
    if direct or args.arm == "adapt":
        src = cfg if direct else cfg["source"]
        if (src["stage"] != "pretrain" or src["samples"] != 10000000
                or src["low"] != int(args.arm != "full") or src["high"] != 4
                or src["angle_prior_mm_per_rad"] != (12 if args.mapping == "joint" else 0)
                or src.get("source_hand", "allegro") != args.source
                or src.get("target_hand", "wuji") != args.hand):
            raise ValueError("Wrong source mapping or noise range")
    if direct:
        # Missing object/task channels are constant zero in retargeted demonstrations.
        sl = slice(args.n, args.n + 18)
        ck["mean"][sl], ck["std"][sl] = mean[sl], std[sl]
    elif (cfg["samples"] != 100000 or cfg["ppo_training"] != env.protocol
          or cfg["policy_fields"] != list(env.actor_fields)
          or (args.arm == "adapt" and (cfg["stage"] != "finetune" or cfg["high"] != 1))
          or (args.arm.startswith("target") and "source" in cfg)):
        raise ValueError("Wrong target data")
    actor.load_state_dict(ck["actor"])
    return actor, ck["mean"], ck["std"], cfg


@torch.no_grad()
def calibrate(env, args):
    obs, _ = env.reset(seed=args.seed)
    states, privileged = [], []
    for _ in range(64):
        states.append(obs["policy"])
        privileged.append(obs["critic"])
        action = torch.rand(args.num_envs, args.n, device=args.device) * 2 - 1
        obs = env.step(action)[0]

    def stats(rows):
        std, mean = torch.std_mean(torch.cat(rows), dim=0)
        return mean, std.clamp_min(0.01)
    return obs, stats(states), stats(privileged)


def train(args, env):
    sim = env.env
    names = list(sim.gym.get_actor_dof_names(sim.envs[0], sim.allegro_hands[0]))
    obs, stats, critic_stats = calibrate(env, args)
    torch.manual_seed(args.seed)
    actor, mean, std, init = load_actor(args, names, env, *stats)
    model = PPODiffusion(actor=actor, critic=Critic(obs["critic"].shape[1]),
                          horizon_steps=1, obs_dim=1024, action_dim=args.n, device=args.device,
                          denoising_steps=4, ft_denoising_steps=4, predict_epsilon=False,
                          denoised_clip_value=None, randn_clip_value=float("inf"),
                          gamma_denoising=0.99, clip_ploss_coef=0.02,
                          min_sampling_denoising_std=0.1, min_logprob_denoising_std=0.1)
    actor = model.actor_ft
    actor.rnn.flatten_parameters()
    optim = torch.optim.Adam([dict(params=actor.parameters(), lr=1e-5),
                              dict(params=model.critic.parameters(), lr=3e-4)], fused=True)
    cfg = dict(hand=args.hand, joint_names=names, policy_fields=list(env.actor_fields),
               ppo_training=env.protocol, seed=args.seed, denoise=4, steps=args.updates,
               arm=args.arm, source_hand=args.source, mapping=args.mapping, init=init,
               checkpoint=str(args.checkpoint), calibration_ticks=64, lanes=args.num_envs,
               ticks=16, epochs=2, minibatch_lanes=256, gamma=.998, gae_lambda=.95)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2))
    tracking = None
    if os.getenv("CROSS_WANDB_GROUP"):
        from cross_rl_track import open_run, log_row
        try:
            tracking = open_run(args.out, cfg)
        except Exception:
            # Keep the local history authoritative even during tracking outages.
            traceback.print_exc()
    times = torch.eye(args.n, device=args.device)
    memory = None
    pending = sim.reset_buf.bool().clone()
    clock = time.monotonic()
    for update in range(1, args.updates + 1):
        initial = memory
        rows = []
        with torch.no_grad():
            for _ in range(16):
                x = normalize(obs["policy"], mean, std)
                priv = normalize(obs["critic"], *critic_stats)
                z, memory = actor.encode(x[None], memory)
                sample, logs = model({"state": z, "times": times}, logprob_horizon=1)
                value = model.critic({"privileged": priv})
                obs, reward, end, timeout, info = env.step(sample.trajectories[:, 0].clamp(-1, 1))
                done = end | timeout
                goal = info["episode_cumulative"]["reach_goal_rew"] > 0
                rows.append((x, priv, sample.chains, logs, value, reward.clone(), done, ~pending, goal))
                pending = done
            x, priv, chains, logs, values, rewards, dones, valid, goals = map(torch.stack, zip(*rows))
            bootstrap = model.critic({"privileged": normalize(obs["critic"], *critic_stats)})
            adv = torch.zeros_like(values)
            gae = 0
            for t in reversed(range(16)):
                gae = rewards[t] + .998 * (~dones[t]) * (bootstrap + .95 * gae) - values[t]
                adv[t] = gae
                bootstrap = values[t]
            returns = adv + values
        metrics = []
        for epoch in range(2):
            for lanes in torch.randperm(args.num_envs, device=args.device).split(256):
                hidden = None if initial is None else tuple(h[:, lanes].contiguous() for h in initial)
                z, _ = actor.encode(x[:, lanes], hidden)
                keep = valid[:, lanes].flatten()
                def select(v):
                    return v[:, lanes].flatten(0, 1)[keep]
                cond = dict(state=z[keep].repeat_interleave(4, dim=0), times=times,
                            privileged=select(priv), repeat=4)
                c = select(chains)
                ids = torch.arange(4, device=args.device).repeat(len(c))
                def expand(v):
                    return select(v).repeat_interleave(4)
                pg, _, vf, clip, kl, ratio, _, _ = model.loss(
                    cond, c[:, :-1].flatten(0, 1), c[:, 1:].flatten(0, 1), ids,
                    expand(returns), expand(values), expand(adv), select(logs).flatten(0, 1),
                    reward_horizon=1)
                if update == 1 and not metrics and (abs(ratio - 1) > 1e-4 or kl > 1e-6):
                    raise RuntimeError(f"Likelihood replay failed: ratio {ratio}, KL {kl}")
                optim.zero_grad(set_to_none=True)
                (pg + vf).backward()
                norms = [nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                         for net in (actor, model.critic)]
                optim.step()
                metrics.append([pg.item(), vf.item(), clip, kl, ratio, *map(float, norms)])
        if update <= 3 or update % 20 == 0 or update == args.updates:
            row = dict(update=update, frames=update*16*args.num_envs, seconds=time.monotonic()-clock,
                       reward=float(rewards[valid].mean()), goals=int((valid & goals).sum()),
                       valid=int(valid.sum()), first_ratio=metrics[0][4], first_kl=metrics[0][3])
            for key, col in zip(("policy_loss", "value_loss", "clip", "kl", "ratio", "actor_norm",
                                 "critic_norm"), zip(*metrics)):
                row[key] = sum(col)/len(col)
            line = json.dumps(row, allow_nan=False)
            print(line, flush=True)
            with (args.out / "metrics.jsonl").open("a") as stream:
                print(line, file=stream)
            if tracking is not None:
                try:
                    log_row(tracking, row)
                except Exception:
                    traceback.print_exc()
                    tracking = None
        if update in (1, args.updates) or update % 512 == 0:
            tmp = args.out / "checkpoint.tmp"
            torch.save(dict(config=dict(cfg, steps=update), update=update, actor=actor.state_dict(),
                            mean=mean, std=std, critic=model.critic.state_dict(),
                            critic_stats=critic_stats, optimizer=optim.state_dict()), tmp)
            tmp.replace(args.out / "checkpoint.pt")
    if tracking is not None:
        tracking.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hand", choices=["allegro", "wuji", "sharpa"])
    p.add_argument("arm", choices=["random", "target20", "target40", "full", "high", "adapt"])
    p.add_argument("source")
    p.add_argument("mapping")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--updates", type=int, default=6144)
    p.add_argument("--seed", type=int, default=101)
    args = p.parse_args()
    args.n = {"allegro": 16, "wuji": 20, "sharpa": 22}[args.hand]
    args.device, args.num_envs = "cuda:0", 1024
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    env = make_dextreme(args)
    try:
        train(args, env)
    finally:
        env.close()
