"""Record aligned state and command pairs from a hand teacher training distribution."""

import argparse
import json
import os
from pathlib import Path

import isaacgym  # noqa: F401
import numpy as np
import torch

from allegro_to_wuji import SOURCE
from play_env import make_dextreme
from score import ppo_actor


@torch.no_grad()
def collect(root, split, seed, ticks, lanes, hand, order):
    args = argparse.Namespace(hand=hand, n=len(order), seed=seed, device="cuda:0", num_envs=1024)
    ck = torch.load(os.environ["PPO_TEACHER"], map_location="cpu", weights_only=False)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    env = make_dextreme(args)
    try:
        obs, _ = env.reset(seed=seed)
        sim = env.env
        names = list(sim.gym.get_actor_dof_names(sim.envs[0], sim.allegro_hands[0]))
        if names != order or not env.protocol or env.actor_fields[-1] != "last_actions":
            raise ValueError("Expected the native hand training environment")
        actor = ppo_actor(args, ck, obs["policy"].shape[-1])
        limits = torch.stack([sim.hand_dof_lower_limits, sim.hand_dof_upper_limits])
        q = torch.empty(ticks, lanes, args.n, device=args.device)
        actions = torch.empty_like(q)
        done = torch.empty(ticks, lanes, dtype=torch.bool, device=args.device)
        discrepancy = torch.zeros((), device=args.device)
        for t in range(ticks):
            q[t].copy_(sim.dof_pos[:lanes])
            command = actor(obs)[:, 0]
            actions[t].copy_(command[:lanes])
            obs, _, end, timeout, _ = env.step(command)
            done[t].copy_((end | timeout)[:lanes])
            diff = obs["policy"][:lanes, -args.n:] - actions[t]
            discrepancy = torch.maximum(discrepancy, diff.abs().max())
        if discrepancy.item() != 0 or not torch.isfinite(q).all() or not actions.abs().max() <= 1:
            raise ValueError("Invalid joint samples or action alignment")
        metadata = dict(seed=seed, hz=30, split=split, lanes=lanes, ticks=ticks,
                        ppo_training=env.protocol, max_alignment_error=discrepancy.item())
        with (root / (split + ".npz")).open("xb") as stream:
            np.savez(stream, q=q.cpu().numpy(), actions=actions.cpu().numpy(), done=done.cpu().numpy(),
                     limits=limits.cpu().numpy(), joint_names=names, metadata=json.dumps(metadata))
        print("Collected", split, ticks * lanes, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=("train", "valid"))
    parser.add_argument("--shard", type=int, choices=range(10))
    parser.add_argument("--hand", choices=("allegro", "sharpa", "wuji"), default="allegro")
    parser.add_argument("--joints", type=Path)
    args = parser.parse_args()
    order = json.loads(args.joints.read_text()) if args.joints else SOURCE
    if len(order) != {"allegro": 16, "wuji": 20, "sharpa": 22}[args.hand]:
        parser.error("Provide the corresponding --joints list")
    spec = {"train": (810, 512, 256), "valid": (910, 256, 128)}
    if args.shard is None:
        collect(args.root, args.split, *spec[args.split], args.hand, order)
    elif args.split == "train":
        collect(args.root, f"train-{args.shard}", 810 + args.shard, 1024, 1024, args.hand, order)
    else:
        parser.error("Only training data can be sharded")
