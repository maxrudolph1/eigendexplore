"""Capture measured Allegro joint angles for offline kinematics, in simulator order."""

import argparse
import os
from pathlib import Path

import isaacgym  # noqa: F401  Load before torch.
import numpy as np
import torch

from play_env import make_dextreme
from score import ppo_actor


@torch.no_grad()
def capture(output):
    args = argparse.Namespace(hand="allegro", n=16, seed=810, device="cuda:0", num_envs=1024)
    ck = torch.load(os.environ["PPO_TEACHER"], map_location="cpu", weights_only=False)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    env = make_dextreme(args)
    try:
        obs, _ = env.reset(seed=args.seed)
        sim = env.env
        names = sim.gym.get_actor_dof_names(sim.envs[0], sim.allegro_hands[0])
        actor = ppo_actor(args, ck, obs["policy"].shape[-1])
        q = torch.empty(256, 32, 16, device=args.device)
        for t in range(len(q)):
            obs, *_ = env.step(actor(obs)[:, 0])
            q[t].copy_(sim.dof_pos[:32])
        with output.open("xb") as stream:
            np.savez(stream, joint_names=np.asarray(names), q=q.cpu().numpy())
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    capture(parser.parse_args().output)
