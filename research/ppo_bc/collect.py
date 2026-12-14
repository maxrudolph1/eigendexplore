"""Save time-major PPO demonstrations from the joint-absolute DeXtreme teacher."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from score_1b import ppo_actor


def collect(args, torch):
    from env.dextreme import make_dextreme

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if ck["frame"] != 1000734720 or ck["epoch"] != 20360:
        raise ValueError("Expected the final 1B PPO checkpoint")
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    env = make_dextreme(args)
    try:
        obs, _ = env.reset(seed=args.seed)
        width = obs["policy"].shape[-1]
        actor = ppo_actor(args, ck, width)
        shape = (args.ticks, args.num_envs)
        data = {
            k: torch.empty((*shape, *dims), dtype=dtype, device=args.device)
            for k, dims, dtype in [
                ("states", (width,), torch.float32),
                ("actions", (16,), torch.float32),
                ("reward", (), torch.float32),
                ("terminated", (), torch.bool),
                ("timeout", (), torch.bool),
                ("goal", (), torch.bool),
            ]
        }
        done = None
        for t in range(args.ticks):
            data["states"][t].copy_(obs["policy"])
            action = actor(obs, done)[:, 0]
            data["actions"][t].copy_(action)
            obs, reward, end, timeout, info = env.step(action)
            data["reward"][t].copy_(reward)
            data["terminated"][t].copy_(end)
            data["timeout"][t].copy_(timeout)
            data["goal"][t].copy_(info["episode_cumulative"]["reach_goal_rew"] > 0)
            done = end | timeout
            if (t + 1) % 512 == 0:
                print("ticks", t + 1, "goals", int(data["goal"][: t + 1].sum()))
        for key in ("states", "actions", "reward"):
            if not torch.isfinite(data[key]).all():
                raise ValueError(key)
        manifest = json.loads((args.bundle / "manifest.json").read_text())
        meta = {
            "schema": 1,
            "teacher": args.checkpoint.name,
            "sha256": digest,
            "frame": ck["frame"],
            "policy_fields": list(env.actor_fields),
            "joint_names": manifest["host_joint_names"],
            "seed": args.seed,
            "ticks": args.ticks,
            "lanes": args.num_envs,
            "hz": 30,
            "split": args.split,
            "transitions": args.ticks * args.num_envs,
            "goals": int(data["goal"].sum()),
            "done_ticks": int((data["terminated"] | data["timeout"]).sum()),
            "mean_step_reward": data["reward"].mean().item(),
        }
        tmp = args.output.with_suffix(".tmp")
        torch.save({k: v.cpu() for k, v in data.items()}, tmp)
        tmp.replace(args.output)
        args.output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
        print(json.dumps(meta))
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("split", choices=["train", "valid"])
    parser.add_argument("seed", type=int)
    parser.add_argument("ticks", type=int)
    args = parser.parse_args()
    args.checkpoint = args.checkpoint.resolve(strict=True)
    args.output = args.output.resolve()
    if args.output.exists() or args.ticks < 1:
        parser.error("Use a fresh output and positive tick count")
    args.device, args.num_envs = "cuda:0", 1024
    ed = Path(os.environ["ED"])
    args.bundle = ed / "allegro1024"
    os.chdir(json.loads((ed / "dextreme/installation.json").read_text())["host"])
    import isaacgym  # noqa: F401  # Must load before torch.
    import torch

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    with torch.no_grad():
        collect(args, torch)
