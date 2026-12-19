"""Save time-major PPO demonstrations from the joint-absolute DeXtreme teacher."""

import argparse
import hashlib
import json
import os
from pathlib import Path


def collect(args, torch):
    if args.hand:
        from play_env import make_dextreme
        from score import ppo_actor
    else:
        from env.dextreme import make_dextreme
        from score_1b import ppo_actor

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if ck["frame"] != 1000734720 or ck["epoch"] != 20360:
        raise ValueError("Expected the final 1B PPO checkpoint")
    if any("eigendexplore" in k for k in ck["model"]):
        raise ValueError("Expected vanilla PPO weights")
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    env = make_dextreme(args)
    try:
        protocol = getattr(env, "protocol", None)
        if args.hand and (protocol is None or args.checkpoint != Path(os.environ["PPO_TEACHER"]).resolve()):
            raise ValueError("Collection requires the selected PPO training environment and teacher")
        obs, _ = env.reset(seed=args.seed)
        width = obs["policy"].shape[-1]
        if width != 2 * args.n + 18:
            raise ValueError("Unexpected teacher observation width")
        if args.hand:
            sim = env.env
            names = list(sim.gym.get_actor_dof_names(sim.envs[0], sim.allegro_hands[0]))
            if names != json.loads(args.joints.read_text()):
                raise ValueError("Simulator and teacher joint order differ")
        else:
            names = json.loads((args.bundle / "manifest.json").read_text())["host_joint_names"]
        actor = ppo_actor(args, ck, width)
        shape = (args.ticks, args.num_envs)
        data = {
            k: torch.empty((*shape, *dims), dtype=dtype, device=args.device)
            for k, dims, dtype in [
                ("states", (width,), torch.float32),
                ("actions", (args.n,), torch.float32),
                ("reward", (), torch.float32),
                ("terminated", (), torch.bool),
                ("timeout", (), torch.bool),
                ("goal", (), torch.bool),
            ]
        }
        done = None
        for t in range(args.ticks):
            data["states"][t].copy_(obs["policy"])
            action = actor(obs, None if protocol else done)[:, 0]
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
        meta = {
            "schema": 1,
            "teacher": args.checkpoint.name,
            "sha256": digest,
            "frame": ck["frame"],
            "policy_fields": list(env.actor_fields),
            "joint_names": names,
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
        if protocol:
            meta["ppo_training"] = protocol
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
    parser.add_argument("--hand", choices=["allegro", "wuji", "sharpa"])
    parser.add_argument("--joints", type=Path)
    args = parser.parse_args()
    args.checkpoint = args.checkpoint.resolve(strict=True)
    args.output = args.output.resolve()
    if args.output.exists() or args.ticks < 1:
        parser.error("Use a fresh output and positive tick count")
    args.device, args.num_envs = "cuda:0", 1024
    args.n = {"wuji": 20, "sharpa": 22}.get(args.hand, 16)
    if args.hand:
        if not args.joints:
            parser.error("--hand requires --joints and the matching host working directory")
    else:
        ed = Path(os.environ["ED"])
        args.bundle = ed / "allegro1024"
        os.chdir(json.loads((ed / "dextreme/installation.json").read_text())["host"])
    import isaacgym  # noqa: F401  # Must load before torch.
    import torch

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    with torch.no_grad():
        collect(args, torch)
