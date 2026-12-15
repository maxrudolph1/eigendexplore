"""Record fresh DeXtreme first episodes for mesh replay, using the shared evaluator."""

import argparse
import json
import os
from pathlib import Path

from score_1b import evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--teacher", type=Path)
    p.add_argument("--execute", type=int, default=1)
    p.add_argument("--seed", type=int, default=303)
    p.add_argument("--cap", type=int, default=600)
    args = p.parse_args()
    args.run, args.output = args.run.resolve(), args.output.resolve()
    args.checkpoint = args.teacher.resolve() if args.teacher else args.run / "checkpoint.pt"
    args.steps = 1000734720 if args.teacher else 0
    args.device, args.num_envs, args.mock = "cuda:0", 1024, False
    ed = Path(os.environ["ED"])
    args.bundle = ed / "allegro1024"
    if args.output.exists():
        p.error("Choose a fresh output")
    os.chdir(json.loads((ed / "dextreme/installation.json").read_text())["host"])
    import isaacgym  # noqa: F401
    import numpy as np
    import torch

    factory = None
    if not args.teacher:
        cfg = json.loads((args.run / "config.json").read_text())
        if cfg.get("architecture") == "ppo_lstm":
            from recurrent import RecurrentStudent as factory
        else:
            from student import Student as factory

    frames, links = [], []

    def record(env, reward, end, timeout, terms):
        if not links:
            links.extend(env.gym.get_actor_rigid_body_names(env.envs[0], 0))
            assert len(links) == env.num_hand_bodies
        # Copy before the next physics update. Store first 64 lanes at 30 Hz.
        n = 64
        frames.append(
            torch.cat(
                (
                    env.rigid_body_states[:n, : len(links), :7].flatten(1),
                    env.object_pose[:n],
                    env.goal_pose[:n],
                    env.hand_random_params[:n, :1],
                    env.cube_random_params[:n, :1],
                    reward[:n, None],
                    terms["reach_goal_rew"][:n, None],
                    end[:n, None],
                    timeout[:n, None],
                ),
                dim=1,
            )
        )

    args.record_tick = record
    with torch.no_grad():
        meta = evaluate(args, torch, student_factory=factory)
        x = torch.stack(frames).cpu().numpy()
    assert np.isfinite(x).all()
    meta.update(execute=args.execute, fps=30)
    with args.output.with_suffix(".tmp").open("wb") as f:
        np.savez(
            f,
            links=links,
            poses=x[:, :, :-6].reshape(len(x), 64, -1, 7),
            scale=x[:, :, -6:-4],
            reward=x[:, :, -4],
            bonus=x[:, :, -3],
            end=x[:, :, -2],
            timeout=x[:, :, -1],
            metadata=json.dumps(meta),
        )
    args.output.with_suffix(".tmp").replace(args.output)
    print(links, x.shape, x[0, 0, -6:])


if __name__ == "__main__":
    main()
