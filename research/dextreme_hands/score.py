"""Evaluate frozen DeXtreme policies on the same seeded, capped first episodes."""

import argparse
import hashlib
import json
import os
from pathlib import Path


TERMS = (
    "dist_rew",
    "rot_rew",
    "action_penalty",
    "action_delta_penalty",
    "velocity_penalty",
    "reach_goal_rew",
    "fall_rew",
    "timeout_rew",
)


def ppo_actor(args, ck, width):
    import yaml
    from rl_games.algos_torch.model_builder import ModelBuilder

    params = yaml.safe_load(
        Path("isaacgymenvs/cfg/train/AllegroHandDextremeADRPPO.yaml").read_text()
    )["params"]
    model = (
        ModelBuilder()
        .load(params)
        .build(
            dict(
                input_shape=(width,),
                actions_num=args.n,
                num_seqs=args.num_envs,
                value_size=1,
                normalize_input=True,
                normalize_value=True,
            )
        )
    )
    # The two policies have identical mean heads. EigenDExplore adds covariance parameters only.
    state = {
        k.split("_orig_mod.")[-1]: v
        for k, v in ck["model"].items()
        if "eigendexplore" not in k
    }
    model.load_state_dict(state, strict=True)
    model.to(args.device).eval()
    hidden = tuple(x.to(args.device) for x in model.get_default_rnn_state())

    def predict(obs, reset=None):
        nonlocal hidden
        if reset is not None:
            hidden = tuple(x.masked_fill(reset[None, :, None], 0) for x in hidden)
        mu, _, _, hidden = model.a2c_network(
            {
                "obs": model.norm_obs(obs["policy"]),
                "rnn_states": hidden,
                "seq_length": 1,
            }
        )
        return mu[:, None].clamp(-1, 1)

    return predict


def evaluate(
    args,
    torch,
    student_factory=None,
):
    from play_env import make_dextreme

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=student_factory is not None)
    if student_factory is None:
        steps = ck["epoch"] * 49152
        assert steps == ck["frame"] == args.steps
        assert all(torch.isfinite(x).all() for x in ck["model"].values())
    else:
        steps = 0
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base = make_dextreme(args)
    try:
        env = base
        training = base.protocol is not None
        if training and student_factory is None and not args.checkpoint.samefile(os.environ["PPO_TEACHER"]):
            raise ValueError("Teacher differs from the PPO training checkpoint")
        if student_factory is not None and ck["config"].get("ppo_training") != base.protocol:
            raise ValueError("Student and simulator training distributions differ")
        obs, _ = env.reset(seed=args.seed)
        import numpy as np

        np.save(args.output.with_suffix(".initial.npy"), obs["policy"].cpu().numpy())
        initial = hashlib.sha256(obs["policy"].cpu().numpy().tobytes()).hexdigest()
        width = obs["policy"].shape[-1]
        assert width == args.n * 2 + 18
        if student_factory is None:
            predict = ppo_actor(args, ck, width)
        else:
            sim = env.env
            names = list(sim.gym.get_actor_dof_names(sim.envs[0], sim.allegro_hands[0]))
            if names != ck["config"]["joint_names"] or list(env.actor_fields) != ck["config"]["policy_fields"]:
                raise ValueError("Student joint order or observation fields differ from simulator")
            predict = student_factory(ck, obs, args.device, 1)
        alive = torch.ones(args.num_envs, device=args.device, dtype=torch.bool)
        started = torch.full_like(alive, not training)
        names = ("return", "length", "goals") + TERMS
        totals = torch.zeros(
            (len(names), args.num_envs), dtype=torch.float64, device=args.device
        )
        for t in range(args.cap):
            if student_factory is not None:
                predict.observe(obs)
            command = predict(obs)[:, 0].masked_fill(~alive[:, None], 0)
            # ADR applies a physical reset one step after selecting new parameters.
            # Discard the initial randomized-progress episode and retain RNN state.
            if training and t > 0:
                started |= env.env.apply_reset_buf.bool()
            counted = alive & started
            obs, reward, end, timeout, extras = env.step(command)
            terms = extras["episode_cumulative"]
            totals[0].add_(reward * counted)
            totals[1].add_(counted)
            totals[2].add_((terms["reach_goal_rew"] > 0) & counted)
            totals[3:].add_(torch.stack([terms[k] for k in TERMS]) * counted)
            alive.logical_and_(~((end | timeout) & started))
            if t % 40 == 39 and not alive.any():
                break
        if args.cap >= 12000 and alive.any():
            raise RuntimeError("Full episode evaluation ended with active lanes")
        totals = totals.cpu()
        assert torch.isfinite(totals).all()
        torch.testing.assert_close(totals[0], totals[3:].sum(0), atol=1e-3, rtol=1e-5)
        torch.testing.assert_close(
            totals[2] * base.env.reach_goal_bonus,
            totals[3 + TERMS.index("reach_goal_rew")],
        )
        means = totals.mean(1).tolist()
        metrics = dict(
            environment_steps=steps,
            mean_episodic_return=means[0],
            mean_episode_length=means[1],
            goals_per_episode=means[2],
            success_rate=(totals[2] > 0).double().mean().item(),
            mean_step_reward=means[0] / means[1],
            capped_fraction=alive.double().mean().item(),
            return_se=totals[0].std().item() / args.num_envs**0.5,
            goals_per_1000_steps=1000 * means[2] / means[1],
        )
        metrics.update(
            {"episode_cumulative/" + key: value for key, value in zip(TERMS, means[3:])}
        )
        return dict(
            hand=args.hand,
            ppo_training=base.protocol,
            episode="after_startup" if training else "first",
            initial_sha256=initial,
            cap=args.cap,
            checkpoint=str(args.checkpoint),
            seed=args.seed,
            num_envs=args.num_envs,
            metrics=metrics,
        )
    finally:
        base.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hand", choices=("allegro", "wuji", "sharpa"))
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("steps", type=int)
    parser.add_argument("--seed", type=int, default=202)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--student", action="store_true")
    args = parser.parse_args()
    args.n = {"allegro": 16, "wuji": 20, "sharpa": 22}[args.hand]
    args.device, args.num_envs = "cuda:0", 1024
    args.cap = (26000 if os.getenv("PPO_TASK_CONFIG") else 12000) if args.full else 480
    import isaacgym
    import torch

    factory = None
    if args.student:
        from recurrent import RecurrentStudent
        factory = RecurrentStudent
    with torch.no_grad():
        result = evaluate(args, torch, factory)
    print(result)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if (os.getenv("CROSS_WANDB_GROUP") and args.student and args.full
            and args.output.name == "full-505.json" and args.seed == 505):
        from cross_rl_track import publish
        publish(args.output.parent)
