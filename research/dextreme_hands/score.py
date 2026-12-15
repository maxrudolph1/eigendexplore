"""Evaluate frozen DeXtreme policies on the same seeded, capped first episodes."""

import argparse
import hashlib
import json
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
):
    from play_env import make_dextreme

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    steps = ck["epoch"] * 49152
    assert steps == ck["frame"] == args.steps
    assert all(torch.isfinite(x).all() for x in ck["model"].values())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base = make_dextreme(args)
    try:
        env = base
        obs, _ = env.reset(seed=args.seed)
        import numpy as np

        np.save(args.output.with_suffix(".initial.npy"), obs["policy"].cpu().numpy())
        initial = hashlib.sha256(obs["policy"].cpu().numpy().tobytes()).hexdigest()
        width = obs["policy"].shape[-1]
        assert width == args.n * 2 + 18
        predict = ppo_actor(args, ck, width)
        alive = torch.ones(args.num_envs, device=args.device, dtype=torch.bool)
        names = ("return", "length", "goals") + TERMS
        totals = torch.zeros(
            (len(names), args.num_envs), dtype=torch.float64, device=args.device
        )
        for t in range(args.cap):
            command = predict(obs)[:, 0].masked_fill(~alive[:, None], 0)
            obs, reward, end, timeout, extras = env.step(command)
            terms = extras["episode_cumulative"]
            totals[0].add_(reward * alive)
            totals[1].add_(alive)
            totals[2].add_((terms["reach_goal_rew"] > 0) & alive)
            totals[3:].add_(torch.stack([terms[k] for k in TERMS]) * alive)
            alive.logical_and_(~(end | timeout))
            if t % 40 == 39 and not alive.any():
                break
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
            checkpoint=str(args.checkpoint),
            seed=args.seed,
            num_envs=args.num_envs,
            metrics=metrics,
        )
    finally:
        base.close()


if __name__ == "__main__":
    import isaacgym, torch, sys

    hand, out, ck, steps = sys.argv[1:]
    args = argparse.Namespace(
        hand=hand,
        n={"wuji": 20, "sharpa": 22}[hand],
        device="cuda:0",
        num_envs=1024,
        cap=480,
        output=Path(out),
        seed=202,
        checkpoint=Path(ck),
        steps=int(steps),
    )
    with torch.no_grad():
        result = evaluate(args, torch)
    print(result)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
