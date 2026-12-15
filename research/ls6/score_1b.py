"""Evaluate frozen DeXtreme policies on the same seeded first episodes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from horizon import clock

# The Allegro task allows 50 goals, each with a 240-tick timeout.
# Reject unfinished runs even if the task settings change.
FULL_LIMIT = 50 * 240
CONTROLS = ("joint_absolute", "eigendexplore")
TERMS = ("dist_rew", "rot_rew", "action_penalty", "action_delta_penalty",
         "velocity_penalty", "reach_goal_rew", "fall_rew", "timeout_rew")


def ppo_actor(args, ck, width):
    import yaml
    from rl_games.algos_torch.model_builder import ModelBuilder
    params = yaml.safe_load(Path("isaacgymenvs/cfg/train/AllegroHandDextremeADRPPO.yaml").read_text())["params"]
    model = ModelBuilder().load(params).build(dict(input_shape=(width,), actions_num=16,
        num_seqs=args.num_envs, value_size=1, normalize_input=True, normalize_value=True))
    # The two policies have identical mean heads. EigenDExplore adds covariance parameters only.
    state = {k.split("_orig_mod.")[-1]: v for k, v in ck["model"].items()
             if "eigendexplore" not in k}
    model.load_state_dict(state, strict=True)
    model.to(args.device).eval()
    hidden = tuple(x.to(args.device) for x in model.get_default_rnn_state())

    def predict(obs, reset=None):
        nonlocal hidden
        if reset is not None:
            hidden = tuple(x.masked_fill(reset[None, :, None], 0) for x in hidden)
        mu, _, _, hidden = model.a2c_network({"obs": model.norm_obs(obs["policy"]),
                                              "rnn_states": hidden, "seq_length": 1})
        return mu[:, None].clamp(-1, 1)
    return predict


def evaluate(args, torch, student_factory=None):
    from env.dextreme import make_dextreme
    from env.dexterous_dppo import build_model, condition, scratch_actor
    from env.egostand_bc import load_actor, JointHistoryEnv
    control = student_factory is None and args.run.name in CONTROLS
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=not control)
    if student_factory is not None:
        steps = 0  # Offline BC has taken no RL steps.
    elif control:
        steps = ck["epoch"] * 49152
        assert steps == ck["frame"]
    else:
        cfg, execution, update = clock(args.run)
        steps = ck["iteration"] * update
    if args.steps is not None:
        assert steps == args.steps, (args.steps, steps)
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
        if student_factory is not None:
            predict = student_factory(ck, obs, args.device, args.execute)
        elif control:
            predict = ppo_actor(args, ck, width)
        else:
            args.act_steps = execution["act_steps"]
            args.ticks_per_target = execution["ticks_per_target"]
            if cfg.get("scratch_architecture"):
                bc = execution
                actor = scratch_actor(bc["architecture"], width, bc["horizon"])
            else:
                args.bc_source, args.bc_checkpoint = Path(cfg["bc_source"]), Path(cfg["bc_checkpoint"])
                actor, bc, limits = load_actor(args, width)
                env = JointHistoryEnv(base, limits, args, bc)
                obs = env.initialize(obs)
            model = build_model(obs, 16, args.device, actor, bc["horizon"], bc["denoise"],
                                bc["ft_denoising_steps"] if cfg.get("scratch_architecture") else cfg["ft_denoising_steps"]).eval()
            model.actor_ft.load_state_dict(ck["actor"])
            transform = ck["hand_transform"].to(args.device)

            def predict(obs):
                actions = model(condition(obs), deterministic=True).trajectories[:, :args.act_steps]
                return (actions @ transform).clamp(-1, 1).repeat_interleave(args.ticks_per_target, dim=1)

        # Separate the denoiser RNG from the simulator's randomization stream.
        torch.manual_seed(args.seed + 1)
        policy_rng = torch.Generator(device=args.device).manual_seed(args.seed + 2).get_state()
        alive = torch.ones(args.num_envs, device=args.device, dtype=torch.bool)
        names = ("return", "length", "goals") + TERMS
        totals = torch.zeros((len(names), args.num_envs), dtype=torch.float64, device=args.device)
        for t in range(args.cap):
            if student_factory is not None:
                predict.observe(obs)
            if not t or offset == actions.shape[1]:
                simulation_rng = torch.cuda.get_rng_state()
                torch.cuda.set_rng_state(policy_rng)
                actions = predict(obs)
                policy_rng = torch.cuda.get_rng_state()
                torch.cuda.set_rng_state(simulation_rng)
                offset = 0
            command = actions[:, offset].masked_fill(~alive[:, None], 0)
            offset += 1
            obs, reward, end, timeout, extras = env.step(command)
            terms = extras["episode_cumulative"]
            if getattr(args, "record_tick", None) is not None:
                args.record_tick(base.env, reward, end, timeout, terms)
            totals[0].add_(reward * alive)
            totals[1].add_(alive)
            totals[2].add_((terms["reach_goal_rew"] > 0) & alive)
            totals[3:].add_(torch.stack([terms[k] for k in TERMS]) * alive)
            alive.logical_and_(~(end | timeout))
            if getattr(args, "full", False) and (t + 1) % 500 == 0:
                print("tick", t + 1, "active", alive.sum().item(), flush=True)
            if t % 40 == 39 and not alive.any():
                break
        if getattr(args, "full", False) and alive.any():
            raise RuntimeError("Incomplete episodes at safety limit")
        totals = totals.cpu()
        assert torch.isfinite(totals).all()
        torch.testing.assert_close(totals[0], totals[3:].sum(0), atol=1e-3, rtol=1e-5)
        torch.testing.assert_close(totals[2] * base.env.reach_goal_bonus, totals[3 + TERMS.index("reach_goal_rew")])
        means = totals.mean(1).tolist()
        metrics = dict(environment_steps=steps, mean_episodic_return=means[0],
            mean_episode_length=means[1], goals_per_episode=means[2],
            success_rate=(totals[2] > 0).double().mean().item(),
            mean_step_reward=means[0] / means[1], capped_fraction=alive.double().mean().item(),
            return_se=totals[0].std().item() / args.num_envs**0.5,
            goals_per_1000_steps=1000 * means[2] / means[1])
        metrics.update({"episode_cumulative/" + key: value for key, value in zip(TERMS, means[3:])})
        return dict(condition=args.run.name, seed=args.seed, cap=args.cap, num_envs=args.num_envs,
                    initial_observation_sha256=initial, metrics=metrics)
    finally:
        base.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("run", "checkpoint", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int, default=202)
    parser.add_argument("--full", action="store_true", help="Require all first episodes to terminate")
    args = parser.parse_args()
    args.cap, args.num_envs = (FULL_LIMIT if args.full else 480), 1024
    args.device, args.mock = "cuda:0", False
    ed = Path(os.environ["ED"])
    args.bundle = ed / "allegro1024"
    for name in ("run", "checkpoint", "output"):
        setattr(args, name, getattr(args, name).resolve())
    if args.full and args.output.exists():
        parser.error("Choose a fresh output for full episodes")
    os.chdir(json.loads((ed / "dextreme/installation.json").read_text())["host"])
    import isaacgym
    import torch
    with torch.no_grad():
        result = evaluate(args, torch)
    print(json.dumps(result), flush=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.output)
