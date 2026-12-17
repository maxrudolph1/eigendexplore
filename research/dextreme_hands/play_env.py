"""Evaluate the adapted Isaac Gym hands with fixed play ranges."""

import os
from pathlib import Path

import torch


class DextremeEnv:
    def __init__(self, env, actor_fields, critic_fields, protocol=None):
        self.protocol = protocol
        self.env = env
        self.actor_fields = tuple(actor_fields)
        self.critic_fields = tuple(critic_fields)

    def _observations(self, obs):
        return {
            "policy": torch.cat([obs[name] for name in self.actor_fields], dim=-1),
            "critic": torch.cat([obs[name] for name in self.critic_fields], dim=-1),
        }

    def reset(self, *, seed):
        initial = self.env.reset()
        if self.protocol is not None:
            return self._observations(initial), {}
        # The native task initializes and resets in pre_physics_step.
        action = torch.zeros(
            (self.env.num_envs, self.env.num_actions), device=self.env.rl_device
        )
        obs, _, _, _ = self.env.step(action)
        return self._observations(obs), {}

    def step(self, action):
        obs, reward, done, extras = self.env.step(action)
        done = done.bool()
        timeout = extras["time_outs"].bool() & done
        return self._observations(obs), reward, done & ~timeout, timeout, extras

    def close(self):
        close = getattr(self.env, "close", None)
        if close is not None:
            close()


def make_dextreme(args, *, cameras=False):
    if os.getenv("PPO_TASK_CONFIG"):
        from training_env import make_training_env
        if os.getenv("FIXED_PLAY") or cameras:
            raise ValueError("PPO training distribution requires headless collection or scoring")
        return make_training_env(args)
    import isaacgymenvs
    from hydra import compose, initialize_config_dir
    from isaacgymenvs.utils.utils import set_seed

    seed = args.seed + getattr(args, "rank", 0)
    overrides = [
        "task=AllegroHandDextremeADR",
        f"seed={seed}",
        f"+task.rl_device={args.device}",
        f"task.env.numEnvs={args.num_envs}",
        f"task.env.numActions={args.n}",
        "task.env.random_network_adversary.enable=False",
        "task.env.actionPenaltyScale=0",
        "task.env.actionDeltaPenaltyScale=0",
        "task.task.adr.params.action_delay_prob.init_range=[0,0]",
        "task.task.adr.params.action_delay_prob.limits=[0,0]",
        "task.task.adr.params.action_delay_prob.delta=0.0",
    ]
    if args.hand == "allegro":
        overrides.append("task.env.asset.assetFileName=urdf/kuka_allegro_description/allegro_v4_caps.urdf")
    else:
        overrides.extend([
            f"task.env.asset.assetFileName={args.hand}/hand.urdf",
            "task.env.startObjectPoseDY=-0.085",
            "task.env.startObjectPoseDZ=0.068",
        ])
    if os.getenv("FIXED_PLAY"):
        import yaml

        spec = yaml.safe_load(
            (
                Path(__file__).resolve().parents[2]
                / "src/action_bench/presets/dextreme.yaml"
            ).read_text()
        )
        overrides.extend(
            [
                "task.env.randomizeInitialProgress=False",
                "task.env.maxConsecutiveSuccesses=30",
                "task.env.actionsMovingAverage.range=[0.1878,0.1878]",
                "task.task.adr.update_adr_ranges=False",
            ]
        )
        overrides.extend(
            f"task.task.adr.params.{key}.init_range=[{lo},{hi}]"
            for key, (lo, hi) in spec["play_adr_ranges"].items()
        )
    if cameras:
        overrides.append("task.env.enableCameraSensors=True")
    cfg_dir = Path(isaacgymenvs.__file__).resolve().parent / "cfg"
    with initialize_config_dir(config_dir=str(cfg_dir)):
        cfg = compose(config_name="config", overrides=overrides)
    set_seed(seed)
    env = isaacgymenvs.make(
        seed=seed,
        task="AllegroHandDextremeADR",
        num_envs=args.num_envs,
        sim_device=args.device,
        rl_device=args.device,
        headless=True,
        force_render=False,
        cfg=cfg,
        graphics_device_id=0 if cameras else -1,
    )
    params = cfg.train.params
    return DextremeEnv(
        env, params.network.inputs, params.config.central_value_config.network.inputs
    )
