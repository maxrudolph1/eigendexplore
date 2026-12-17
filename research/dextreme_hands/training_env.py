"""Use the PPO task and its final ADR distribution without adapting to a student."""

import json
import os
from pathlib import Path
from unittest.mock import patch

import torch


def sample_training_ranges(self, rand_envs, adr_objective):
    # The host's update_adr_ranges=False branch makes all lanes rollout workers.
    # Retain the training sampler, including boundary workers, without moving limits.
    self.recycle_envs(rand_envs)
    for name in self.adr_tensor_values:
        self.sample_adr_tensor(name, rand_envs)


def make_training_env(args):
    import isaacgymenvs
    from isaacgymenvs.tasks.dextreme.adr_vec_task import ADRVecTask, RolloutWorkerModes
    from isaacgymenvs.utils.utils import set_seed
    from omegaconf import OmegaConf
    from play_env import DextremeEnv

    cfg = OmegaConf.load(os.environ["PPO_TASK_CONFIG"])
    checkpoint = Path(os.environ["PPO_TEACHER"])
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ck["env_state"]
    adr = cfg.task.task.adr
    if (cfg.task.env.numActions != args.n or not adr.use_adr or not cfg.task.task.randomize
            or cfg.train.params.config.zero_rnn_on_done or adr.adr_extended_boundary_sample
            or cfg.task.env.useRelativeControl or not cfg.task.env.randomizeInitialProgress
            or ck["frame"] != 1000734720 or ck["epoch"] != 20360):
        raise ValueError("Expected the native 1B absolute PPO training configuration")
    if set(adr.params) != set(state["adr_params"]):
        raise ValueError("PPO task and saved ADR keys differ")
    ranges = {}
    for name, param in state["adr_params"].items():
        if list(adr.params[name].init_range) != list(param["init_range"]):
            raise ValueError(f"PPO initial range mismatch for {name}")
        ranges[name] = list(param["range"])
        adr.params[name].init_range = ranges[name]
    adr.update_adr_ranges = False
    ema = float(state["act_moving_average"])
    cfg.task.env.actionsMovingAverage.range = [ema, ema]
    cfg.task.env.numEnvs = args.num_envs
    cfg.seed = args.seed
    cfg.task.rl_device = args.device
    set_seed(args.seed)
    with patch.object(ADRVecTask, "adr_update", sample_training_ranges):
        env = isaacgymenvs.make(
            seed=args.seed, task="AllegroHandDextremeADR", num_envs=args.num_envs,
            sim_device=args.device, rl_device=args.device, headless=True,
            force_render=False, cfg=cfg, graphics_device_id=0,
        )
    env.adr_update = sample_training_ranges.__get__(env)
    if (env.update_adr_ranges or env.act_moving_average != ema or
            not env.randomize_initial_progress or env.max_consecutive_successes != 50 or
            {k: list(p["range"]) for k, p in env.adr_params.items()} != ranges):
        raise RuntimeError("Simulator differs from the teacher's training distribution")
    protocol = dict(teacher=checkpoint.name, frame=ck["frame"], ranges=ranges,
                    action_ema=ema, max_consecutive_goals=env.max_consecutive_successes,
                    randomize_initial_progress=env.randomize_initial_progress,
                    boundary_fraction_config=env.worker_adr_boundary_fraction,
                    zero_rnn_on_done=False, asset=cfg.task.env.asset.assetFileName)
    boundary = int((env.worker_types == RolloutWorkerModes.ADR_BOUNDARY).sum())
    print("Verified PPO training distribution", json.dumps(protocol), "boundary workers", boundary)
    params = cfg.train.params
    return DextremeEnv(env, params.network.inputs,
                       params.config.central_value_config.network.inputs, protocol)
