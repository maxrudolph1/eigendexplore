"""Audit actual PPO launch overrides against the staged DPPO task before simulation."""
from pathlib import Path
import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import isaacgym
import isaacgymenvs
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from env.dextreme import make_dextreme

root = Path(sys.argv[1]).resolve()
ed = Path(os.environ["ED"])
host = Path(isaacgymenvs.__file__).resolve().parent
os.chdir(host.parent)
dppo = json.loads(next(root.glob("*-ft*/config.json")).read_text())
args = SimpleNamespace(bundle=ed / "allegro1024", num_envs=dppo["num_envs"], device="cuda:0", seed=dppo["seed"])
with patch.object(isaacgymenvs, "make") as make:
    make_dextreme(args)
    reference = make.call_args.kwargs["cfg"]


def task(cfg):
    result = OmegaConf.to_container(cfg.task, resolve=False)
    result.pop("rl_device", None)
    result["env"].pop("numEnvs")
    return result


for name in ("joint_absolute", "eigendexplore"):
    launch = json.loads((root / name / "launch.json").read_text())
    assert launch["host_commit"] == dppo["host_commit"]
    assert launch["num_envs"] == dppo["num_envs"] * dppo["world_size"]
    assert launch["seed"] == dppo["seed"]
    overrides = [s for s in launch["command"] if s.startswith(("task=", "task.", "seed=", "headless=", "force_render="))]
    with initialize_config_dir(config_dir=str(host / "cfg")):
        cfg = compose(config_name="config", overrides=overrides)
    assert task(cfg) == task(reference)
    assert cfg.train.params.config.reward_shaper.scale_value == 1
    assert cfg.task.env.reachGoalBonus == 250
    print(name, "matches DPPO task, reward and termination settings")
