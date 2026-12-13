"""Recover the actual training clock from each run, including pre-change runs."""
import json


def clock(folder):
    cfg = json.loads((folder / "config.json").read_text())
    filename = "scratch_model.json" if cfg.get("scratch_architecture") else "bc_model.json"
    bc = json.loads((folder / filename).read_text())
    ticks = bc["ticks_per_target"] * bc["act_steps"]
    update = cfg["num_envs"] * cfg["world_size"] * cfg["rollout_steps"] * ticks
    return cfg, bc, update


def group_name(root):
    if root.name.startswith("horizons-"):
        return root.name
    return "dex1b-" + root.name.split("-")[-1]
