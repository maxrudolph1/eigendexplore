"""Check the LS6 comparison protocol against local training artifacts."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import yaml
from rl_games.algos_torch.model_builder import ModelBuilder
from eigendexplore.rl_games import configure
from score_1b import CONTROLS, TERMS, ppo_actor


@torch.no_grad()
def check_actions(run, weights):
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    args = SimpleNamespace(num_envs=8, device="cpu")
    predict = ppo_actor(args, ck, 50)
    params = yaml.safe_load(Path("isaacgymenvs/cfg/train/AllegroHandDextremeADRPPO.yaml").read_text())["params"]
    if run.name == "eigendexplore":
        configure(params, json.loads((run / "eigendexplore.json").read_text()))
    native = ModelBuilder().load(params).build(dict(input_shape=(50,), actions_num=16,
        num_seqs=8, value_size=1, normalize_input=True, normalize_value=True))
    native.load_state_dict({k.split("_orig_mod.")[-1]: v for k, v in ck["model"].items()})
    native.eval()
    state = native.get_default_rnn_state()
    for _ in range(6):
        x = torch.randn(8, 50)
        out = native({"obs": x, "is_train": False, "rnn_states": state, "seq_length": 1})
        state = out["rnn_states"]
        torch.testing.assert_close(predict({"policy": x})[:, 0], out["mus"].clamp(-1, 1))
    print(run.name, "matched six recurrent actions")


def check_scores(root):
    schema = None
    for path in (root / "evaluation/results").glob("*.json"):
        item = json.loads(path.read_text())
        assert (item["num_envs"], item["cap"], item["seed"]) == (1024, 480, 202)
        row = item["metrics"]
        if schema is None:
            schema = set(row)
        assert schema == set(row)
        assert abs(sum(row["episode_cumulative/" + k] for k in TERMS) - row["mean_episodic_return"]) < 1e-3
        assert row["episode_cumulative/reach_goal_rew"] == 250 * row["goals_per_episode"]
        assert row["success_rate"] <= row["goals_per_episode"]
        assert abs(row["mean_step_reward"] * row["mean_episode_length"] - row["mean_episodic_return"]) < 1e-6
        print(path.name, "verified")


if __name__ == "__main__":
    root, source = (Path(arg).resolve() for arg in sys.argv[1:])
    os.chdir(Path(os.environ["ED"]) / "dextreme/host")
    torch.manual_seed(202)
    for name in CONTROLS:
        check_actions(root / name, next((source / name).glob("*/nn/last_*_ep_*.pth")))
    check_scores(root)
