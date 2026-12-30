"""Record or replay the first DeXtreme DP rollout through the native PPO optimizer.

Invoke with the usual arguments to research.human_priors.launch and a fresh
one-update output. To replay, set REPLAY_FROM to a prior recording directory.
FORECAST_MODE can be native, heuristic (disable only cuDNN autotuning
during U-Net inference), or recorded (reuse original forecast factors).
Only use trusted local records. No performance estimate is derived from replay.
"""

import json
import os
import runpy
import sys
from pathlib import Path


def launch():
    # Leave each snapshot's launch logic and trainer intact. Enter this script
    # in place of -m so we can instrument the same trainer in its environment.
    execute = os.execve

    def instrument(exe, command, env):
        assert command[2:4] == ["-m", "research.human_priors.train"]
        hook = str(Path(__file__).resolve())
        execute(exe, command[:2] + [hook, "--trainer"] + command[4:], env)

    os.execve = instrument
    runpy.run_module("research.human_priors.launch", run_name="__main__")


def train():
    import isaacgym  # noqa: F401  Initialize the simulator bindings before Torch.
    import isaacgymenvs  # noqa: F401
    import torch
    from rl_games.algos_torch.a2c_continuous import A2CAgent

    root = Path(os.environ["ACTION_BENCH_RUN_DIR"])
    cfg = json.loads((root / "protocol.json").read_text())
    assert cfg["updates"] == 1 and cfg["arm"] == "DP"
    source = os.environ.get("REPLAY_FROM")
    mode = os.environ.get("FORECAST_MODE", "native")
    assert mode in ("native", "heuristic", "recorded")
    record = {}
    native_start = A2CAgent.play_steps_rnn
    native_step = A2CAgent.env_step
    native_action = A2CAgent.get_action_values

    def copy_obs(obs):
        return {k: v.detach().clone() for k, v in obs.items()}

    def rollout(self):
        assert self.epoch_num == 1 and self.horizon_length == 16
        assert not self.value_bootstrap
        backend = torch.backends.cudnn
        flags = {
            "benchmark": backend.benchmark,
            "allow_tf32": backend.allow_tf32,
            "deterministic": backend.deterministic,
            "mode": mode,
            "replay": bool(source),
        }
        (root / "forecast.json").write_text(json.dumps(flags))
        if mode == "heuristic":
            predict_step = self.history.step

            def step_without_autotuning(obs):
                old = backend.benchmark
                backend.benchmark = False
                try:
                    return predict_step(obs)
                finally:
                    backend.benchmark = old

            self.history.step = step_without_autotuning
        elif mode == "recorded":
            assert source
            stored = torch.load(
                Path(source) / "rollout.pt", map_location=self.ppo_device, weights_only=True
            )
            factors = stored["eigen_sigmas"].view(3072, 16, 16, 4).transpose(0, 1).contiguous()
            self.history.step = lambda obs: factors[self.tape_index]
        if source:
            path = Path(source) / "inputs.pt"
            record.update(torch.load(path, map_location=self.ppo_device, weights_only=True))
            self.obs = record["start"]
            self.dones = record["dones"]
        else:
            record.update(start=copy_obs(self.obs), dones=self.dones.clone(), steps=[], reset=[])
        self.tape_index = 0
        batch = native_start(self)
        assert len(record["steps"]) == self.tape_index == 16
        if not source:
            torch.save(record, root / "inputs.pt")
        # Before PPO mutates its dataset in place.
        fields = (
            "actions",
            "mus",
            "sigmas",
            "eigen_sigmas",
            "values",
            "neglogpacs",
            "returns",
            "dones",
        )
        torch.save({key: batch[key] for key in fields}, root / "rollout.pt")
        print(
            "DP tape",
            source or "recorded",
            "reset counts",
            [int(mask.sum()) for mask in record["reset"]],
            flush=True,
        )
        return batch

    def action(self, obs):
        if source:
            self.history.reset.copy_(record["reset"][self.tape_index])
        else:
            record["reset"].append(self.history.reset.clone())
        return native_action(self, obs)

    def step(self, actions):
        # Native stepping preserves host side effects. In replay only the
        # observer receives live extras. All PPO inputs come from the tape.
        obs, reward, done, infos = native_step(self, actions)
        if source:
            obs, reward, done = record["steps"][self.tape_index]
        else:
            record["steps"].append((copy_obs(obs), reward.clone(), done.clone()))
        self.tape_index += 1
        return obs, reward, done, infos

    A2CAgent.play_steps_rnn = rollout
    A2CAgent.get_action_values = action
    A2CAgent.env_step = step
    runpy.run_module("research.human_priors.train", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    if sys.argv[1] == "--trainer":
        sys.argv.pop(1)
        train()
    else:
        launch()
