"""Run a pinned DeXtreme trainer with a process-local shared environment observer."""
import json
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

from performance import Performance


def execute_prepared(root):
    from action_bench.launch import execute_run

    plan = json.loads((root / "launch.json").read_text())
    command = plan["command"]
    if plan["mode"] != "train" or command[2:4] != ["-m", "isaacgymenvs.train"]:
        raise ValueError("Expected an Action Bench DeXtreme training command")
    command[2:4] = [str(Path(__file__).resolve()), "ppo"]
    (root / "launch.json").write_text(json.dumps(plan, indent=2) + "\n")
    execute_run(plan)


def train(mode):
    import isaacgymenvs

    make = isaacgymenvs.make
    dppo = mode == "dppo"
    root = (Path(sys.argv[sys.argv.index("--output") + 1]).resolve() if dppo
            else Path(os.environ["ACTION_BENCH_RUN_DIR"]))
    observer = None

    def measured_make(*args, **kwargs):
        nonlocal observer
        env = make(*args, **kwargs)
        observer = Performance(root, env.num_envs, env.rl_device)
        step = env.step
        # ADR.reset calls self.step internally. The DPPO adapter additionally
        # takes one zero-command step after the native reset returns.
        reset = env.reset
        resetting = False
        initializing = dppo

        def measured_reset(*args, **kwargs):
            nonlocal resetting
            resetting = True
            try:
                return reset(*args, **kwargs)
            finally:
                resetting = False

        def measured_step(action):
            nonlocal initializing
            result = step(action)
            if resetting:
                return result
            if initializing:
                initializing = False
            else:
                observer.add(*result[1:])
            return result

        env.reset = measured_reset
        env.step = measured_step
        return env

    module = "script.train_dexterous" if dppo else "isaacgymenvs.train"
    with patch.object(isaacgymenvs, "make", measured_make):
        if dppo:
            runpy.run_module(module, run_name="__main__", alter_sys=True)
        else:
            # Keep PPO's native diagnostic stream current for the W&B join.
            import isaacgym  # Must precede any optional torch imports.
            import tensorboardX
            from functools import partial
            writer = partial(tensorboardX.SummaryWriter, flush_secs=5)
            with patch.object(tensorboardX, "SummaryWriter", writer):
                runpy.run_module(module, run_name="__main__", alter_sys=True)
    if observer is None or observer.steps == 0 or observer.steps % observer.interval:
        raise RuntimeError("Trainer ended outside a complete performance interval")


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    if mode == "prepared":
        execute_prepared(Path(sys.argv[1]))
    elif mode in ("ppo", "dppo"):
        train(mode)
    else:
        raise ValueError(mode)
