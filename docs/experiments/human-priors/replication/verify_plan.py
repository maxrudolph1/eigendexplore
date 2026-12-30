"""Dry-run all native launch commands without constructing a simulator."""

import json
import os
import runpy
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from plan import STOP, plan, trial


def verify():
    code, priors, plans = (Path(os.environ[k]) for k in ("CODE", "PRIORS", "PLAN"))
    play = Path(os.environ["PLAY_BUNDLE"])
    assert json.loads((play / "manifest.json").read_text())["num_envs"] == 1024
    assert (play / "bundle.pt").is_file()
    controls = {}
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        for _, _, gpu, seed, arm, horizon, rep in plan():
            dest = folder / trial(seed, arm, horizon, rep)
            method = "eigendexplore" if arm == "EigenDExplore" else "joint_absolute"
            name = str(code / "research/human_priors/launch.py")
            args = [
                name,
                str(plans / method / "launch.json"),
                str(dest),
                arm,
                str(seed),
                str(STOP),
                "--hand",
                "allegro",
                "--schedule-updates",
                str(horizon),
                "--paired",
                str(priors / "paired.npz"),
                "--ema",
                str(priors / "ema.pt"),
            ]
            with ExitStack() as stack:
                stack.enter_context(patch.object(sys, "argv", args))
                stack.enter_context(patch("os.chdir"))
                execute = stack.enter_context(patch("os.execve"))
                stack.enter_context(patch.dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))
                runpy.run_path(name, run_name="__main__")
            execute.assert_called_once()
            path, cmd, env = execute.call_args[0]
            cfg = json.loads((dest / "protocol.json").read_text())
            assert Path(path).is_file() and cfg["command"] == cmd and cfg["dppo"].startswith("fb6c91f")
            assert cfg["replica_step"] == 88000 and cfg["seed"] == seed and cfg["arm"] == arm
            assert cfg["updates"] == STOP and cfg["schedule_updates"] == horizon and not cfg["resume"]
            assert (
                cmd.count("max_iterations=" + str(horizon)) == 1 and cmd.count("seed=" + str(seed)) == 1
            )
            assert (
                cmd.count("task.env.numEnvs=3072") == 1
                and "++train.params.config.torch_compile=False" in cmd
            )
            assert cmd.count("+train.params.config.train_dir=" + str(dest)) == 1
            assert env["CUDA_VISIBLE_DEVICES"] == str(gpu) and env["ACTION_BENCH_RUN_DIR"] == str(dest)
            assert (Path(env["ACTION_BENCH_BUNDLE"]) / "bundle.pt").is_file()
            if arm == "EigenDExplore":
                assert Path(env["EIGENDEXPLORE_SETTINGS"]).is_file()
            else:
                assert "EIGENDEXPLORE_SETTINGS" not in env
            core = [
                x
                for x in cmd
                if not x.startswith(("max_iterations=", "+train.params.config.train_dir="))
            ]
            assert controls.setdefault((seed, method), core) == core
    assert len(controls) == 16
    print("Verified 48 isolated training commands")


if __name__ == "__main__":
    verify()
