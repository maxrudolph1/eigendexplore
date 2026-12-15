"""Score a frozen student using the PPO first-episode evaluation protocol."""

import argparse
import json
import os
from pathlib import Path

from score_1b import FULL_LIMIT, evaluate

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("execute", type=int)
    p.add_argument("--seed", type=int, default=202)
    p.add_argument("--full", action="store_true", help="Require all first episodes to terminate")
    args = p.parse_args()
    args.run = args.run.resolve()
    config = json.loads((args.run / "config.json").read_text())
    if not 1 <= args.execute <= config["plan"]:
        p.error("Execution horizon must fit the predicted plan")
    args.checkpoint = args.run / "checkpoint.pt"
    prefix = "full" if args.full else "eval"
    args.output = args.run / f"{prefix}-k{args.execute}-s{args.seed}.json"
    if args.output.exists():
        p.error("Evaluation already exists. Use a fresh seed or run directory.")
    args.steps, args.cap, args.num_envs = 0, (FULL_LIMIT if args.full else 480), 1024
    args.device, args.mock = "cuda:0", False
    ed = Path(os.environ["ED"])
    args.bundle = ed / "allegro1024"
    os.chdir(json.loads((ed / "dextreme/installation.json").read_text())["host"])
    import isaacgym  # noqa: F401  # Must load before torch.
    import torch

    if config.get("architecture") == "ppo_lstm":
        from recurrent import RecurrentStudent as Student
    else:
        from student import Student

    with torch.no_grad():
        result = evaluate(args, torch, student_factory=Student)
    result["execute"] = args.execute
    print(json.dumps(result))
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.output)
