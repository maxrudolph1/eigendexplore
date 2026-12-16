"""Stream one DeXtreme condition from its existing files, including history."""
import argparse
import fcntl
import json
import os
import time
from pathlib import Path

from performance import INTERVAL
from horizon import clock, group_name

FRAMES = 3072 * 16
CONTROLS = ("joint_absolute", "eigendexplore")


def read_rows(path):
    # Keep the file offset before an incomplete final line.
    with path.open() as stream:
        while True:
            pos = stream.tell()
            line = stream.readline()
            if not line.endswith("\n"):
                stream.seek(pos)
                yield None
                continue
            yield json.loads(line)


def performance(folder):
    window = 0
    for row in read_rows(folder / "performance.jsonl"):
        if row is not None:
            window += 1
            if row["environment_steps"] != window * INTERVAL:
                raise ValueError("Missing or duplicated performance window")
        yield row


def diffusion(folder):
    for row in read_rows(folder / "metrics.jsonl"):
        if row is not None and row["episodes"]:
            row["mean_episodic_return"] = row["episode_return_sum"] / row["episodes"]
            row["mean_episode_length"] = row["episode_length_sum"] / row["episodes"]
        yield row


def controls(events, final=False):
    from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader
    reader = LegacyEventFileLoader(str(events))
    aliases = {"rewards/step": "mean_episodic_return", "episode_lengths/step": "mean_episode_length"}
    row = {}
    while True:
        for event in reader.Load():
            for val in event.summary.value:
                key = val.tag
                if not val.HasField("simple_value") or not (
                    key.startswith(("losses/", "performance/", "info/", "episode_cumulative/"))
                    or key in (*aliases, "shaped_rewards/step", "consecutive_successes/frame",
                               "adr/objective_perf/rollouts/frame")
                ):
                    continue
                # rl_games writes the frame counter from before this epoch.
                iteration = event.step // FRAMES + 1
                # The central critic uses the post-update counter.
                if key in ("losses/cval_loss", "info/cval_lr"):
                    iteration -= 1
                if row and iteration > row["iteration"]:
                    yield row
                    row = {}
                if not row:
                    row = dict(iteration=iteration, environment_steps=iteration * FRAMES)
                row[aliases.get(key, key)] = val.simple_value
        # Hold the newest epoch until the next one or a clean process exit.
        if row and (final or folder_done(events.parents[2]) or (row["iteration"] == 20360 and "mean_episode_length" in row)):
            yield row
            row = {}
        yield None


def measured_history(folder, control, offline=False):
    """Preserve trainer diagnostics at window boundaries without using native reward estimates."""
    if control:
        events = next(folder.glob("*/summaries/events.out.tfevents.*"))
        original = controls(events, final=offline)
    else:
        original = diffusion(folder)
    current = None
    for row in performance(folder):
        if row is None:
            yield None
            continue
        target = row["environment_steps"]
        deadline = time.monotonic() + 30
        while current is None or current["environment_steps"] < target:
            current = next(original)
            if current is None:
                if offline or folder_done(folder) or time.monotonic() >= deadline:
                    break
                # A window can finish just before the optimizer writes its diagnostics.
                time.sleep(2)
        if current and current["environment_steps"] == target:
            for key, value in current.items():
                if key.startswith(("losses/", "info/")) or key in ("policy_decisions", "elapsed_seconds"):
                    row[key] = value
        yield row


def folder_done(folder):
    return (folder.parent / (folder.name + ".exit")).exists()


def track(folder, test, measured=False):
    import wandb
    control = folder.name in CONTROLS
    array = folder.parent.name.split("-")[-1]
    config = dict(task="dextreme", seed=101, array=array, condition=folder.name, num_envs=3072,
                  algorithm="ppo" if control else "dppo", target_environment_steps=1000734720)
    if control:
        config.update(iterations=20360, rollout_steps=16, method=folder.name)
    else:
        cfg, model, update = clock(folder)
        config.update({k: model[k] for k in ("architecture", "ft_denoising_steps", "denoising_steps",
                                            "hz", "act_steps", "ticks_per_target")})
        config.update(iterations=cfg["iterations"], rollout_steps=cfg["rollout_steps"],
                      minibatch_size=cfg.get("minibatch_size", 1024),
                      num_envs=cfg["num_envs"] * cfg["world_size"],
                      initialization=model.get("initialization", "egostand"),
                      pretrain_hz=None if model.get("initialization") == "scratch" else model["hz"],
                      target_hz=30 / model["ticks_per_target"],
                      prediction_horizon=model["horizon"],
                      replan_hz=30 / (model["act_steps"] * model["ticks_per_target"]),
                      target_environment_steps=cfg["iterations"] * update)
        config.update({k: model[k] for k in ("tick_gamma", "tick_lambda", "history_stride") if k in model})
    if measured:
        rows = measured_history(folder, control, test)
        config.update(performance_interval=INTERVAL, performance_version=1)
        total = config["target_environment_steps"] // INTERVAL
    else:
        rows = controls(next(folder.glob("*/summaries/events.out.tfevents.*"))) if control else diffusion(folder)
        total = config["iterations"]
    group = group_name(folder.parent)
    run_id = f"{group}-{folder.name}-101"
    with wandb.init(project=os.getenv("WANDB_PROJECT", "dppo"), id=run_id, name=run_id,
                    group=group, config=config, dir=str(folder),
                    mode="offline" if test else "online", resume=None if test else "allow",
                    settings=wandb.Settings(disable_git=True, save_code=False, console="off",
                                            x_disable_stats=True)) as run:
        if run.url:
            (folder / "wandb-url.txt").write_text(run.url + "\n")
        run.define_metric("environment_steps")
        run.define_metric("*", step_metric="environment_steps")
        last = run.step - 1
        for row in rows:
            if row is None:
                if test or folder_done(folder) or last >= total:
                    break
                time.sleep(10)
                continue
            index = row["environment_steps"] // INTERVAL if measured else row["iteration"]
            if index > last:
                last = index
                run.log(row, step=last)
            if last == total:
                break
        print("Logged through", last, flush=True)
        if not test and last < total:
            raise RuntimeError("Trainer exited before reaching the configured budget")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--offline-check", action="store_true")
    parser.add_argument("--performance", action="store_true")
    args = parser.parse_args()
    folder = args.folder.resolve()
    lock = (folder.parent / (folder.name + ".tracking-lock")).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pattern = "*/summaries/events.out.tfevents.*" if folder.name in CONTROLS else "metrics.jsonl"
    measured = args.performance or (folder / "performance.jsonl").exists()
    if measured:
        pattern = "performance.jsonl"
    while not any(p.stat().st_size for p in folder.glob(pattern)):
        if folder_done(folder) or args.offline_check:
            raise FileNotFoundError(pattern)
        time.sleep(10)
    if not args.offline_check:
        print("Waiting for W&B authentication", flush=True)
        import wandb
        while not wandb.login(prompt=False):
            if folder_done(folder):
                raise RuntimeError("W&B login required for backfill")
            time.sleep(10)
    track(folder, args.offline_check, measured)


if __name__ == "__main__":
    main()
