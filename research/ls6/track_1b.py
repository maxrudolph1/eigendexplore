"""Stream one DeXtreme condition from its existing files, including history."""
import argparse
import fcntl
import json
import os
import time
from pathlib import Path

FRAMES = 3072 * 16
CONTROLS = ("joint_absolute", "eigendexplore")


def diffusion(folder):
    # Keep the file offset before an incomplete final line.
    with (folder / "metrics.jsonl").open() as stream:
        while True:
            pos = stream.tell()
            line = stream.readline()
            if not line.endswith("\n"):
                stream.seek(pos)
                yield None
                continue
            row = json.loads(line)
            if row["episodes"]:
                row["mean_episodic_return"] = row["episode_return_sum"] / row["episodes"]
                row["mean_episode_length"] = row["episode_length_sum"] / row["episodes"]
            yield row


def controls(events):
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
        if row and (folder_done(events.parents[2]) or (row["iteration"] == 20360 and "mean_episode_length" in row)):
            yield row
            row = {}
        yield None


def folder_done(folder):
    return (folder.parent / (folder.name + ".exit")).exists()


def track(folder, test):
    import wandb
    control = folder.name in CONTROLS
    array = folder.parent.name.split("-")[-1]
    config = dict(task="dextreme", seed=101, array=array, condition=folder.name, num_envs=3072,
                  algorithm="ppo" if control else "dppo", target_environment_steps=1000734720)
    if control:
        rows = controls(next(folder.glob("*/summaries/events.out.tfevents.*")))
        config.update(iterations=20360, rollout_steps=16, method=folder.name)
    else:
        model = json.loads((folder / "bc_model.json").read_text())
        config.update({k: model[k] for k in ("architecture", "ft_denoising_steps", "denoising_steps",
                                            "hz", "act_steps", "ticks_per_target")})
        config.update(iterations=1018, rollout_steps=8)
        rows = diffusion(folder)
    run_id = f"dex1b-{array}-{folder.name}-101"
    with wandb.init(project=os.getenv("WANDB_PROJECT", "dppo"), id=run_id, name=run_id,
                    group=f"dex1b-{array}", config=config, dir=str(folder),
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
                if test or folder_done(folder) or last >= config["iterations"]:
                    break
                time.sleep(10)
                continue
            if row["iteration"] > last:
                last = row["iteration"]
                run.log(row, step=last)
            if last == config["iterations"]:
                break
        print("Logged through", last, flush=True)
        if not test and last < config["iterations"]:
            raise RuntimeError("Trainer exited before reaching the configured budget")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--offline-check", action="store_true")
    args = parser.parse_args()
    folder = args.folder.resolve()
    lock = (folder.parent / (folder.name + ".tracking-lock")).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pattern = "*/summaries/events.out.tfevents.*" if folder.name in CONTROLS else "metrics.jsonl"
    while not any(folder.glob(pattern)):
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
    track(folder, args.offline_check)


if __name__ == "__main__":
    main()
