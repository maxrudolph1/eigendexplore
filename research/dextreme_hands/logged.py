import json, os, subprocess, time
from pathlib import Path
import wandb
from track_1b import INTERVAL, measured_history

i = int(os.environ["SLURM_ARRAY_TASK_ID"])
hand = ["wuji", "sharpa"][i // 2]
method = ["joint_absolute", "eigendexplore"][i % 2]
eigen = method == "eigendexplore"
array = os.environ["SLURM_ARRAY_JOB_ID"]
condition = hand + "-" + method
folder = Path.cwd() / f"{condition}-{array}"
folder.mkdir()
(folder / "ppo").symlink_to(folder.parent / "runs" / folder.name)
group = "dex1b-corrected-" + array
name = f"{group}-{condition}-101"
meta = json.loads(Path(hand + "-meta.json").read_text())
config = dict(
    task="dextreme",
    hand=hand,
    seed=101,
    array=array,
    condition=condition,
    method=method,
    algorithm="ppo",
    initialization="scratch",
    num_envs=3072,
    iterations=20360,
    rollout_steps=16,
    target_environment_steps=1000734720,
    performance_interval=INTERVAL,
    performance_version=1,
    action_dim=len(meta["joints"]),
    actor_input_dim=2 * len(meta["joints"]) + 18,
    control_hz=30,
    start_object_pose_dy=-0.085,
    start_object_pose_dz=0.068,
    host_commit="aeed298",
    repo_commit=os.environ["HAND_COMMIT"],
    excluded_pairs=meta["excluded_pairs"],
    joint_order=meta["joints"],
    target_map="joint_absolute",
    iid_sigma=0.5**0.5 if eigen else 1.0,
    eigen_rms=0.5**0.5 if eigen else 0.0,
    eigen_basis=meta["artifact"] if eigen else None,
    k=9 if eigen else 0,
    spectrum_power=1.0 if eigen else None,
    correlation=0.0,
    slurm_task=i,
)
(folder / "condition.json").write_text(json.dumps(config, indent=2))
with wandb.init(
    entity=os.environ["WANDB_ENTITY"],
    project=os.environ["WANDB_PROJECT"],
    group=group,
    id=name,
    name=name,
    config=config,
    dir=str(folder),
    mode="online",
    resume="never",
    settings=wandb.Settings(
        disable_git=True, save_code=False, console="off", x_disable_stats=True
    ),
) as run:
    if not run.url or run.offline:
        raise RuntimeError("Online W&B connection required")
    (folder / "wandb-url.txt").write_text(run.url + "\n")
    print("Online:", run.url, flush=True)
    run.define_metric("environment_steps")
    run.define_metric("*", step_metric="environment_steps")
    run.log(dict(environment_steps=0, epoch=0), step=0, commit=True)
    process = subprocess.Popen(
        ["bash", str(Path(__file__).with_name("train.sh")), hand, method, folder.name]
    )
    try:
        while not (folder / "performance.jsonl").exists() or not list(
            (folder / "ppo/summaries").glob("events.out.tfevents.*")
        ):
            if process.poll() is not None:
                raise RuntimeError("PPO failed before metrics initialization")
            time.sleep(5)
        last = 0
        for row in measured_history(folder, True):
            if row is None:
                if process.poll() is not None:
                    raise RuntimeError(f"PPO ended early at window {last}")
                time.sleep(5)
                continue
            last = row["environment_steps"] // INTERVAL
            row["epoch"] = last * 20
            run.log(row, step=last, commit=True)
            print("W&B window", last, row["environment_steps"], flush=True)
            if last == 1018:
                break
        if process.wait() != 0:
            raise RuntimeError("PPO failed")
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait()
    subprocess.run(
        [
            "bash",
            str(Path(__file__).with_name("score.sh")),
            hand,
            folder.name,
            "ep_20360",
            "1000734720",
        ],
        check=True,
    )
    metrics = json.loads((folder / "evaluation.json").read_text())["metrics"]
    run.log(
        {
            "environment_steps": 1000734720,
            **{"eval/" + k: v for k, v in metrics.items() if k != "environment_steps"},
        },
        step=1019,
        commit=True,
    )
    print("evaluation_complete", flush=True)
