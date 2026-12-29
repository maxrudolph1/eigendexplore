"""Read paired Allegro logs and checkpoints. Print one row per 200 training updates."""
import csv
import json
import math
import re
import sys
from itertools import islice
from pathlib import Path

import torch
import yaml


def first_change(log, horizon, stop):
    """Find the rollout during which the host first moved an ADR boundary."""
    epoch = 0
    with log.open() as stream:
        for line in stream:
            if line.startswith("Changing ") and "Queue length" in line:
                return epoch + 1
            match = re.search(r"epoch: (\d+)/(\d+) frames:", line)
            if match:
                assert int(match[2]) == horizon and int(match[1]) == epoch + 1
                epoch += 1
                if epoch == stop:
                    return None
    # The native runner prints statistics after train_epoch returns. The last
    # update of a completed run exits from that hook before the print.
    assert epoch == stop - 1, (log, epoch)
    return None


def checkpoints(run, update, horizon, arm, play):
    ck = torch.load(run / f"update-{update}.pth", weights_only=False,
                    map_location="cpu", mmap=True)
    assert ck["epoch"] == update and ck["frame"] == update * 49152
    lr = ck["optimizer"]["param_groups"][0]["lr"]
    assert math.isclose(lr, 1e-6 + (1e-4 - 1e-6) * (1 - update / horizon))
    assert ck["assymetric_vf_optimizer"]["param_groups"][0]["lr"] == 5e-5
    sigma = ck["model"]["a2c_network.sigma"].double().exp()
    assert sigma.shape == (16,) and torch.isfinite(sigma).all()
    # The two fixed-trace methods normalize the factor to Frobenius norm 4.
    # The trace of the structured covariance is then 8 before clipping.
    structured = 0
    if arm in ("DP", "P"):
        sigma /= math.sqrt(2)
        structured = 8
    independent = sigma.square().sum().item()
    env = ck["env_state"]
    params = env["adr_params"]
    changed = sum(list(p["range"]) != list(p["init_range"]) for p in params.values())
    wider = 0
    for key, (lo, hi) in play.items():
        a, b = params[key]["range"]
        wider += lo <= a and b <= hi and (lo < a or b < hi)
    return dict(actor_lr=lr, action_ema=env["act_moving_average"], adr_ranges_changed=changed,
                wider_play_ranges=wider,
                independent_rms=math.sqrt(independent / 16),
                structured_share=structured / (independent + structured))


def series(study, seed, arm, run, log, horizon, stop, play):
    config = json.loads((run / "protocol.json").read_text())
    assert config["seed"] == seed and config["arm"] == arm and not config.get("resume")
    assert config["identity"]["study"]["hand"] == "allegro"
    assert config["identity"]["num_envs"] == 3072
    assert f"max_iterations={horizon}" in config["command"]
    first = first_change(log, horizon, stop)
    with (run / "performance.jsonl").open() as f:
        perf = list(map(json.loads, islice(f, stop // 20)))
    with (run / "progress.jsonl").open() as f:
        prog = list(map(json.loads, islice(f, stop // 20 + 2)))
    steps = list(range(20, stop + 1, 20))
    assert [p["update"] for p in prog] == [1, 2] + steps
    assert [p["environment_steps"] for p in perf] == [s * 49152 for s in steps]
    assert all(p["fallback"] == 0 for p in prog)
    for i in range(0, len(steps), 10):
        window = perf[i:i+10]
        update = steps[i+9]
        episodes = sum(p["episodes"] for p in window)
        weighted = sum(p["episodes"] * p["goals_per_episode"] for p in window if p["episodes"])
        # Equal numbers of actions per update. Updates 1 and 2 log separately.
        batch = prog[i+2:i+12] if i else prog[:12]
        lengths = [20] * 10 if i else [1, 1, 18] + [20] * 9
        clip = sum(n * p["clipping"] for n, p in zip(lengths, batch)) / 200
        rms2 = sum(n * p["smoothed_rms"]**2 for n, p in zip(lengths, batch)) / 200
        row = dict(study=study, arm=arm, seed=seed, update=update, episodes=episodes,
                   goals_per_episode=weighted / episodes if episodes else None,
                   clipping=clip, smoothed_rms=math.sqrt(rms2), first_adr_change=first)
        if update % 2000 == 0:
            row.update(checkpoints(run, update, horizon, arm, play))
        yield row


def main(old, study):
    torch.set_num_threads(1)
    preset = study / "code/src/action_bench/presets/dextreme.yaml"
    play = yaml.safe_load(preset.read_text())["play_adr_ranges"]
    assert len(play) == 26
    columns = ("study arm seed update episodes goals_per_episode clipping smoothed_rms first_adr_change "
               "actor_lr action_ema adr_ranges_changed wider_play_ranges independent_rms structured_share")
    writer = csv.DictWriter(sys.stdout, columns.split(), lineterminator="\n")
    writer.writeheader()
    for arm in ("DP", "IID", "P"):
        for seed in range(101, 106):
            i = 6 * (seed - 101) + ("IID", "EigenDExplore", "P", "T", "DP", "DT").index(arm)
            j = 4 * (seed - 101) + ("IID", "EigenDExplore", "P", "DP").index(arm)
            log = old / (f"interactive-{i}.log" if i in (8, 28) else f"core-162480_{i}.log")
            trial = Path("core") / str(seed) / arm
            writer.writerows(series("E021", seed, arm, old / trial, log, 20360, 10000, play))
            log = study / "logs" / f"allegro-core-164670_{j}.log"
            writer.writerows(series("E022", seed, arm, study / "allegro" / trial, log, 40691, 20000, play))
            sys.stdout.flush()


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
