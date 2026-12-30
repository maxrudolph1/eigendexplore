"""Compare two LS6 seed 101 trainings under the same short schedule on CPU.

Run from the pinned DeXtreme host with research/dextreme_hands importable.
The observation batch is the start of a separate rollout recorded by replay.py.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import torch
import yaml
from windows import windows

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from first_actions import checkpoint, first_action


def resolved(run):
    (config,) = run.glob("runs/*/config.yaml")
    settings = yaml.safe_load(config.read_text())
    assert settings["max_iterations"] == 20360
    assert Path(settings["train"]["params"]["config"].pop("train_dir")).samefile(run)
    return settings


def verify(ck, n):
    assert math.isclose(ck["optimizer"]["param_groups"][0]["lr"], 1e-6 + 9.9e-5 * (1 - n / 20360))
    assert ck["assymetric_vf_optimizer"]["param_groups"][0]["lr"] == 5e-5
    assert all(torch.isfinite(v).all() for v in ck["model"].values())


def compare(pilot, audit, stop):
    ins = torch.load(audit / "first-old/inputs.pt", map_location="cpu", mmap=True, weights_only=True)
    obs = ins["start"]["obs"]
    assert obs.shape == (3072, 50) and torch.isfinite(obs).all()
    for arm in ("DP", "IID"):
        first, repeat = pilot / arm, audit / "replication" / arm
        assert resolved(first) == resolved(repeat)
        for run in first, repeat:
            assert 0 <= float((run / "ratio-error").read_text()) <= 1e-4
            assert json.loads((run / "protocol.json").read_text())["updates"] == (
                2000 if run == first else 10000
            )
        data = [{r[3]: r for r in windows(run, n, True)} for run, n in [(first, 2000), (repeat, stop)]]
        for n in range(0, stop + 1, 1000):
            ck = checkpoint(repeat, n)
            verify(ck, n)
            if n > 2000:
                continue
            ref = checkpoint(first, n)
            verify(ref, n)
            if n == 0:
                for k in ("model", "assymetric_vf_nets", "optimizer", "assymetric_vf_optimizer"):
                    torch.testing.assert_close(ck[k], ref[k], rtol=0, atol=0)
            diff = first_action(ck, obs) - first_action(ref, obs)
            if n == 0:
                assert not diff.count_nonzero()
            values = [x[n][i] if n else None for x in data for i in (4, 5)]
            yield arm, n, *values, float(diff.square().mean().sqrt())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("checkpoint", type=int)
    args = parser.parse_args()
    assert 2000 <= args.checkpoint <= 10000 and args.checkpoint % 1000 == 0
    torch.set_num_threads(2)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "arm",
            "update",
            "pilot_episodes",
            "pilot_goals_per_episode",
            "repeat_episodes",
            "repeat_goals_per_episode",
            "clipped_mean_command_rms_difference",
        )
    )
    with torch.no_grad():
        writer.writerows(compare(args.pilot, args.audit, args.checkpoint))
