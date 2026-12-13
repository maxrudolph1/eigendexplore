"""Audit DeXtreme depth checks and project runtimes from trainer wall clocks."""
import argparse
import csv
import json
from pathlib import Path

import torch


def audit(run, pretrained):
    model = json.loads((run / "bc_model.json").read_text())
    config = json.loads((run / "config.json").read_text())
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and [row["iteration"] for row in rows] == [1, 2]
    assert config["num_envs"] == 1024 and config["world_size"] == 3 and config["rollout_steps"] == 8
    assert model["ticks_per_target"] == 1 and model["act_steps"] == 1 and model["denoising_steps"] == 20
    assert rows[-1]["environment_steps"] == 49152 and rows[-1]["policy_decisions"] == 49152
    log = run.with_suffix(".log").read_text()
    assert "Verified identical actor and critic on 3 ranks" in log
    assert "+++ Using GPU PhysX" in log and "GPU Pipeline: enabled" in log
    ck = torch.load(run / "checkpoint.pt", weights_only=True, map_location="cpu")
    assert ck["iteration"] == 2
    assert all(torch.isfinite(t).all() for key in ("actor", "critic") for t in ck[key].values())
    changed = sum(not torch.equal(v, pretrained["network." + k])
                  for k, v in ck["actor"].items() if "network." + k in pretrained)
    assert changed > 0
    rate = rows[-1]["environment_steps"] / rows[-1]["elapsed_seconds"]
    later = rows[0]["environment_steps"] / (rows[1]["elapsed_seconds"] - rows[0]["elapsed_seconds"])
    return dict(actor=model["architecture"], ft=model["ft_denoising_steps"],
                steps_per_sec=round(rate), second_update_steps_per_sec=round(later),
                minutes_100M=round(1e8 / rate / 60, 2),
                changed_tensors=changed, run=run.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("bc", type=Path)
    parser.add_argument("--retry", type=Path, help="Prefer completed runs here")
    a = parser.parse_args()
    results = []
    for arch in ("unet", "dppo_mlp"):
        pretrained = torch.load(a.bc / arch / "best.pt", weights_only=True, map_location="cpu")["ema"]
        for k in (1, 2, 5, 10, 20):
            run = a.root / f"{arch}-ft{k}"
            if a.retry and (a.retry / run.name / "checkpoint.pt").is_file():
                run = a.retry / run.name
            row = audit(run, pretrained)
            assert (row["actor"], row["ft"]) == (arch, k)
            results.append(row)
    with (a.root / "rates.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
