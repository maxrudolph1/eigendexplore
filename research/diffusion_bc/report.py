"""Summarize held-out prediction accuracy for both diffusion BC backbones."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", type=Path)
    args = parser.parse_args()
    results = {}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in ("unet", "dppo_mlp"):
        path = args.phase / name / "metrics.jsonl"
        if not path.is_file():
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if not rows:
            continue
        last = rows[-1]
        best = min(rows, key=lambda row: row["state_previous"]["mae_rad"])
        results[name] = {"last_evaluation": last, "best_validation_checkpoint": best}
        steps = [row["step"] for row in rows]
        line, = ax.plot(steps, [r["state_previous"]["mae_rad"] for r in rows],
                        label=f"{name}, pose + previous targets")
        ax.plot(steps, [r["state"]["mae_rad"] for r in rows], color=line.get_color(), linestyle=":",
                label=f"{name}, pose only")
    if not results:
        raise SystemExit("Neither architecture has completed an evaluation")
    baseline = next(iter(results.values()))["last_evaluation"]["hold_last_mae_rad"]
    ax.axhline(baseline, color="#535353", linestyle="--", label="Hold last pose")
    ax.set(xlabel="Optimizer steps", ylabel="Held-out trajectory MAE (rad)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.phase / "validation.png", dpi=150)
    (args.phase / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    if len(results) != 2:
        raise SystemExit("Only one architecture produced evaluation metrics")


if __name__ == "__main__":
    main()
