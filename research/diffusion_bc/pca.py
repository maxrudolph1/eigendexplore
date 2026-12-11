"""Fit the upstream posture basis on training episodes and measure held-out reconstruction."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch

from action_bench import load_hand_layout
from action_bench.artifacts import PCAArtifact
from data import trajectories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path, help="Fresh basis directory")
    args = parser.parse_args()
    groups, _ = trajectories(args.manifest)
    train_frames = sum(map(len, groups["train"]))
    if train_frames < 2 or not groups["val"]:
        parser.error("Need training and validation frames")
    fit = Path(__file__).resolve().parents[2] / "scripts" / "fit_pca.py"
    subprocess.run([
        sys.executable, str(fit), "--hand", "allegro", "--dataset", "egostand_train",
        "--input", str(args.manifest.parent / "joints" / "train"),
        "--output", str(args.output), "--id", "allegro_egostand_6hz_train_pca",
    ], check=True)
    basis = PCAArtifact.load(args.output, hand_layout=load_hand_layout("allegro_right"))
    if basis.manifest.fit_summary.fit_frame_count != train_frames:
        raise ValueError("PCA frame count differs from the training partition")
    variance = basis.explained_variance.cumsum(0)
    k90 = int(torch.searchsorted(variance, 0.9)) + 1
    centered = torch.cat([torch.from_numpy(q) for q in groups["val"]]) - basis.mean
    scores = centered @ basis.components.T
    curve = []
    for k in range(1, len(variance) + 1):
        error = scores[:, :k] @ basis.components[:k] - centered
        curve.append(dict(k=k, train_variance=variance[k-1].item(),
                          mae_rad=error.abs().mean().item(), rmse_rad=error.square().mean().sqrt().item()))
    report = dict(train_frames=train_frames, validation_frames=len(centered), k90=k90,
                  validation_reconstruction=curve)
    (args.output / "reconstruction.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.output / "split.json").write_bytes(args.manifest.read_bytes())
    print("Held-out posture reconstruction at 90% training variance", curve[k90-1])


if __name__ == "__main__":
    main()
