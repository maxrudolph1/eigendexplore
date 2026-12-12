"""Compare both EMA checkpoints on the same held-out kinematic trajectories."""

import argparse
import json
from pathlib import Path
import hashlib

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import torch

from data import load
from dppo_source import DEFAULT_DPPO
from predict import JointPolicy

from robot_mesh import robot_mesh

LABELS = ("Retargeted reference", "U-Net", "DPPO MLP")
COLORS = ("#242c3b", "#167d83", "#c66b29")


def joint_plot(context, predictions, names, hz, index, output):
    fig, axes = plt.subplots(4, 4, sharex=True, figsize=(12, 9), layout="constrained")
    past = np.arange(1 - len(context), 1) / hz
    future = np.arange(1, predictions.shape[1] + 1) / hz
    for i, ax in enumerate(axes.flat):
        ax.plot(past, context[:, i], color="#858899", linewidth=1.7, label="Observed")
        ax.plot(future, np.repeat(context[-1, i], len(future)), color="#858899", ls=":", label="Hold last")
        for label, color, values in zip(LABELS, COLORS, predictions):
            ax.plot(future, values[:, i], color=color, label=label, linewidth=1.4)
        ax.set_title(names[i], fontsize=10)
        ax.axvline(0, color="#cccccc", linewidth=.8)
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=7, loc="best")
    fig.suptitle(f"Held-out window {index}")
    fig.supxlabel("Seconds from last observation")
    fig.supylabel("Joint angle (rad)")
    fig.savefig(output, dpi=150)
    plt.close(fig)


def render_meshes(predictions, indices, names, urdf, output, fps):
    n_clips, _, horizon, joints = predictions.shape
    vertices, faces, colors = robot_mesh(urdf, names, predictions.reshape(-1, joints))
    vertices = vertices.reshape(n_clips, 3, horizon, -1, 3)
    lo, hi = vertices.min(axis=(0, 1, 2, 3)), vertices.max(axis=(0, 1, 2, 3))
    center = (lo + hi) / 2
    radius = (hi - lo).max() * .56
    fig = plt.figure(figsize=(12, 4.5))
    axes = [fig.add_subplot(1, 3, i + 1, projection="3d") for i in range(3)]
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    writer = FFMpegWriter(fps=fps / 2, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    with writer.saving(fig, str(output), dpi=100):
        for clip in range(n_clips):
            for frame in range(horizon):
                for i, (ax, label) in enumerate(zip(axes, LABELS)):
                    ax.clear()
                    ax.set_title(label)
                    ax.set_xlim(center[0] - radius, center[0] + radius)
                    ax.set_ylim(center[1] - radius, center[1] + radius)
                    ax.set_zlim(center[2] - radius, center[2] + radius)
                    ax.set_box_aspect((1, 1, 1))
                    ax.view_init(elev=18, azim=45)
                    ax.set_axis_off()
                    ax.add_collection3d(Poly3DCollection(
                        vertices[clip, i, frame][faces], facecolors=colors, edgecolors="none", alpha=.85
                    ))
                fig.suptitle(f"Held-out window {indices[clip]}  ·  +{(frame + 1) / fps:.1f} s")
                writer.grab_frame()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dppo", type=Path, default=DEFAULT_DPPO)
    for name in ("manifest", "run", "urdf", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    models = [JointPolicy(args.run / architecture / "best.pt", args.dppo)
              for architecture in ("unet", "dppo_mlp")]
    cfg = models[0].config
    shared = ("manifest_sha256", "history", "previous", "horizon", "stride", "hz", "eval_seed")
    if any(cfg[k] != models[1].config[k] for k in shared):
        raise ValueError("Checkpoints use different data or window configuration")
    if hashlib.sha256(args.manifest.read_bytes()).hexdigest() != cfg["manifest_sha256"]:
        raise ValueError("Wrong episode split for these checkpoints")
    groups, (names, limits) = load(args.manifest, cfg["history"], cfg["previous"],
                                  cfg["horizon"], cfg["stride"])
    if any(model.names != names for model in models):
        raise ValueError("Checkpoint joint order differs from dataset")
    val = groups["val"]
    rng = np.random.default_rng(cfg["eval_seed"])
    candidates = rng.choice(len(val), min(256, len(val)), replace=False)
    context, previous, target = val.batch(candidates)
    mid = limits.mean(axis=1)
    width = (limits[:, 1] - limits[:, 0]) / 2
    motion = np.mean(np.abs(target - context[:, -1:]) * width, axis=(1, 2))
    ranks = np.argsort(motion)
    chosen = ranks[np.rint(np.array([.25, .50, .90]) * (len(ranks) - 1)).astype(int)]
    indices = candidates[chosen]
    context, previous, target = (x[chosen] * width + mid for x in (context, previous, target))
    predictions = np.stack([target, *(model.predict(context, previous, seed=cfg["eval_seed"] + 1)
                                     for model in models)], axis=1)
    for i, index in enumerate(indices):
        joint_plot(context[i], predictions[i], names, cfg["hz"], index,
                   args.output / f"window-{index}.png")
    np.savez_compressed(args.output / "comparison.npz", context=context, previous=previous,
                        reference=predictions[:, 0], unet=predictions[:, 1], mlp=predictions[:, 2],
                        joint_names=names, window_indices=indices)
    (args.output / "selection.json").write_text(json.dumps({
        "validation_windows": len(val), "window_indices": indices.tolist(),
        "motion_quantiles": [.25, .50, .90], "seed": cfg["eval_seed"] + 1,
        "mae_rad": np.abs(predictions[:, 1:] - predictions[:, :1]).mean(axis=(2, 3)).tolist(),
        "models": ["unet", "dppo_mlp"], "hz": cfg["hz"], "horizon": cfg["horizon"],
    }, indent=2) + "\n")
    render_meshes(predictions, indices, names, args.urdf, args.output / "trajectories.mp4", cfg["hz"])


if __name__ == "__main__":
    main()
