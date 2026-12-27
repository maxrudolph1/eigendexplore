"""Validate 6 Hz hand trajectories against their source ticks before windowing."""

import json

import numpy as np

from action_bench import load_hand_layout
from action_bench.retargeting import packaged_recipe
from action_bench.retargeting.keypoints import read_trajectories


def trajectories(manifest):
    meta = json.loads(manifest.read_text())
    root = manifest.parent
    hand = meta.get("hand", "allegro")
    recipe = packaged_recipe(hand)
    layout = load_hand_layout(hand + "_right")
    for key in ("joint_names", "joint_lower", "joint_upper"):
        if tuple(getattr(recipe, key)) != tuple(getattr(layout, key)):
            raise ValueError(f"hand recipe disagrees with layout on {key}")
    if meta["hz"] != 6 or set(meta["episodes"].values()) != {"train", "val"}:
        raise ValueError("Expected a 6 Hz train/val split")
    expected = {root / "joints" / split / f"{uid}.npz" for uid, split in meta["episodes"].items()}
    if expected != set((root / "joints").rglob("*.npz")):
        raise ValueError("Missing or unexpected joint archives for this split")
    limits = np.array([layout.joint_lower, layout.joint_upper], dtype=np.float32).T
    groups = {"train": [], "val": []}
    for path in sorted(expected):
        split = path.parent.name
        arrays = read_trajectories(path, (layout.joint_count,))
        lengths = {}
        with np.load(root / "landmarks" / split / path.name) as source:
            for side in ("left", "right"):
                ticks = source[f"{side}_ticks"]
                times = source[f"{side}_source_seconds"]
                if (ticks.shape != times.shape or not np.isfinite(times).all()
                        or (np.diff(ticks) <= 0).any() or (np.diff(times) <= 0).any()):
                    raise ValueError(f"Invalid timing in {path}:{side}")
                if len(ticks):
                    cuts = np.flatnonzero(np.diff(ticks) != 1) + 1
                    for i, run in enumerate(np.split(ticks, cuts)):
                        lengths[f"{side}_{i:03d}"] = len(run)
        if lengths != {key: len(q) for key, q in arrays.items()}:
            raise ValueError(f"Segment mismatch in {path}")
        for q in arrays.values():
            if (q < limits[:, 0]).any() or (q > limits[:, 1]).any():
                raise ValueError(f"Out-of-range pose in {path}")
            groups[split].append(q)
    return groups, (list(layout.joint_names), limits)


class WindowSet:
    def __init__(self, runs, history, previous, horizon, stride):
        self.length = max(history, previous + 1) + horizon
        self.context = self.length - horizon
        self.history, self.previous = history, previous
        self.runs = runs
        self.stride = stride
        self.ends = np.cumsum([max(0, 1 + (len(run) - self.length) // stride) for run in runs])

    def __len__(self):
        return int(self.ends[-1]) if len(self.ends) else 0

    def batch(self, indices):
        rows = []
        for index in indices:
            segment = np.searchsorted(self.ends, index, side="right")
            previous = self.ends[segment - 1] if segment else 0
            start = self.stride * (index - previous)
            rows.append(self.runs[segment][start:start + self.length])
        q = np.stack(rows)
        c = self.context
        return q[:, c-self.history:c], q[:, c-1-self.previous:c-1], q[:, c:]


def load(manifest, history, previous, horizon, stride):
    groups, layout = trajectories(manifest)
    _, limits = layout
    sets = {}
    for split, runs in groups.items():
        normalized = [2 * (q - limits[:, 0]) / (limits[:, 1] - limits[:, 0]) - 1 for q in runs]
        sets[split] = WindowSet(normalized, history, previous, horizon, stride)
        if not len(sets[split]):
            raise ValueError(f"No usable windows in {split}")
    return sets, layout
