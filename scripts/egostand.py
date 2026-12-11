"""Prepare extracted EgoStand episodes for the upstream 6 Hz MANO and robot solvers."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from egosuite_landmarks import FPS, landmarks, read_parquets


def split_episodes(ids, seed):
    ordered = sorted(ids, key=lambda uid: hashlib.sha256(f"{seed}:{uid}".encode()).digest())
    if len(ordered) < 3:
        raise ValueError("Need at least three recordings")
    held = set(ordered[:max(1, round(len(ordered) * .15))])
    return {uid: "val" if uid in held else "train" for uid in sorted(ids)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episode", action="append", help="Restrict to these UUIDs before splitting")
    args = parser.parse_args()
    summary = json.loads((args.dataset / "egostand_pose_summary.json").read_text())
    paths = {}
    for record in summary["recordings"]:
        path = args.dataset / "egostand_hand_poses" / record["path"]
        uid = path.parent.name
        if args.episode and uid not in args.episode:
            continue
        if uid in paths or record["episodes"] != 1:
            raise ValueError(f"Expected one extracted Parquet per UUID at {path}")
        paths[uid] = path
    if args.episode and set(args.episode) != paths.keys():
        raise ValueError("Unknown episode")
    split = split_episodes(paths, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    for uid, path in sorted(paths.items()):
        quality = args.dataset / "quality" / f"{uid}.json"
        if not quality.is_file():
            raise FileNotFoundError(quality)
        sides = read_parquets([path], quality)
        if sides is None:
            raise ValueError(f"Missing pose columns in {path}")
        values = landmarks(sides, keep_source_times=True)
        dest = args.output / "landmarks" / split[uid] / f"{uid}.npz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest, **values)
    metadata = dict(hz=FPS, seed=args.seed, revision=summary["revision"], episodes=split)
    (args.output / "split.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
