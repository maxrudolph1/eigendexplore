"""Offline Allegro to Wuji retargeting from measured joint angles in radians."""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


FINGERS = ("thumb", "index", "middle", "ring")
SOURCE = [f"{f}_joint_{j}" for f in (*FINGERS[1:], "thumb") for j in range(4)]
TARGET = [f"right_finger{i}_joint{j}" for i in range(1, 6) for j in range(1, 5)]


def vector(element, key):
    return np.array(element.get(key).split(), dtype=float)


def unit(v):
    return v / np.linalg.norm(v)


class Hand:
    """Four independent chains in thumb-first order, distances in mm."""

    def __init__(self, path, allegro):
        root = ET.parse(path).getroot()
        joints = {j.get("name"): j for j in root.findall("joint")}
        names = SOURCE if allegro else TARGET
        if [n for n, j in joints.items() if j.get("type") != "fixed"] != names:
            raise ValueError("Unexpected URDF joint order")
        self.limits = np.array([[float(joints[n].find("limit").get(k)) for n in names]
                                for k in ("lower", "upper")])
        chains = SOURCE[12:] + SOURCE[:12] if allegro else TARGET[:16]
        links = [joints[n] for n in chains]
        self.xyz = np.array([vector(j.find("origin"), "xyz") for j in links]).reshape(4, 4, 3) * 1000
        angles = [vector(j.find("origin"), "rpy") for j in links]
        self.rot = Rotation.from_euler("xyz", angles).as_matrix().reshape(4, 4, 3, 3)
        self.axes = np.array([vector(j.find("axis"), "xyz") for j in links]).reshape(4, 4, 3)
        tips = []
        for i, finger in enumerate(FINGERS):
            fixed = joints[f"{finger}_biotac_tip_joint" if allegro else f"right_finger{i+1}_tip_fixed"]
            origin = fixed.find("origin")
            offset = vector(origin, "xyz")
            if allegro:
                # The BioTac frame coincides with the distal joint on this host.
                link = root.find(f"link[@name='{finger}_biotac_tip']")
                offset += Rotation.from_euler("xyz", vector(origin, "rpy")).apply(
                    vector(link.find("collision/origin"), "xyz"))
            tips.append(offset)
        self.tip = np.array(tips) * 1000
        zero = self.fk(np.zeros((1, 4, 4)))[0][0]
        forward = unit(zero[2, -1] - self.xyz[2, 0])
        normal = unit(np.cross(forward, self.xyz[1, 0] - self.xyz[3, 0]))
        self.basis = np.stack((forward, np.cross(normal, forward), normal), axis=1)
        self.length = np.linalg.norm(self.xyz[:, 1:], axis=-1).sum(1) + np.linalg.norm(self.tip, axis=1)

    def fk(self, q):
        pos, rot = np.zeros(3), np.eye(3)
        points, axes = [], []
        for j in range(self.xyz.shape[1]):
            pos = pos + (rot @ self.xyz[:, j, :, None])[..., 0]
            rot = rot @ self.rot[:, j]
            axis = self.axes[:, j]
            points.append(np.broadcast_to(pos, (*q.shape[:2], 3)))
            axes.append(np.broadcast_to((rot @ axis[..., None])[..., 0], points[-1].shape))
            turns = Rotation.from_rotvec((axis * q[:, :, j, None]).reshape(-1, 3))
            rot = rot @ turns.as_matrix().reshape(-1, self.xyz.shape[0], 3, 3)
        points.append(pos + (rot @ self.tip[..., None])[..., 0])
        return np.stack(points, 2), np.stack(axes, 2)


def fit(dst, target, initial, lo, hi, prior, penalty, angle_penalty, iterations, matched=1.):
    """Fit each chain's two distal joint origins and tip, in millimeters."""
    width = initial.shape[-1]
    # A NaN prior indicates a new trajectory with no preceding pose.
    if prior is None:
        x, weight = initial.copy(), 0.
    else:
        reference = prior.reshape(initial.shape)
        present = np.isfinite(reference).all(axis=-1, keepdims=True)
        x = np.where(present, reference, initial)
        weight = present * penalty ** 2
    start = x.copy()
    # Penalize distance to the reordered, limit-clipped source angles.
    angle_weight = (angle_penalty ** 2) * matched
    weights = np.array([0.5, 0.5, 1.0])[:, None]
    mask = np.arange(width) < np.arange(width-2, width+1)[:, None]
    best = np.full(initial.shape[:2], np.inf)
    result = x.copy()
    for _ in range(iterations):
        p, axis = dst.fk(x)
        delta = target - p[:, :, -3:]
        residual = (delta * weights).reshape(*initial.shape[:2], 9, 1)
        cost = (residual ** 2).sum((-2, -1))
        cost += (weight * (x - start) ** 2).sum(-1)
        cost += (angle_weight * (x - initial) ** 2).sum(-1)
        result = np.where((cost < best)[..., None], x, result)
        best = np.minimum(cost, best)
        # Revolute joint Jacobian, zero for points upstream of each axis.
        lever = p[:, :, -3:, None] - p[:, :, None, :width]
        jac = np.cross(axis[:, :, None], lever) * mask[..., None]
        jac = (jac.swapaxes(-1, -2) * weights[..., None]).reshape(*initial.shape[:2], 9, width)
        jt = jac.swapaxes(-1, -2)
        hessian = jt @ jac + (100 + angle_weight + np.asarray(weight))[..., None] * np.eye(width)
        rhs = jt @ residual + (weight * (start - x))[..., None]
        rhs += (angle_weight * (initial - x))[..., None]
        # Re-solve over free joints when a proposed step exceeds the limits.
        step = np.linalg.solve(hessian, rhs)[..., 0]
        fixed = np.zeros_like(x, dtype=bool)
        for _ in range(3):
            fixed |= (x + step < lo) | (x + step > hi)
            pinned = np.where(fixed, (x + step).clip(lo, hi) - x, 0)
            system = np.where(fixed[..., :, None], np.eye(width), hessian)
            step = np.linalg.solve(system, np.where(fixed, pinned, rhs[..., 0])[..., None])[..., 0]
        x = (x + step.clip(-0.25, 0.25)).clip(lo, hi)
    return result


def solve(src, dst, angles, anchor, *, prior=None, penalty=0., angle_penalty=0., iterations=24):
    q = angles.reshape(-1, 4, 4)[:, [3, 0, 1, 2]]
    points, _ = src.fk(q)
    # Match intermediate joints and tips relative to each fixed finger base.
    transform = src.basis @ dst.basis.T
    target = ((points[:, :, 2:] - points[:, :, :1]) @ transform
              * (dst.length / src.length)[None, :, None, None] + dst.xyz[:, None, 0])
    scale = dst.length[2] / src.length[2]
    if anchor == "palm":
        target = (points[:, :, 2:] - points[:, 2:3, :1]) @ transform * scale + dst.xyz[2, 0]
    elif anchor != "finger":
        raise ValueError(anchor)
    lo, hi = dst.limits[:, :16].reshape(2, 4, 4)
    # Wuji flexion precedes abduction on the three non-thumb fingers.
    initial = q.copy()
    initial[:, 1:, :2] = q[:, 1:, 1::-1]
    initial = initial.clip(lo, hi)
    result = fit(dst, target, initial, lo, hi, None if prior is None else prior[..., :16],
                 penalty, angle_penalty, iterations)
    out = np.zeros((len(q), 20))
    out[:, :16] = result.reshape(-1, 16)
    if not np.isfinite(out).all() or (out < dst.limits[0]).any() or (out > dst.limits[1]).any():
        raise ValueError("Invalid Wuji angles")
    # A shared diagnostic independent of the choice of target anchors.
    i, j = np.triu_indices(4, 1)
    def gaps(tip):
        return np.linalg.norm(tip[:, i] - tip[:, j], axis=-1)

    reference = scale * gaps(points[:, :, -1])
    errors, spacing = [], []
    for v in (initial, result):
        tips = dst.fk(v)[0][:, :, -1]
        errors.append(np.linalg.norm(tips - target[:, :, -1], axis=-1))
        spacing.append(np.abs(gaps(tips) - reference))
    return out.reshape(*angles.shape[:-1], 20), np.stack(errors), np.stack(spacing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("allegro", "wuji", "angles", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--anchor", choices=("finger", "palm"), default="finger")
    args = parser.parse_args()
    src, dst = Hand(args.allegro, True), Hand(args.wuji, False)
    with np.load(args.angles) as data:
        q = data["q"]
        if (data["joint_names"].tolist() != SOURCE or q.shape[-1] != 16
                or not q.size or not np.isfinite(q).all()):
            parser.error("Expected finite Allegro angles in simulator order")
    out, errors, spacing = solve(src, dst, q, args.anchor)
    with args.output.open("xb") as stream:
        np.savez(stream, q=out, joint_names=TARGET, tip_error_mm=errors[1].reshape(*q.shape[:-1], 4),
                 finger_names=FINGERS, anchor=args.anchor)
    for label, error, gap in zip(("direct", "ik"), errors, spacing):
        print(json.dumps(dict(method=label, anchor=args.anchor, frames=len(error),
                              mean_mm=error.mean(), spacing_mae_mm=gap.mean(),
                              p95_mm=np.percentile(error, 95),
                              by_finger_mm=dict(zip(FINGERS, error.mean(0))))))


if __name__ == "__main__":
    main()
