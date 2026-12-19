"""Packed palm IK for the three DeXtreme hand hosts."""
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from allegro_to_wuji import Hand, SOURCE, TARGET, fit, unit, vector


FINGERS = ("thumb", "index", "middle", "ring", "pinky")


class Chains:
    """Pack common fingers thumb-first. Pad four-joint chains on the left."""

    fk = Hand.fk

    def __init__(self, hand, urdf, names, fingers):
        self.hand = hand
        self.names = names
        root = ET.parse(urdf).getroot()
        nodes = {j.get("name"): j for j in root.findall("joint")}
        if sorted(n for n, j in nodes.items() if j.get("type") != "fixed") != sorted(names):
            raise ValueError("Asset and simulator joints differ")
        self.limits = np.array([[float(nodes[n].find("limit").get(k)) for n in names]
                                for k in ("lower", "upper")])
        self.fingers = fingers
        width = 5 if hand == "sharpa" else 4
        shape = (fingers, width)
        self.index = np.full(shape, -1, int)
        self.xyz = np.zeros((*shape, 3))
        self.rot = np.tile(np.eye(3), (*shape, 1, 1))
        self.axes = np.zeros_like(self.xyz)
        self.tip = np.zeros((fingers, 3))
        self.common = np.tile(np.arange(width - 4, width), (fingers, 1))
        for i, finger in enumerate(FINGERS[:fingers]):
            if hand == "allegro":
                if names != SOURCE:
                    raise ValueError(names)
                chain = [f"{finger}_joint_{j}" for j in range(4)]
                if i:
                    self.common[i] = [1, 0, 2, 3]
                tip = [f"{finger}_biotac_tip_joint"]
                offset = vector(root.find(f"link[@name='{finger}_biotac_tip']/collision/origin"), "xyz")
            elif hand == "wuji":
                if names != TARGET:
                    raise ValueError(names)
                chain = names[4*i:4*i+4]
                tip = [f"right_finger{i+1}_tip_fixed"]
                offset = np.zeros(3)
            elif hand == "sharpa":
                chain = [n for n in names if n.startswith(f"right_{finger}_")]
                if i == 0:
                    self.common[i] = [0, 1, 2, 4]  # MCP abduction is extra
                tip = [f"right_{finger}_{s}_fix_joint" for s in ("elastomer", "fingertip")]
                offset = np.zeros(3)
            else:
                raise ValueError(hand)
            if len(chain) != (5 if hand == "sharpa" and i in (0, 4) else 4):
                raise ValueError(chain)
            for a, b in zip(chain + tip, chain[1:] + tip):
                if nodes[a].find("child").get("link") != nodes[b].find("parent").get("link"):
                    raise ValueError((a, b))
            for j, name in enumerate(chain, width - len(chain)):
                node = nodes[name]
                origin = node.find("origin")
                self.index[i, j] = names.index(name)
                self.xyz[i, j] = vector(origin, "xyz") * 1000
                self.rot[i, j] = Rotation.from_euler("xyz", vector(origin, "rpy")).as_matrix()
                self.axes[i, j] = vector(node.find("axis"), "xyz")
            for name in reversed(tip):
                origin = nodes[name].find("origin")
                offset = vector(origin, "xyz") + Rotation.from_euler("xyz", vector(origin, "rpy")).apply(offset)
            self.tip[i] = offset * 1000
        self.active = self.index >= 0
        self.mask = np.zeros(len(names), bool)
        self.mask[self.index[self.active]] = True
        self.bounds = np.where(self.active, self.limits[:, self.index], 0.)
        poses, axes = self.fk(np.zeros((1, *shape)))
        origins = poses[0, np.arange(fingers), self.active.argmax(1)]
        self.center = origins[2]
        forward = unit(poses[0, 2, -1] - self.center)
        normal = unit(np.cross(forward, origins[1] - origins[3]))
        self.basis = np.stack((forward, np.cross(normal, forward), normal), axis=1)
        self.length = np.linalg.norm(self.xyz[2, -3:], axis=-1).sum() + np.linalg.norm(self.tip[2])
        self.common_axes = axes[0, np.arange(fingers)[:, None], self.common] @ self.basis

    def pack(self, q):
        return np.where(self.active, q[..., self.index], 0.)


class Mapping:
    def __init__(self, src, dst):
        self.src, self.dst = src, dst
        self.scale = dst.length / src.length
        self.transform = src.basis @ dst.basis.T * self.scale
        self.rows = np.arange(src.fingers)[:, None]
        self.matched = np.zeros_like(dst.active)
        self.matched[self.rows, dst.common] = True
        # Sharpa non-thumb MCP abduction has the opposite sign to Wuji.
        # Keep the previous Allegro/Wuji convention on near-orthogonal axes.
        self.sign = np.ones_like(src.common, dtype=float)
        if "sharpa" in (src.hand, dst.hand):
            self.sign[1:, 1] = -1.
        self.pairs = np.triu_indices(src.fingers, 1)

    def solve(self, angles, prior, penalty, angle_penalty, iterations):
        src, dst = self.src, self.dst
        q = src.pack(angles)
        points = src.fk(q)[0][:, :, -3:]
        target = (points - src.center) @ self.transform + dst.center
        initial = np.zeros((len(q), *dst.index.shape))
        initial[:, self.rows, dst.common] = self.sign * q[:, self.rows, src.common]
        lo, hi = dst.bounds
        initial = initial.clip(lo, hi)
        x = fit(dst, target, initial, lo, hi, None if prior is None else dst.pack(prior),
                penalty, angle_penalty, iterations, self.matched)
        out = np.zeros((len(q), len(dst.names)))
        out[:, dst.index[dst.active]] = x[:, dst.active]
        tips = dst.fk(x)[0][:, :, -1]
        i, j = self.pairs
        gap = np.linalg.norm(tips[:, i] - tips[:, j], axis=-1)
        ref = np.linalg.norm(target[:, i, -1] - target[:, j, -1], axis=-1)
        return out, np.abs(gap - ref)
