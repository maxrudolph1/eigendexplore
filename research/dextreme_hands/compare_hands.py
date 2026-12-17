"""Synchronized URDF mesh playback of Allegro and three Wuji transfers."""

import argparse
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import imageio_ffmpeg
import numpy as np
import pyrender as pr
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from allegro_to_wuji import Hand, SOURCE, TARGET, unit, vector


def origin(node):
    mat = np.eye(4)
    element = node.find("origin")
    if element is not None:
        mat[:3, 3] = vector(element, "xyz")
        mat[:3, :3] = Rotation.from_euler("xyz", vector(element, "rpy")).as_matrix()
    return mat


def load_model(path, source):
    root = ET.parse(path).getroot()
    base = "palm_link" if source else "right_palm_link"
    links = {}
    for link in root.findall("link"):
        name = link.get("name")
        if name == "allegro_mount":
            continue
        visual = link.find("visual")
        filename = visual.find("geometry/mesh").get("filename")
        mesh_path = path.parent / filename
        if not mesh_path.exists():
            mesh_path = path.parent.parent / filename
        mesh = trimesh.load(mesh_path, force="mesh")
        mesh.apply_transform(origin(visual))
        thumb = name.startswith(("thumb", "right_finger1_"))
        tip = "tip" in name
        color = (0.48, 0.60, 0.73) if name == base else (0.75, 0.83, 0.9)
        if name.startswith("right_finger5_"):
            color = (0.2, 0.27, 0.35)
        elif thumb:
            color = (1.0, 0.36, 0.08) if tip else (0.92, 0.54, 0.22)
        elif tip:
            color = (0.06, 0.74, 0.76)
        mat = pr.MetallicRoughnessMaterial(baseColorFactor=(*color, 1.), metallicFactor=.14,
                                          roughnessFactor=.62, doubleSided=True)
        links[name] = pr.Mesh.from_trimesh(mesh, material=mat, smooth=False)
    joints = []
    names = SOURCE if source else TARGET
    for joint in root.findall("joint"):
        child = joint.find("child").get("link")
        if child == base:
            continue
        mat = origin(joint)
        if joint.get("type") == "revolute":
            axis = vector(joint.find("axis"), "xyz")
            idx = names.index(joint.get("name"))
        else:
            idx, axis = None, None
        joints.append((joint.find("parent").get("link"), child, mat, idx, axis))
    hand = Hand(path, source)
    return base, links, joints, hand


def poses(model, q):
    base, _, joints, _ = model
    frames = {base: np.eye(4)}
    for parent, child, mat, idx, axis in joints:
        pose = frames[parent] @ mat
        if idx is not None:
            pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(q[idx] * axis).as_matrix()
        frames[child] = pose
    return frames


def inputs(folder, lane, src, dst):
    data = []
    for file, names in zip(("angles", "finger", "palm"), (SOURCE, TARGET, TARGET)):
        with np.load(folder / (file + ".npz")) as saved:
            if saved["joint_names"].tolist() != names or (file != "angles" and saved["anchor"] != file):
                raise ValueError(file)
            data.append(saved["q"][:, lane])
    q, finger, palm = data
    common = q.reshape(-1, 4, 4)[:, [3, 0, 1, 2]]
    initial = common.copy()
    initial[:, 1:, :2] = common[:, 1:, 1::-1]
    direct = np.pad(initial.reshape(len(q), 16), ((0, 0), (0, 4))).clip(*dst.limits)
    i, j = np.triu_indices(4, 1)

    def distances(hand, angles):
        tip = hand.fk(angles)[0][:, :, -1]
        return np.linalg.norm(tip[:, i] - tip[:, j], axis=2)

    ref = distances(src, common) * dst.length[2] / src.length[2]
    errors = [np.abs(distances(dst, v[:, :16].reshape(-1, 4, 4)) - ref).mean(1)
              for v in (direct, finger, palm)]
    return (q, direct, finger, palm), errors


def layout(scene, model, column):
    _, links, _, hand = model
    views = []
    for row, eye in enumerate(([0, 0, -1], [.32, 1, -.38])):
        z = unit(np.array(eye))
        x = unit(np.cross([1, 0, 0], z))
        y = np.cross(z, x)
        transform = np.eye(4)
        transform[:3, :3] = np.stack((x, y, z)) @ hand.basis.T * (1.45 if column == 0 else 1.66)
        center = hand.xyz[2, 0] / 1000 + hand.basis @ [0.004, 0.006, -0.035]
        transform[:3, 3] = [(column - 1.5) * .48 - (.027 if column == 0 else .009), .182 - row * .433, 0] - transform[:3, :3] @ center
        views.append((transform, {key: scene.add(mesh) for key, mesh in links.items()}))
    return views


def font(size, style="Bold"):
    return ImageFont.truetype("Lato-" + style + ".ttf", size)


TITLE, LABEL, SMALL = font(32), font(26), font(20, "Regular")


def annotate(frame, t, lane, errors, speed):
    im = Image.fromarray(frame)
    draw = ImageDraw.Draw(im)
    white, dim, cyan = "#eff6fc", "#a9bfd3", "#5be3db"
    draw.rectangle((0, 0, 1919, 68), fill="#101b29")
    draw.text((30, 13), "Allegro to Wuji   /   Joint motion", font=TITLE, fill=white)
    draw.text((1890, 21), f"Lane {lane:02d}     •     {speed}× speed     •     {t/30:05.2f} s",
              font=LABEL, fill=white, anchor="ra")
    for k, label in enumerate(("Allegro  /  Source", "Wuji  /  Direct angles",
                               "Wuji  /  Finger IK", "Wuji  /  Palm IK")):
        mid = 240 + 480 * k
        if k:
            draw.line((mid-240, 82, mid-240, 1001), fill="#36475a", width=2)
        draw.text((mid, 81), label, font=LABEL, fill=white, anchor="ma")
        sub = f"Spacing error   {errors[k-1][t]:.1f} mm" if k else "Measured joint angles"
        draw.text((mid, 116), sub, font=SMALL, fill=cyan, anchor="ma")
    draw.line((16, 564, 1904, 564), fill="#36475a", width=2)
    draw.text((25, 1019), "Palm view above   /   Thumb side below", font=SMALL, fill=dim)
    draw.text((1895, 1019), "Spacing error averages six fingertip pairs after scaling for hand size.",
              font=SMALL, fill=dim, anchor="ra")
    draw.rectangle((0, 1068, 1919, 1079), fill="#203549")
    draw.rectangle((0, 1068, int(1919 * (t+1) / len(errors[0])), 1079), fill=cyan)
    return im


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("allegro", "wuji", "folder", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--lane", type=int, default=8)
    parser.add_argument("--slow", action="store_true")
    parser.add_argument("--preview", type=int)
    args = parser.parse_args()
    a, w = load_model(args.allegro, True), load_model(args.wuji, False)
    data, errors = inputs(args.folder, args.lane, a[-1], w[-1])
    scene = pr.Scene(bg_color=[12, 21, 33, 255], ambient_light=[.31, .34, .4])
    camera = np.eye(4)
    camera[2, 3] = 2
    scene.add(pr.OrthographicCamera(xmag=.96, ymag=.54), pose=camera)
    for direction, brightness in [([-.5, .75, 1], 2.3), ([.8, .1, .5], 1.1), ([0, 1, -.5], 1.4)]:
        z = unit(np.array(direction))
        x = unit(np.cross([0, 1, 0], z))
        pose = np.eye(4)
        pose[:3, :3] = np.stack((x, np.cross(z, x), z), axis=1)
        scene.add(pr.DirectionalLight(color=np.ones(3), intensity=brightness), pose=pose)
    models = (a, w, w, w)
    panels = [layout(scene, model, k) for k, model in enumerate(models)]
    renderer = pr.OffscreenRenderer(1920, 1080)

    def render(t):
        for model, views, q in zip(models, panels, data):
            frames = poses(model, q[t])
            for transform, nodes in views:
                for key, node in nodes.items():
                    scene.set_pose(node, transform @ frames[key])
        rgb, _ = renderer.render(scene, flags=pr.RenderFlags.SKIP_CULL_FACES)
        return annotate(rgb, t, args.lane, errors, "0.5" if args.slow else "1")

    try:
        if args.preview is not None:
            render(args.preview).save(args.output)
            return
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-n", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", "15" if args.slow else "30",
               "-i", "-", "-c:v", "libx264", "-threads", "5", "-crf", "16", "-pix_fmt",
               "yuv420p", "-movflags", "+faststart", str(args.output)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
            for t in range(len(data[0])):
                writer.stdin.write(render(t).tobytes())
        if writer.returncode:
            raise RuntimeError("Video encoding failed")
    finally:
        renderer.delete()


if __name__ == "__main__":
    main()
