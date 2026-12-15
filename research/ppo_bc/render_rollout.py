"""Render two fixed lanes and one long example per frozen student at real speed."""

import argparse
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from replay_mesh import Renderer

W, H = 640, 540
INK, MUTED = "#f3f7fc", "#a8bbcd"
MINT, BLUE, AMBER = "#64e6c1", "#8fbcff", "#ffbc77"


@lru_cache(None)
def font(size, bold=False):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def name(meta):
    key = meta["condition"]
    if key == "joint_absolute":
        return "PPO teacher", "Recurrent", AMBER
    if key.startswith("lstm-"):
        d = int(key[-1])
        return ("Direct BC" if not d else f"{d}-step diffusion"), "Recurrent", MINT
    h, d, p = key.split("-")
    method = "Direct BC" if d == "direct" else f"{d[1:]}-step diffusion"
    label = f"MLP   /   {h[1:]} frame" + ("s" if h != "h1" else "")
    if p != "p1":
        label += f"   /   plan {p[1:]}   /   play {meta['execute']}"
    return method, label, BLUE


def selection(data):
    done = data["end"] + data["timeout"]
    lengths = np.where(done.any(0), done.argmax(0) + 1, len(done))
    possible = np.where(np.isin(np.arange(len(lengths)), [9, 0]), -1, lengths)
    return [9, 0, int(possible.argmax())], lengths


def tile(scene, info, lane, example, tick, done, count, flash):
    title, label, accent = info
    out = Image.new("RGB", (W, H), "#0c1522")
    out.paste(scene, (0, 60))
    dr = ImageDraw.Draw(out)
    dr.rectangle((0, 0, W, 59), fill="#101e2e")
    dr.rectangle((0, 0, 4, 59), fill=accent)
    dr.text((21, 5), title, font=font(23, True), fill=INK)
    dr.text((22, 34), label, font=font(16), fill=accent)
    lane_title = ("Long example   /   " if example else "") + f"Lane {lane:02d}"
    dr.text((W - 18, 17), lane_title, font=font(16, True), fill=INK, anchor="rt")
    dr.line((0, 60, W, 60), fill="#283a4c")
    dr.text((W * 0.865, 84), "TARGET", font=font(14, True), fill=MUTED, anchor="mt")
    dr.text((20, 80), "GOALS", font=font(14, True), fill=MUTED)
    dr.text((18, 100), f"{count:02d}", font=font(38, True), fill=MINT if flash else INK)
    if flash:
        dr.text((79, 113), "+1", font=font(21, True), fill=MINT)
    dr.text((21, H - 35), f"{(tick + 1) / 30:04.1f} s", font=font(17), fill=MUTED)
    if done:
        dr.rounded_rectangle((W - 226, H - 52, W - 17, H - 13), 8, fill="#492c21")
        dr.text((W - 121, H - 33), "Episode ended", font=font(19, True), fill=AMBER, anchor="mm")
    dr.rectangle((0, H - 4, int((tick + 1) / 600 * W), H - 1), fill=accent)
    dr.line((W - 1, 0, W - 1, H - 1), fill="#354354")
    return out


def render(path, dest, renderer, preview=False):
    with np.load(path) as d:
        meta = json.loads(str(d["metadata"]))
        info = name(meta)
        lanes, lengths = selection(d)
        poses, scale = d["poses"], d["scale"]
        bonus = d["bonus"] > 0
        goals = bonus.cumsum(0)
        done = d["end"] + d["timeout"]
        assert meta["fps"] == 30 and (scale > 0).all()
        assert list(d["links"]) == renderer.links
    dest.mkdir(exist_ok=True, parents=True)
    target = dest / (path.stem + ".mp4")
    print(path.stem, lanes, lengths[lanes], flush=True)
    if not preview:
        tmp = target.with_suffix(".tmp.mp4")
        enc = subprocess.Popen(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{3 * W}x{H}",
                "-r",
                "30",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "4",
                "-crf",
                "19",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(tmp),
            ],
            stdin=subprocess.PIPE,
        )
    last = {}
    for t in [45] if preview else range(len(poses)):
        frame = Image.new("RGB", (3 * W, H))
        for j, lane in enumerate(lanes):
            if t < lengths[lane] or preview:
                scene = renderer.draw(poses[t, lane], scale[t, lane])
                last[lane] = tile(
                    scene,
                    info,
                    lane,
                    j == 2,
                    t,
                    done[t, lane],
                    goals[t, lane],
                    bonus[max(t - 10, 0) : t + 1, lane].any(),
                )
            frame.paste(last[lane], (j * W, 0))
        if preview:
            frame.save(dest / (path.stem + ".png"))
        else:
            enc.stdin.write(frame.tobytes())
    if not preview:
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError(target)
        tmp.replace(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("urdf", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("rollouts", type=Path, nargs="+")
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    links = list(np.load(a.rollouts[0])["links"])
    renderer = Renderer(a.urdf, links)
    renderer.links = links
    for path in a.rollouts:
        render(path, a.output, renderer, a.preview)
