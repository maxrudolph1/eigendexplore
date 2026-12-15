"""Stack two matched 20-second examples from each of six policy clips."""

import argparse
import subprocess
from pathlib import Path

import imageio_ffmpeg


def compare(folder):
    names = ["teacher", "lstm-d0", "lstm-d1", "lstm-d2", "lstm-d4", "h16-d1-p1"]
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-n"]
    filters = []
    for i, name in enumerate(names):
        cmd.extend(["-threads", "2", "-i", str(folder / f"{name}-k1.mp4")])
        filters.append(f"[{i}:v]split=2[a{i}][b{i}]")
        filters.append(f"[a{i}]crop=640:540:0:0[x{i}]")
        filters.append(f"[b{i}]crop=640:540:640:0[y{i}]")
        filters.append(f"[x{i}][y{i}]concat=n=2:v=1:a=0[t{i}]")
    inputs = "".join(f"[t{i}]" for i in range(6))
    filters.append(inputs + "xstack=inputs=6:layout=0_0|640_0|1280_0|0_540|640_540|1280_540[out]")
    cmd.extend(
        [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
            "-c:v",
            "libx264",
            "-crf",
            "19",
            "-threads",
            "8",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(folder / "comparison.mp4"),
        ]
    )
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("videos", type=Path)
    compare(p.parse_args().videos)
