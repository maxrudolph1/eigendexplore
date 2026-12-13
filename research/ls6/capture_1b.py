"""Keep atomic DPPO checkpoints for matched evaluations, independent of the trainers."""
import os
from pathlib import Path
import sys
import time
import torch
from horizon import clock
from performance import INTERVAL

root = Path(sys.argv[1]).resolve()
dest = root / "evaluation" / "snapshots"
dest.mkdir(parents=True, exist_ok=True)
seen = {}
while True:
    for source in root.glob("*-ft*/checkpoint.pt"):
        name = source.parent.name
        stat = source.stat()
        stamp = (stat.st_ino, stat.st_mtime_ns)
        if seen.get(name) == stamp:
            continue
        temp = dest / ("." + name)
        temp.unlink(missing_ok=True)
        os.link(source, temp)
        i = torch.load(temp, weights_only=True, map_location="cpu", mmap=True)["iteration"]
        legacy = not (source.parent / "performance.jsonl").exists()
        cfg, _, update = clock(source.parent)
        if (i * update) % (100 * INTERVAL) == 0 or i == cfg["iterations"] or (legacy and not any(dest.glob(name + ".*.pt"))):
            temp.replace(dest / f"{name}.{i}.pt")
            print(name, i, flush=True)
        else:
            temp.unlink()
        seen[name] = stamp
    expected = int(os.environ.get("DPPO_CONDITIONS", 10))
    saved = [p for p in root.glob("*-ft*/checkpoint.pt")]
    if len(saved) == expected and all((dest / f"{p.parent.name}.{clock(p.parent)[0]['iterations']}.pt").exists() for p in saved):
        break
    time.sleep(45)
