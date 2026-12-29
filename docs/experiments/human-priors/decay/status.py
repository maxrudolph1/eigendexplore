"""Report live Allegro LR study progress from Slurm and disk without relaunching."""
from collections import Counter
import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parent
job = (root / "core-job").read_text().strip()
live = subprocess.run(["squeue", "-r", "-h", "-j", job, "-o", "%K %T %M %R"],
                      text=True, stdout=subprocess.PIPE)
states = {int(line.split()[0]): line.split(maxsplit=1)[1] for line in live.stdout.splitlines()}
totals = Counter()
for i, line in enumerate((root / "plan/tasks.tsv").read_text().splitlines()):
    seed, arm, horizon = line.split()
    out = root / "core" / seed / arm / horizon
    scores = root / "scores" / seed / arm / horizon
    updates = 0
    if (out / "progress.jsonl").exists():
        entries = (out / "progress.jsonl").read_text().splitlines()
        for item in reversed(entries):
            try:
                updates = int(json.loads(item)["update"])
                break
            except json.JSONDecodeError:
                continue
    if (scores / "verified").is_file():
        state = "verified"
    elif i in states:
        state = states[i]
    else:
        state = "check logs"
    totals[state.split()[0]] += 1
    n = sum((scores / f"{s}.json").is_file() for s in (303, 404, 505))
    print(f"{job}_{i:<2} {seed} {arm:3} {horizon}   {updates:5}/10000   eval {n}/3   {state}")
print(dict(totals))
