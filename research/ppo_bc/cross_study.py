"""Shared queue for the five directed transfer studies. All paths relative to OUT."""
import argparse
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

PAIRS = (("wuji", "allegro"), ("sharpa", "wuji"), ("allegro", "sharpa"),
         ("sharpa", "allegro"), ("wuji", "sharpa"))
MAPPINGS = ("joint", "palm")
BUDGETS = (100000, 50000, 25000, 500000, 1000000)
SCHEDULES = ((1, 1), (1, 4), (0, 1), (0, 4), (2, 2), (2, 4), (0, 2), (3, 3), (3, 4), (0, 3))
SEEDS = (303, 404, 505)


@dataclass(frozen=True)
class Task:
    target: str
    method: str
    samples: int
    steps: int
    source: str = ""
    mapping: str = ""
    low: int = 0
    high: int = 4

    @property
    def dataset(self):
        return Path(f"{self.source}-{self.target}", self.mapping)

    @property
    def pre(self):
        return self.dataset / f"pre-{self.low}"

    @property
    def base(self):
        if self.method == "pre":
            return self.pre
        if self.method == "transfer":
            return self.dataset / f"p{self.low}-f{self.high}" / str(self.samples)
        return Path(self.target, f"scratch-{self.steps}", self.method, str(self.samples))

    @property
    def run(self):
        if self.method == "pre":
            return self.base
        return self.base / ("lstm-d0" if self.method == "gaussian" else "lstm-d4")

    @property
    def tag(self):
        return "-".join(self.base.parts)

    @property
    def reference(self):
        if self.target == "wuji":
            return Path(os.environ["WUJI20"], "diffusion", str(self.samples), "lstm-d4")
        return Task(self.target, "diffusion", self.samples, 20000).run

    def ready(self):
        if self.method == "pre":
            return (self.dataset / "data/manifest.json").is_file()
        if self.target != "wuji" and not Path(self.target, "collected").exists():
            return False
        if self.method == "transfer" and not (self.pre / "complete").exists():
            return False
        return self.run == self.reference or (self.reference.parent / "trained").exists()

    def command(self):
        pre = self.dataset / "data" if self.method == "pre" else self.pre
        ref = "-" if self.method == "pre" or self.run == self.reference else self.reference.absolute()
        return list(map(str, ["bash", "code/research/ppo_bc/cross_fit.sh", self.target, self.base.absolute(),
                              self.method, self.samples, self.steps, pre.absolute(), self.low, self.high, ref]))


def tasks():
    for low in (1, 0, 2, 3):
        for mapping in MAPPINGS:
            for source, target in PAIRS:
                yield Task(target, "pre", 10000000, 20000, source, mapping, low)
    for n in BUDGETS:
        for steps in (20000, 40000):
            for method in ("diffusion", "gaussian"):
                for hand in ("allegro", "sharpa"):
                    yield Task(hand, method, n, steps)
    for low, high in SCHEDULES:
        for n in BUDGETS:
            for mapping in MAPPINGS:
                for source, target in PAIRS:
                    yield Task(target, "transfer", n, 20000, source, mapping, low, high)
    for n in (5000000, 10000000):
        for method in ("diffusion", "gaussian"):
            for hand in ("sharpa", "allegro"):
                yield Task(hand, method, n, 20000)


def check(task):
    run = task.run
    cfg = json.loads((run / "config.json").read_text())
    last = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])
    assert last["update"] == cfg["steps"] == task.steps and cfg["samples"] == task.samples
    assert cfg["seed"] == 101 and cfg["joint_names"] == json.loads(Path(task.target, "joints.json").read_text())
    assert (run / "checkpoint.pt").stat().st_size > 0
    if task.method == "pre":
        assert (cfg["source_hand"], cfg["target_hand"], cfg["mapping"], cfg["low"]) == (
            task.source, task.target, task.mapping, task.low)
        return
    if task.method == "transfer":
        assert cfg["source"] == json.loads((task.pre / "config.json").read_text())
        assert cfg["high"] == task.high and cfg["low"] == 0
    assert (run / "intervals.pt").read_bytes() == (task.reference / "intervals.pt").read_bytes()
    for seed in SEEDS:
        score = json.loads((run / f"full-{seed}.json").read_text())
        assert score["seed"] == seed and score["hand"] == task.target and score["num_envs"] == 1024
        assert score["episode"] == "after_startup" and score["metrics"]["capped_fraction"] == 0
        assert score["ppo_training"] == cfg["ppo_training"]
        assert Path(score["checkpoint"]).samefile(run / "checkpoint.pt")


def claim(task):
    with Path("work", task.tag + ".lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        except BlockingIOError:
            return False
        lock.seek(0)
        if lock.read().strip() == "complete" or (task.base / "complete").exists():
            return False
        for attempt in range(3):
            log = Path("work", f"{task.tag}.{attempt}.log")
            try:
                stream = log.open("x")
                break
            except FileExistsError:
                continue
        else:
            return False
        print(time.ctime(), "start", task.tag, attempt, flush=True)
        with stream:
            if task.run.exists() and not (task.base / "trained").exists():
                task.run.rename(task.run.with_name(f"{task.run.name}.interrupted-{time.time_ns()}"))
            rc = subprocess.call(task.command(), stdout=stream, stderr=subprocess.STDOUT)
            if not rc:
                try:
                    check(task)
                except Exception:
                    import traceback
                    traceback.print_exc(file=stream)
                    rc = 1
        log.with_suffix(".exit").write_text(str(rc))
        print(time.ctime(), "exit", task.tag, rc, flush=True)
        if rc:
            raise SystemExit(rc)
        (task.base / "complete").touch()
        lock.write("complete\n")
        lock.flush()
        return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--task")
    selection.add_argument("--sharpa-transfer", action="store_true",
                           help="Only claim short Sharpa-target transfer runs")
    args = parser.parse_args()
    os.chdir(os.environ["OUT"])
    Path("work").mkdir(exist_ok=True)
    queue = [t for t in tasks() if not args.task or t.tag == args.task]
    assert len({t.tag for t in queue}) == len(queue) == (1 if args.task else 588)
    if args.sharpa_transfer:
        queue = [t for t in queue if t.method == "transfer" and t.target == "sharpa"]
    while queue:
        queue = [t for t in queue if not (t.base / "complete").exists()]
        if not queue:
            break
        ran = any(claim(t) for t in queue if t.ready())
        if args.once or args.task:
            if args.task and not ran:
                raise SystemExit("Task not available")
            break
        if not ran:
            time.sleep(45)
