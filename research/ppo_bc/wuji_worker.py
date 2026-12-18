"""Claim independent fits on shared storage, resume evaluation and retry interruptions."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import time

ROOT = Path.cwd()
SIZES = [25000, 50000, 100000, 500000, 1000000]
SPLITS = [(0,4), (0,1), (0,2), (0,3), (1,4), (1,1), (2,4), (2,2), (3,4), (3,3)]


def tasks():
    for mapping in ('joint', 'palm'):
        if mapping == 'joint' and not Path('joint/train/manifest.json').exists():
            continue
        for i in (2, 0, 1, 3):
            yield mapping, 'pre', i, Path(mapping, f'pre-{i}')
    for size in (2, 0, 1, 3, 4):
        for split in (7, 6, 0, 2, 5, 4, 1, 9, 8, 3):
            low, high = SPLITS[split]
            for mapping in ('palm', 'joint'):
                if Path(mapping, f'pre-{low}', 'ready').exists():
                    yield mapping, 'fine', 5*split + size, Path(mapping, f'p{low}-f{high}', str(SIZES[size]))


def claim(task, once):
    mapping, mode, i, root = task
    tag = f'{mapping}-{mode}-{i}'
    flag = root / ('ready' if mode == 'pre' else 'complete')
    lock = Path('work', tag + '.lock')
    if flag.exists():
        return False
    with lock.open('a+') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        # A remote worker may still cache a missing completion flag. Read
        # the claim file under its lock before repeating a completed job.
        handle.seek(0)
        if handle.read().strip() == 'complete' or flag.exists():
            return False
        attempt = len(list(Path('work').glob(tag + '.*.log')))
        if attempt >= 3:
            return False
        run = root if mode == 'pre' else root / 'lstm-d4'
        if run.exists() and not (root / 'trained').exists():
            run.rename(run.with_name(run.name + f'.interrupted-{time.time_ns()}'))
        log = Path('work', f'{tag}.{attempt}.log')
        print(time.ctime(), tag, 'starting', log, flush=True)
        with log.open('x') as out:
            rc = subprocess.call(['bash', 'code/research/ppo_bc/wuji_transfer.sh', mode, mapping],
                                 env=dict(os.environ, SLURM_ARRAY_TASK_ID=str(i)),
                                 stdout=out, stderr=subprocess.STDOUT)
        if not rc and mode == 'pre':
            assert (root / 'checkpoint.pt').stat().st_size > 0
            flag.touch()
        print(time.ctime(), tag, 'exit', rc, flush=True)
        log.with_suffix('.exit').write_text(str(rc))
        if not rc:
            handle.write('complete\n')
            handle.flush()
        elif once:
            raise SystemExit(rc)
        else:
            time.sleep(20)
        return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    Path('work').mkdir(exist_ok=True)
    while True:
        worked = any(claim(task, args.once) for task in tasks())
        if args.once or sum(len(list((ROOT / m).glob('p*-f*/*/complete'))) for m in ('palm', 'joint')) == 100:
            break
        if not worked:
            time.sleep(45)
