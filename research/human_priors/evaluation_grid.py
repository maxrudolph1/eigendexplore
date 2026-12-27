"""Plan and pool deterministic evaluations on the three-hand 2B grid."""
import csv
import itertools
import json
import math
from pathlib import Path
import statistics
import sys
import zipfile

BATCH = 3072 * 16
FINAL = 40691
SEEDS = (303, 404, 505)
HANDS = ('allegro', 'wuji', 'sharpa')
ARMS = ('IID', 'EigenDExplore', 'P', 'DP')
TRAIN = range(101, 106)
SAVED = (*range(0, FINAL, 1000), FINAL)
GRID = {t: min(SAVED, key=lambda u: abs(u * BATCH - t))
        for t in range(0, 2_000_000_001, 100_000_000)}


def snapshot(path, fields, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def checkpoint(run, update):
    path = run / f'update-{update}.pth'
    # Writers save directly to the final filename. Wait for a closed ZIP directory.
    return path if path.is_file() and zipfile.is_zipfile(path) else None


def scan(root):
    out = root/'eval'
    scores, pending, summary = [], [], []
    for target, update in GRID.items():
        for hand, arm in itertools.product(HANDS, ARMS):
            paired = []
            for train in TRAIN:
                rel = Path(hand)/str(train)/arm
                folder = out/rel/str(update)
                rows = []
                for seed in SEEDS:
                    path = folder/f'{seed}.json'
                    if not path.exists():
                        continue
                    row = json.loads(path.read_text())
                    expected = dict(hand=hand, arm=arm, train_seed=train, eval_seed=seed,
                                    update=update, environment_steps=update*BATCH, episodes=1024,
                                    deterministic=True, fixed_play=True, action_ema=.1878, success_limit=30)
                    if any(row[k] != v for k,v in expected.items()) or not 0 <= row['goals_per_episode'] <= 30:
                        raise ValueError(f'Incorrect evaluation record {path}')
                    rows.append(row)
                if len(rows) != len(SEEDS):
                    runs = [root/hand/stage/str(train)/arm for stage in ('resume','core')]
                    ck = next((p for p in (checkpoint(run, update) for run in runs) if p), None)
                    if ck and not (folder/'blocked').exists():
                        pending.append(dict(hand=hand, arm=arm, train_seed=train, update=update,
                                            checkpoint=str(ck), folder=str(folder)))
                    continue
                if len({r['checkpoint'] for r in rows}) != 1:
                    raise ValueError(f'Mixed checkpoints in {folder}')
                episodes = sum(r['episodes'] for r in rows)
                mean = sum(r['episodes']*r['goals_per_episode'] for r in rows)/episodes
                paired.append(mean)
                scores.append(dict(hand=hand, arm=arm, train_seed=train, target_steps=target,
                                   update=update, environment_steps=update*BATCH,
                                   episodes=episodes, goals_per_episode=mean))
            if len(paired) == len(TRAIN):
                summary.append(dict(hand=hand, arm=arm, target_steps=target, update=update,
                                    environment_steps=update*BATCH, training_seeds=len(paired),
                                    goals_per_episode=statistics.mean(paired),
                                    standard_error=statistics.stdev(paired)/math.sqrt(len(paired))))
    snapshot(out/'checkpoints.csv',
             'hand arm train_seed target_steps update environment_steps episodes goals_per_episode'.split(), scores)
    snapshot(out/'methods.csv',
             'hand arm target_steps update environment_steps training_seeds goals_per_episode standard_error'.split(), summary)
    return pending, len(scores)


if __name__ == '__main__':
    root = Path(sys.argv[1]).resolve()
    snapshot(root/'eval'/'grid.csv', ['target_steps','update','environment_steps'],
             [dict(target_steps=t, update=u, environment_steps=u*BATCH) for t,u in GRID.items()])
    pending, completed = scan(root)
    print(f'{completed}/1260 complete, {len(pending)} ready')
    if len(sys.argv) == 3:
        Path(sys.argv[2]).write_text(json.dumps(pending, indent=2))
