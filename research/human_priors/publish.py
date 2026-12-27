"""Follow immutable JSONL histories without injecting a client into PPO."""
import fcntl
import json
import os
from pathlib import Path
import time
import traceback

import wandb


def rows(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if line.endswith('\n'):
                    yield json.loads(line)


def history(folder):
    if folder.name == 'replica':
        for row in rows(folder/'metrics.jsonl'):
            data = {'bc/'+k: v for k, v in row.items() if isinstance(v, (float, int))}
            data.update({'validation/'+k: v for k, v in row['state'].items()})
            yield row['step'], data
        return
    perf = {r['environment_steps']: r for r in rows(folder/'performance.jsonl')}
    for row in rows(folder/'progress.jsonl'):
        n = row['update']
        frames = n*49152
        if n >= 20 and frames not in perf:
            break
        data = {'environment_steps': frames, 'gpu_hours': row['seconds']/3600}
        data.update({'train/'+k: v for k, v in perf.get(frames, {}).items() if k != 'environment_steps'})
        data.update({'ppo/'+k: v for k, v in row.items() if k != 'update'})
        yield n, data


def open_run(root, folder, stage):
    valid = json.loads((root/'validation.json').read_text())
    if stage == 'replica':
        name = 'pose-only-unet-s42'
        cfg = dict(valid['config'], selected_update=valid['replica_step'], updates=100000)
    else:
        p = json.loads((folder/'protocol.json').read_text())
        name = f"{stage}-{p['arm']}-s{p['seed']}"
        cfg = {k: p[k] for k in ('arm','seed','updates','repo','dppo','job','replica_step','split')}
        cfg.update(num_envs=3072, horizon=16, schedule_updates=p['schedule_updates'], hand=p['hand'],
                   host_commit=p['identity']['host_commit'], basis_id=p['identity']['basis_id'])
    run = wandb.init(entity=os.environ['WANDB_ENTITY'], project=os.environ['WANDB_PROJECT'],
                     id=root.name+'-'+name, name=name, group=root.name+'-'+stage,
                     job_type=stage, config=cfg, mode='online', resume='allow', reinit='create_new',
                     settings=wandb.Settings(disable_git=True, save_code=False, console='off',
                                             x_disable_stats=True, init_timeout=90))
    run.define_metric('update')
    for namespace in ('bc','validation') if stage == 'replica' else ('ppo','train'):
        run.define_metric(namespace+'/*', step_metric='update')
    (folder/'wandb-url.txt').write_text(run.url+'\n')
    print(name, run.url, 'resume', run.step, flush=True)
    return run, cfg['updates']


def follow(root):
    active = {}
    include_replica = (root/'replica/metrics.jsonl').is_file()
    while True:
        finished = 0
        for stage in ('core','pilot','replica','smoke'):
            if stage == 'replica' and not include_replica:
                continue
            folders = [root/stage] if stage == 'replica' else sorted(
                p.parent for p in (root/stage).rglob('protocol.json'))
            for folder in folders:
                marker = folder/'wandb-finished'
                if marker.exists():
                    finished += 1
                    continue
                try:
                    if folder not in active:
                        active[folder] = open_run(root, folder, stage)
                    run, target = active[folder]
                    last = 0
                    for last, data in history(folder):
                        if last >= run.step:
                            run.log(dict(data, update=last), step=last)
                    if last == target and (stage == 'replica' or (folder/'complete').exists()):
                        run.finish()
                        marker.write_text(str(last)+'\n')
                        del active[folder]
                        finished += 1
                except Exception:
                    traceback.print_exc()
        print(time.ctime(), finished, 'finished', len(active), 'live', flush=True)
        if finished == 42 + int(include_replica):
            return
        time.sleep(30)


if __name__ == '__main__':
    root = Path(os.environ['STUDY']).resolve()
    with (root/'publisher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        follow(root)
