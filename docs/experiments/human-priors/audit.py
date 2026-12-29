"""Read-only E021/E022 audit. Use the DeXtreme Python on trusted local archives."""
import csv
from itertools import islice
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys
from types import SimpleNamespace
import zipfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ARMS = ('IID', 'EigenDExplore', 'P', 'DP')
SEEDS = range(101, 106)
BATCH = 3072 * 16


def scores(run, stop):
    with (run/'performance.jsonl').open() as f:
        rows = list(map(json.loads, islice(f, stop // 20)))
    assert [r['environment_steps'] for r in rows] == list(range(20*BATCH, (stop+1)*BATCH, 20*BATCH))
    for r in rows:
        assert r['episodes'] > 0
        assert math.isclose(r['goals_per_episode'], r['episode_cumulative/reach_goal_rew']/250)
    for i in range(0, len(rows), 10):
        part = rows[i:i+10]
        count = sum(r['episodes'] for r in part)
        yield (i+10)*20, count, sum(r['goals_per_episode']*r['episodes'] for r in part)/count


def training(old, new):
    with (HERE/'training.csv').open() as f:
        saved = {(r['arm'], int(r['seed']), int(r['update'])): r for r in csv.DictReader(f)}
    assert len(saved) == 1500
    for arm in (*ARMS, 'T', 'DT'):
        for seed in SEEDS:
            run = old/'core'/str(seed)/arm
            assert int((run/'complete').read_text()) == 10000
            assert all(zipfile.is_zipfile(run/f'update-{i}.pth') for i in range(0, 10001, 1000))
            for i, episodes, value in scores(run, 10000):
                row = saved[arm, seed, i]
                assert episodes == int(row['episodes'])
                assert math.isclose(value, float(row['poses_per_episode']), abs_tol=1e-12, rel_tol=0)
        pilot, core = old/'pilot'/arm, old/'core/101'/arm
        assert config(pilot, 20360) == config(core, 20360)
        if arm == 'DP':
            for r in (pilot, core):
                with (r/'progress.jsonl').open() as f:
                    print('Seed 101 first rollout clipping', r.parent.name, json.loads(next(f))['clipping'])
        print('Seed 101 at update 2000, pilot/core', arm,
              *(round(list(scores(r, 2000))[-1][2], 6) for r in (pilot, core)))

    final = []
    for root in (old, new):
        values = {a: [list(scores(root/'core'/str(s)/a, 10000))[-1][2] for s in SEEDS] for a in ARMS}
        final.append(values['DP'])
        for a in ARMS:
            print(a, round(mean(values[a]), 4), [round(x, 4) for x in values[a]])
    diff = [y-x for x, y in zip(*final)]
    half = 2.776445105 * stdev(diff) / math.sqrt(len(diff))
    print('DP change and paired 95% t interval', mean(diff), mean(diff)-half, mean(diff)+half)


def config(run, horizon):
    p = json.loads((run/'protocol.json').read_text())
    assert not p.get('resume') and p['replica_step'] == 88000
    pilot = run.parent.name == 'pilot'
    assert p['arm'] == run.name and p['seed'] == (101 if pilot else int(run.parent.name))
    stop = 10000 if horizon == 20360 else 40691
    assert p['updates'] == (2000 if pilot else stop)
    assert p['identity']['study']['hand'] == 'allegro' and p['identity']['num_envs'] == 3072
    assert [x for x in p['command'] if x.startswith('max_iterations=')] == [f'max_iterations={horizon}']
    cfg, = (run/'runs').glob('*/config.yaml')
    lines = cfg.read_text().splitlines()
    assert f'max_iterations: {horizon}' in lines
    return (p['identity'], p['split'], p['dppo'], p['plan'],
            [x for x in p['command'] if not x.startswith(('max_iterations=', '+train.params.config.train_dir='))],
            [x for x in lines if not x.strip().startswith(('train_dir:', 'max_iterations:'))])


def checkpoint(run, n):
    state = torch.load(run/f'update-{n}.pth', weights_only=False, mmap=True, map_location='cpu')
    assert state['epoch'] == n and state['frame'] == n*BATCH
    return state


def compare_initial(left, right):
    a, b = checkpoint(left, 0), checkpoint(right, 0)
    for k in ('env_state', 'optimizer', 'assymetric_vf_optimizer'):
        assert a[k] == b[k], (left, k)
    for k in ('model', 'assymetric_vf_nets'):
        assert a[k].keys() == b[k].keys()
        for name, x in a[k].items():
            y = b[k][name]
            if name == 'a2c_network.eigendexplore.log_scale':
                print(left.parent.name, 'Eigen log-scale max difference', (x-y).abs().max().item())
                torch.testing.assert_close(x, y, atol=1e-7, rtol=0)
            else:
                assert torch.equal(x, y), (left, right, k, name)


def checkpoints(old, new):
    for arm in (*ARMS, 'T', 'DT'):
        compare_initial(old/'pilot'/arm, old/'core/101'/arm)
    for a in ARMS:
        for s in SEEDS:
            x, y = [root/'core'/str(s)/a for root in (old, new)]
            assert config(x, 20360) == config(y, 40691)
            assert (x/'coordinates.npz').read_bytes() == (y/'coordinates.npz').read_bytes()
            compare_initial(x, y)
            changed = []
            for run, horizon in [(x, 20360), (y, 40691)]:
                c = checkpoint(run, 10000)
                lr = 1e-6 + (1e-4-1e-6)*((horizon-10000)/horizon)
                assert c['optimizer']['param_groups'][0]['lr'] == lr
                assert c['assymetric_vf_optimizer']['param_groups'][0]['lr'] == 5e-5
                params = c['env_state']['adr_params']
                changed.append(sum(list(v['range']) != list(v['init_range']) for v in params.values()))
            print(a, s, 'ADR ranges changed at update 10000', changed)


@torch.no_grad()
def replay(old, study):
    # Both archived predictors import the same diffusion_bc.policy and DPPO modules.
    new = study/'allegro'
    for name in ('fit.json', 'validation.json', 'ema.pt', 'paired.npz'):
        assert (old/name).read_bytes() == (new/name).read_bytes(), name
    for p in [Path('diffusion_bc/policy.py'), *(f.relative_to(old/'source/research')
              for f in (old/'source/research/dppo/model').rglob('*.py'))]:
        assert (old/'source/research'/p).read_bytes() == (study/'code/research'/p).read_bytes(), p
    sys.path[:0] = [str(old), str(study/'code'), str(study/'code/research/dppo')]
    from source.research.human_priors import predict as first, noise as original
    from research.human_priors import predict as second, noise as current
    assert Path(second.__file__).resolve() == study/'code/research/human_priors/predict.py'
    data = np.load(old/'paired.npz')
    best = torch.load(old/'replica/best.pt', map_location='cpu', weights_only=False)
    assert best['step'] == 88000
    np.testing.assert_array_equal(best['joint_names'], data['names'])
    np.testing.assert_array_equal(best['joint_limits'], data['limits'])
    torch.testing.assert_close(best['ema'], torch.load(old/'ema.pt', weights_only=True), atol=0, rtol=0)

    coords = np.load(old/'core/101/DP/coordinates.npz')
    order = torch.tensor(coords['order'])
    lo, hi = torch.tensor(data['limits']).T
    bundle = SimpleNamespace(layout_from_host=order, host_from_layout=order.argsort(),
                             coordinate_signs=torch.tensor(coords['signs']),
                             midpoint=(lo+hi)/2, half_range=(hi-lo)/2)
    # Feed the same observations, staggered physical resets and independent draw streams.
    def history(module, root):
        env = SimpleNamespace(dof_pos=torch.zeros(8, 16), num_envs=8,
                              hand_state_reset_fn=lambda ids: None,
                              hand_dof_lower_limits=torch.tensor(coords['lower']),
                              hand_dof_upper_limits=torch.tensor(coords['upper']))
        cfg = dict(updates=10000, arm='DP', ema=root/'ema.pt')
        return env, module.History(env, bundle, cfg, data, torch.Generator().manual_seed(20101))

    runs = [history(first, old), history(second, new)]
    rng = [torch.Generator().manual_seed(10101) for _ in runs]
    inputs = torch.Generator().manual_seed(101)
    for tick in range(16):
        obs = torch.rand(8, 50, generator=inputs)*2-1
        mu = torch.randn(8, 16, generator=inputs)
        sigma = torch.rand(8, 16, generator=inputs)+.25
        outputs = []
        for (env, h), module, gen in zip(runs, (original, current), rng):
            if tick in (3, 9):
                env.hand_state_reset_fn(torch.tensor([0, 2, tick % 8]))
            raw = h.step(obs)
            g = module.Gaussian(mu, sigma, raw)
            action = g.sample(gen)
            other = module.Gaussian(mu+.1, sigma*.9, raw)
            outputs.append((h.poses, raw, g.cov, action, g.log_prob(action), g.entropy(), g.kl(other)))
        torch.testing.assert_close(*outputs, rtol=0, atol=0)
    print('Exact CPU match on 16 control ticks, 8 lanes')

    histories = np.load(old/'validation.npz')['history']
    h = torch.tensor(histories[np.linspace(0, len(histories)-1, 1024, dtype=int)])
    model = runs[0][1].model
    population = torch.tensor(data['mean'])
    fractions('Held-out human', first.predict, model, population, h)
    # The fixed-play scorer saved the first observation before the policy acted.
    obs = torch.tensor(np.load(study/'eval/allegro/101/DP/0/303.initial.npy'))
    history = runs[0][1]
    radians = history.lower + .5*(obs[:, :16]+1)*history.span
    q = (radians[:, order]*bundle.coordinate_signs - bundle.midpoint)/bundle.half_range
    fractions('Initial play', first.predict, model, population, q[:, None].expand(-1, 4, -1))


def fractions(label, predict, model, population, h):
    gen = torch.Generator().manual_seed(42)
    y = torch.cat([predict(model, x, gen) for x in h.split(32)])
    offset = y - population
    axis = torch.nn.functional.normalize(h[:, -1] - population)
    energy = offset.square().sum((1, 2))
    assert (energy >= 1e-12).all()
    shared = 4*offset.mean(1).square().sum(1)/energy
    projected = (offset @ axis[:, :, None]).square().sum((1, 2))/energy
    print(label, 'mean shared and projected fractions', shared.mean().item(), projected.mean().item())


if __name__ == '__main__':
    torch.set_num_threads(1)
    old, study = (Path(p).resolve() for p in sys.argv[1:])
    training(old, study/'allegro')
    replay(old, study)
    checkpoints(old, study/'allegro')
