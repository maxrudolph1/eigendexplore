"""Launch an isolated research run from a prepared native DeXtreme plan."""
import argparse
import json
import os
from pathlib import Path
import subprocess

p = argparse.ArgumentParser()
p.add_argument('plan', type=Path)
p.add_argument('output', type=Path)
p.add_argument('arm', choices=['IID', 'EigenDExplore', 'P', 'T', 'DP', 'DT'])
p.add_argument('seed', type=int)
p.add_argument('updates', type=int)
p.add_argument('--schedule-updates', type=int, default=40691,
               help='Linear PPO decay horizon, independent of the stopping update (E021 used 20360)')
p.add_argument('--resume', type=Path)
p.add_argument('--hand', choices=['allegro', 'wuji', 'sharpa'], default='allegro')
p.add_argument('--paired', type=Path, required=True)
p.add_argument('--ema', type=Path)
a = p.parse_args()
if not 0 <= a.seed <= 4294967295 or not 1 <= a.updates <= 40691:
    p.error('Invalid training seed or update budget')
if a.schedule_updates < a.updates:
    p.error('The learning-rate schedule must cover the requested updates')
if a.arm in ('DP', 'DT') and a.ema is None:
    p.error('Conditional priors require --ema')
a.paired = a.paired.resolve(strict=True)
if a.ema is not None:
    a.ema = a.ema.resolve(strict=True)
root = a.output.resolve()
plan = json.loads(a.plan.read_text())
assert plan['mode'] == 'train' and plan['num_envs'] == 3072
method = 'eigendexplore' if a.arm == 'EigenDExplore' else 'joint_absolute'
if plan['study']['method'] != method or plan['checkpoint'] or plan['init_weights']:
    p.error('Expected a fresh training template for ' + method)
identity = dict(plan['identity'], seed=a.seed, arm=a.arm)
overrides = {'seed': a.seed, '+train.params.config.train_dir': root, 'max_iterations': a.schedule_updates}
if a.hand != 'allegro':
    corrected = Path(os.environ['HAND_WORK']).resolve()/'corrected-ppo'
    host = corrected/('host-' + a.hand)
    meta = json.loads((corrected/(a.hand + '-meta.json')).read_text())
    if json.loads((host/'joint_order.json').read_text()) != meta['joints']:
        p.error('Corrected host joint order mismatch')
    identity['study'] = dict(plan['study'], hand=a.hand)
    identity['host_joints'] = meta['joints']
    identity['basis_id'] = None
    if a.arm == 'EigenDExplore':
        identity['basis_id'] = meta['artifact']
        identity['study']['k'] = 9
    overrides['task.env.numActions'] = len(meta['joints'])
    overrides['task.env.asset.assetFileName'] = a.hand + '/hand.urdf'
repo = Path(__file__).resolve().parents[2]
root.parent.mkdir(parents=True, exist_ok=True)

env = dict(os.environ)
env.pop('EIGENDEXPLORE_SETTINGS', None)
for key, value in plan['environment'].items():
    if key != 'CUDA_VISIBLE_DEVICES':
        env[key] = value
if a.hand != 'allegro':
    env['PYTHONPATH'] = str(host)
    for key in ('ACTION_BENCH_BUNDLE', 'ACTION_BENCH_STUDY', 'EIGENDEXPLORE_SETTINGS'):
        env.pop(key, None)
    if a.arm == 'EigenDExplore':
        env['EIGENDEXPLORE_SETTINGS'] = str(corrected/(a.hand + '.json'))
env['PYTHONPATH'] = os.pathsep.join([env['PYTHONPATH'], str(repo), str(repo/'research/dppo'),
                                     str(repo/'packages/eigendexplore/src'), os.environ.get('HOST_COMPAT','')])
env['ACTION_BENCH_RUN_DIR'] = str(root)
env['TORCH_EXTENSIONS_DIR'] = os.environ.get('PRIOR_EXT', str(root/'extensions'))
env['TORCHINDUCTOR_CACHE_DIR'] = str(root/'inductor')
env['TRITON_CACHE_DIR'] = str(root/'triton')
cmd = plan['command'][:2] + ['-m', 'research.human_priors.train']
for arg in plan['command'][4:]:
    key = arg.split('=')[0]
    arg = arg.replace(f"-s{plan['seed']}", f"-s{a.seed}")
    if key in ('experiment', '+full_experiment_name'):
        arg = arg.replace('allegro-', a.hand + '-')
    value = overrides.get(key)
    cmd.append(arg if value is None else f'{key}={value}')
if a.hand != 'allegro':
    cmd.extend(['task.env.startObjectPoseDY=-0.085', 'task.env.startObjectPoseDZ=0.068'])
if not any(arg.startswith('max_iterations=') for arg in cmd):
    cmd.append(f'max_iterations={a.schedule_updates}')
if a.resume:
    a.resume = a.resume.resolve(strict=True)
    cmd.extend([f'checkpoint={a.resume}', 'task.task.adr.adr_load_from_checkpoint=True'])
cmd.append('++train.params.config.torch_compile=False')
def revision(path):
    if (path/'revision.txt').is_file():
        return (path/'revision.txt').read_text().strip()
    return subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
config = dict(vars(a), command=cmd, repo=revision(repo), dppo=revision(repo/'research/dppo'),
              identity=identity, job=env.get('SLURM_JOB_ID'))
if (a.paired.parent/'validation.json').exists():
    report = json.loads((a.paired.parent/'validation.json').read_text())
    config.update(replica_step=report['replica_step'], split=report['config']['manifest_sha256'])
if a.resume:
    old = json.loads((a.resume.parent/'protocol.json').read_text())
    if old['identity'] != identity or any(config.get(k) != old.get(k) for k in ('split', 'replica_step')):
        p.error('Resume requires matching hand, host, prior, method, seed and geometry')
    start = int(a.resume.stem.split('-')[-1])
    if a.resume.name != f'update-{start}.pth' or not 0 < start <= old['updates'] or start >= a.updates:
        p.error('Expected an earlier research checkpoint')
    config['start_update'] = start
root.mkdir()
(root/'protocol.json').write_text(json.dumps(config, default=str, indent=2))
print(f'PPO stopping update {a.updates}, linear decay horizon {a.schedule_updates}', flush=True)
os.chdir(root)
os.execve(cmd[0], cmd, env)
