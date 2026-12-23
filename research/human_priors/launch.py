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
p.add_argument('--paired', type=Path, required=True)
p.add_argument('--ema', type=Path)
a = p.parse_args()
if not 0 <= a.seed <= 4294967295 or not 1 <= a.updates <= 20360:
    p.error('Invalid training seed or update budget')
if a.arm in ('DP', 'DT') and a.ema is None:
    p.error('Conditional priors require --ema')
a.paired = a.paired.resolve(strict=True)
if a.ema is not None:
    a.ema = a.ema.resolve(strict=True)
root = a.output.resolve()
plan = json.loads(a.plan.read_text())
assert plan['mode'] == 'train' and plan['num_envs'] == 3072
assert (plan['study']['method'] == 'eigendexplore') == (a.arm == 'EigenDExplore')
repo = Path(__file__).resolve().parents[2]
root.parent.mkdir(parents=True, exist_ok=True)
root.mkdir()
env = dict(os.environ)
for key, value in plan['environment'].items():
    if key != 'CUDA_VISIBLE_DEVICES':
        env[key] = value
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
    value = {'seed': a.seed, '+train.params.config.train_dir': root}.get(key)
    cmd.append(arg if value is None else f'{key}={value}')
cmd.append('++train.params.config.torch_compile=False')
def revision(path):
    if (path/'revision.txt').is_file():
        return (path/'revision.txt').read_text().strip()
    return subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
config = dict(vars(a), command=cmd, repo=revision(repo), dppo=revision(repo/'research/dppo'),
              identity=dict(plan['identity'], seed=a.seed, arm=a.arm), job=env.get('SLURM_JOB_ID'))
if (a.paired.parent/'validation.json').exists():
    report = json.loads((a.paired.parent/'validation.json').read_text())
    config.update(replica_step=report['replica_step'], split=report['config']['manifest_sha256'])
(root/'protocol.json').write_text(json.dumps(config, default=str, indent=2))
os.chdir(root)
os.execve(cmd[0], cmd, env)
