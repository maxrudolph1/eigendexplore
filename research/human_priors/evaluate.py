"""Score one recurrent mean actor on 1,024 first full episodes in fixed play."""
import argparse
import json
import os
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('seed', type=int, choices=(303, 404, 505))
    args = p.parse_args()
    run = json.loads((args.checkpoint.parent/'protocol.json').read_text())
    args.hand = run['hand']
    args.n = {'allegro':16, 'wuji':20, 'sharpa':22}[args.hand]
    args.device, args.num_envs, args.cap = 'cuda:0', 1024, 12000
    update = int(args.checkpoint.stem.split('-')[1])
    args.steps = update * 49152
    identity = run['identity']
    assert identity['study']['hand'] == args.hand and identity['num_envs'] == 3072
    assert identity['arm'] == run['arm'] and identity['seed'] == run['seed']
    assert run['updates'] == 40691 and run['schedule_updates'] == 40691
    assert os.environ.get('FIXED_PLAY') == '1' and not os.getenv('PPO_TASK_CONFIG')
    assert not os.getenv('EIGENDEXPLORE_SETTINGS')
    assert bool(os.getenv('ACTION_BENCH_BUNDLE')) == (args.hand == 'allegro')
    import isaacgym
    import torch
    from score import evaluate
    with torch.no_grad():
        result = evaluate(args, torch)
    metrics = result['metrics']
    if metrics['capped_fraction'] or not 0 <= metrics['goals_per_episode'] <= 30:
        raise RuntimeError('Invalid episode accounting')
    row = dict(hand=args.hand, arm=run['arm'], train_seed=run['seed'], eval_seed=args.seed,
               checkpoint=str(args.checkpoint), update=update, environment_steps=args.steps,
               episodes=args.num_envs, goals_per_episode=metrics['goals_per_episode'],
               mean_episode_length=metrics['mean_episode_length'], initial_sha256=result['initial_sha256'],
               deterministic=True, fixed_play=True, action_ema=.1878, success_limit=30)
    print(row, flush=True)
    tmp = args.output.with_suffix('.tmp')
    tmp.write_text(json.dumps(row, allow_nan=False, indent=2)+'\n')
    tmp.replace(args.output)

if __name__ == '__main__':
    main()
