"""Exercise staggered physical resets on CPU with a live run's coordinate export."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from .predict import History


def check(root, coordinates, ema):
    limits = np.load(coordinates)
    order = torch.tensor(limits['order'])
    lo, hi = torch.tensor(np.load(root/'paired.npz')['limits']).T
    bundle = SimpleNamespace(layout_from_host=order, host_from_layout=order.argsort(),
                             coordinate_signs=torch.tensor(limits['signs']),
                             midpoint=(lo+hi)/2, half_range=(hi-lo)/2)

    def run(arm):
        env = SimpleNamespace(dof_pos=torch.zeros(3, len(order)), num_envs=3,
                              hand_state_reset_fn=lambda ids: None,
                              hand_dof_lower_limits=torch.tensor(limits['lower']),
                              hand_dof_upper_limits=torch.tensor(limits['upper']))
        history = History(env, bundle, dict(arm=arm, updates=2, ema=ema),
                          np.load(root/'paired.npz'), torch.Generator().manual_seed(42))
        obs = torch.zeros(3, 50)
        first = history.step(obs).clone()
        obs.add_(.1)
        assert torch.equal(first, history.step(obs))
        env.hand_state_reset_fn(torch.tensor([1]))
        current = history.step(obs).clone()
        assert torch.equal(first[[0, 2]], current[[0, 2]])
        assert not torch.equal(first[1], current[1])
        assert history.age.tolist() == [3, 1, 3]
        for _ in range(3):
            history.step(obs)
        assert history.age.tolist() == [1, 4, 1]
        return first

    dp, dt = run('DP'), run('DT')
    assert not torch.equal(dp, dt)
    torch.testing.assert_close((dp-dt)[:, :, :1].expand_as(dt), dp-dt)


if __name__ == '__main__':
    check(*map(Path, sys.argv[1:]))
