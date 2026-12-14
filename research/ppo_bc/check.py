"""Check deferred resets, plan boundaries and DPPO suffix initialization."""

import tempfile
from pathlib import Path

import torch
from student import Student, diffusion, restore
from train import Windows

torch.set_num_threads(1)
with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp) / "fake.pt"
    done = torch.zeros(9, 2, dtype=torch.bool)
    done[2, 0] = True
    done[5, 1] = True
    x = torch.arange(18).view(9, 2, 1).float()
    torch.save({"states": x, "actions": x, "terminated": done, "timeout": done & False}, p)
    windows = Windows([p], 4, 2, "cpu")
    assert windows.indices.tolist() == [0, 1, 2, 3, 5, 7, 8, 9, 10, 12, 14, 15]
    a, b = windows.sample(2048)
    assert (a[:, -1] == b[:, 0]).all()
    assert (b[:, 1] - b[:, 0] == 2).all()
    assert (a[b[:, 0, 0] == 8] == 8).all()

for n, h, p in [(1, 1, 1), (4, 4, 2), (8, 4, 4)]:
    cfg = {"width": 50, "objective": "x0", "history": h, "plan": p, "denoise": n}
    model = diffusion(cfg, "cpu")
    cond = {"state": torch.randn(16, h, 50)}
    actions = torch.randn(16, p, 16)
    model.loss(actions, cond).backward()
    ck = {
        "config": cfg,
        "actor": model.network.state_dict(),
        "mean": torch.zeros(50),
        "std": torch.ones(50),
    }
    obs = {"policy": torch.randn(16, 50), "critic": torch.randn(16, 80)}
    student = Student(ck, obs, "cpu", p)
    student.observe(obs)
    assert student(obs).shape == (16, p, 16)
    with torch.no_grad():
        rl = restore(ck, obs, "cpu", 1)
        torch.manual_seed(5)
        a = rl(cond, deterministic=True).trajectories
        torch.manual_seed(5)
        b = student.model(cond, deterministic=True).trajectories
        torch.testing.assert_close(a, b)
        t = torch.zeros(16, dtype=torch.long)
        base = model.p_mean_var(actions, t, cond)[0]
        torch.testing.assert_close(base, rl.p_mean_var(actions, t, cond)[0])
print("Window and suffix checks passed")
