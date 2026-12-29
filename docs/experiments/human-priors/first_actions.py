"""Compare frozen Allegro actor means at identical initial observations on CPU."""
import argparse
import contextlib
import io
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch


def checkpoint(run, update):
    ck = torch.load(run / f"update-{update}.pth", weights_only=False,
                    map_location="cpu", mmap=True)
    assert ck["epoch"] == update and ck["frame"] == update * 49152
    return ck


def first_action(ck, obs):
    import score
    args = SimpleNamespace(device="cpu", n=16, num_envs=len(obs))
    with contextlib.redirect_stdout(io.StringIO()):
        policy = score.ppo_actor(args, ck, obs.shape[1])
        value = policy({"policy": obs})[:, 0]
    assert value.shape == (3072, 16) and torch.isfinite(value).all()
    return value


def compare(old, study, obs):
    def distance(a, b):
        return (a - b).square().mean().sqrt().item()

    print("arm,update,pilot_vs_original,original_vs_current,pilot_vs_current")
    for arm in ("DP", "IID", "P", "EigenDExplore"):
        paths = (old / "pilot" / arm, old / "core/101" / arm,
                 study / "allegro/core/101" / arm)
        for update in (0, 1000, 2000):
            pilot, original, current = (first_action(checkpoint(p, update), obs) for p in paths)
            if update == 0:
                assert torch.equal(original, pilot) and torch.equal(original, current)
            print(arm, update, distance(pilot, original), distance(original, current),
                  distance(pilot, current), sep=",", flush=True)


def directions(old, obs):
    """Reproduce the population-centered factor at a reset with a repeated pose."""
    from research.human_priors.noise import normalized
    from research.human_priors.predict import load_ema, predict

    fit = np.load(old / "paired.npz")
    coords = np.load(old / "core/101/DP/coordinates.npz")
    signs, order = (torch.tensor(coords[k]) for k in ("signs", "order"))
    lower, upper = (torch.tensor(coords[k]) for k in ("lower", "upper"))
    angles = lower + 0.5 * (obs[:, :16] + 1) * (upper - lower)
    lo, hi = torch.tensor(fit["limits"]).T
    q = (angles[:, order] * signs - (hi + lo) / 2) / ((hi - lo) / 2)
    model = load_ema(old / "ema.pt", "cpu", 16)
    rng = torch.Generator().manual_seed(42)
    forecasts = torch.cat([predict(model, x[:, None].expand(-1, 4, -1), rng) for x in q.split(32)])
    raw = ((forecasts - torch.tensor(fit["mean"])) * signs)[:, :, order.argsort()].transpose(1, 2)
    matrix, fallback = normalized(raw)
    assert not fallback.any()
    return matrix / math.sqrt(2)


def distribution(ck, obs):
    """Get the unclipped means and the independent scales for Diffusion Posture."""
    from rl_games.algos_torch.model_builder import ModelBuilder
    import yaml

    config = Path("isaacgymenvs/cfg/train/AllegroHandDextremeADRPPO.yaml")
    params = yaml.safe_load(config.read_text())["params"]
    with contextlib.redirect_stdout(io.StringIO()):
        model = ModelBuilder().load(params).build(dict(input_shape=(50,), actions_num=16,
            num_seqs=len(obs), value_size=1, normalize_input=True, normalize_value=True))
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    mu, log_sigma, _, _ = model.a2c_network(dict(obs=model.norm_obs(obs),
        rnn_states=tuple(model.get_default_rnn_state()), seq_length=1))
    torch.testing.assert_close(mu.clamp(-1, 1), first_action(ck, obs), atol=0, rtol=0)
    return mu, log_sigma.exp() / math.sqrt(2)


def swap(old, study, obs):
    """Measure how swapping joint noise scales changes sensitivity to diffusion draws."""
    factor = directions(old, obs)
    rng = torch.Generator().manual_seed(43)
    eps = torch.randn(len(obs), 16, 64, generator=rng)
    z1, z2 = (factor @ torch.randn(len(obs), 4, 64, generator=rng) for _ in range(2))
    raw = (z1 - z2).square().mean().sqrt().item()

    def sensitivity(mu, sigma):
        joint = mu[:, :, None] + sigma[:, :, None] * eps
        delta = (joint + z1).clamp(-1, 1) - (joint + z2).clamp(-1, 1)
        return delta.square().mean().sqrt().item()

    print("seed,update,actor,scales,raw_rms,clipped_rms")
    for seed in range(101, 106):
        for update in (0, 4000, 10000, 20000):
            policies = {}
            for name, root in (("E021", old), ("E022", study / "allegro")):
                if name == "E021" and update > 10000:
                    continue
                ck = checkpoint(root / "core" / str(seed) / "DP", update)
                policies[name] = distribution(ck, obs)
            for actor, (mu, _) in policies.items():
                for scales, (_, sigma) in policies.items():
                    print(seed, update, actor, scales, raw, sensitivity(mu, sigma), sep=",", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("--swap", action="store_true", help="Swap the learned joint noise scales")
    opts = parser.parse_args()
    code = opts.study.resolve() / "code"
    sys.path[:0] = [str(code / "research/dextreme_hands"), str(code), str(code / "research/dppo")]
    folder = opts.study / "eval/allegro/101/DP/0"
    batches = [np.load(folder / f"{seed}.initial.npy") for seed in (303, 404, 505)]
    obs = torch.from_numpy(np.concatenate(batches))
    assert obs.shape == (3072, 50) and torch.isfinite(obs).all()
    torch.set_num_threads(2 if opts.swap else 1)
    with torch.no_grad():
        (swap if opts.swap else compare)(opts.old.resolve(), opts.study.resolve(), obs)
