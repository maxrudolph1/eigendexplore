"""Compare the saved first PPO update and archived DP factors on CPU."""

import csv
import json
import math
import sys
from pathlib import Path

import torch


def load(folder, name):
    return torch.load(folder / name, weights_only=False, mmap=True, map_location="cpu")


def tensors(tree):
    if torch.is_tensor(tree):
        return [tree]
    if isinstance(tree, dict):
        return [t for key in sorted(tree) for t in tensors(tree[key])]
    if isinstance(tree, (tuple, list)):
        return [t for item in tree for t in tensors(item)]
    return []


def diff(a, b):
    left, right = tensors(a), tensors(b)
    assert left and len(left) == len(right)
    change = 0
    count = 0
    for x, y in zip(left, right):
        assert x.shape == y.shape and x.dtype == y.dtype
        if not torch.equal(x, y):
            delta = (x.double() - y.double()).square().sum().item()
            assert math.isfinite(delta)
            change += delta
        count += x.numel()
    return math.sqrt(change / count)


def compare(ref, other):
    config = json.loads((other / "protocol.json").read_text())
    (horizon,) = [int(k.split("=")[1]) for k in config["command"] if k.startswith("max_iterations=")]
    assert config["arm"] == "DP" and config["seed"] == 101 and config["updates"] == 1
    assert (other / "complete").read_text().strip() == "1"
    init = load(other, "update-0.pth")
    for key in ["model", "assymetric_vf_nets"]:
        assert diff(load(ref, "update-0.pth")[key], init[key]) == 0
    a, b = (load(p, "rollout.pt") for p in [ref, other])
    assert a.keys() == b.keys()
    assert a["actions"].shape == (49152, 16)
    yield "rollout", diff(a, b)
    for k in sorted(a):
        yield k, diff(a[k], b[k])
    x, y = (load(p, "update-1.pth") for p in [ref, other])
    assert y["frame"] == 49152 and y["epoch"] == 1
    assert y["assymetric_vf_optimizer"]["param_groups"][0]["lr"] == 5e-5
    assert math.isclose(y["optimizer"]["param_groups"][0]["lr"], 1e-6 + 9.9e-5 * (1 - 1 / horizon))
    for key in ["model", "optimizer", "assymetric_vf_nets", "assymetric_vf_optimizer"]:
        assert x[key].keys() == y[key].keys()
        yield key, diff(x[key], y[key])
    for k in ["sigma", "mu.weight", "mu.bias"]:
        key = "a2c_network." + k
        yield key, diff(x["model"][key], y["model"][key])
    trainable = [k for k in x["model"] if k.startswith("a2c_network.")]

    def select(state):
        return {k: state["model"][k] for k in trainable}

    yield "actor_parameters", diff(select(x), select(y))
    yield "actor_step_from_init", diff(select(y), select(init))


if __name__ == "__main__":
    torch.set_num_threads(3)
    root = Path(sys.argv[1])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("reference", "comparison", "quantity", "rms_difference"))
    for name in sys.argv[2:]:
        ref = "old-heuristic" if name.endswith("-heuristic") else "first-old"
        for key, delta in compare(root / ref, root / name):
            writer.writerow((ref, name, key, delta))
