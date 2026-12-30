"""Find where two fresh native same-seed DP rollouts separate, before any PPO step."""

import csv
import sys
from pathlib import Path

import torch
from compare_updates import diff, load


def updates(reset):
    # Reconstruct History.step's variable batch of refreshed forecasts.
    age = torch.zeros_like(reset[0], dtype=torch.long)
    for mask in reset:
        selected = mask | (age == 0)
        yield selected
        age.masked_fill_(mask, 0).add_(1).remainder_(5)


def compare(root):
    tapes, traces = [], []
    for name in ("first-old", "repeat-old"):
        tapes.append(load(root / name, "inputs.pt"))
        traces.append(
            {
                k: v.reshape(3072, 16, -1).transpose(0, 1)
                for k, v in load(root / name, "rollout.pt").items()
            }
        )
    for j, (u, v) in enumerate(zip(*[updates(t["reset"]) for t in tapes])):
        a, b = traces
        obs = [t["start"] if j == 0 else t["steps"][j - 1][0] for t in tapes]
        resets = [t["reset"][j] for t in tapes]
        # A single different refresh can shift the row assigned to other lanes.
        shifted = (u & v) & (u.cumsum(0) != v.cumsum(0))

        yield {
            "tick": j + 1,
            "obs_rms": diff(obs[0]["obs"], obs[1]["obs"]),
            "critic_input_rms": diff(obs[0]["states"], obs[1]["states"]),
            "reset_disagreements": int((resets[0] ^ resets[1]).sum()),
            "refresh_first": int(u.sum()),
            "refresh_second": int(v.sum()),
            "refresh_disagreements": int((u ^ v).sum()),
            "shifted_refresh_rows": int(shifted.sum()),
            "factor_rms": diff(a["eigen_sigmas"][j], b["eigen_sigmas"][j]),
            "mean_rms": diff(a["mus"][j], b["mus"][j]),
            "action_rms": diff(a["actions"][j], b["actions"][j]),
            "clipped_rms": diff(a["actions"][j].clamp(-1, 1), b["actions"][j].clamp(-1, 1)),
        }


if __name__ == "__main__":
    torch.set_num_threads(2)
    rows = list(compare(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout, rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
