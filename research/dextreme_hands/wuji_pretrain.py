"""Build joint-only Wuji recurrent pretraining pairs from measured Allegro states."""

import argparse
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from allegro_to_wuji import Hand, SOURCE, TARGET, solve


def map_lanes(batch):
    src, dst, q, desired, done, angle_penalty = batch
    state = np.empty((*done.shape, 20))
    command = np.empty_like(state)
    gap = np.empty((2, *done.shape, 6))
    for t in range(len(q)):
        # Only use past measurements for the state. Never condition it on a label.
        prior = None if t == 0 else np.where(done[t-1, :, None], np.nan, state[t-1])
        state[t], _, errors = solve(src, dst, q[t], "palm", prior=prior, penalty=18., angle_penalty=angle_penalty, iterations=10)
        gap[0, t] = errors[1]
        # Keep the target on the same IK branch as the measured hand.
        command[t], _, errors = solve(src, dst, desired[t], "palm", prior=state[t], penalty=12., angle_penalty=angle_penalty, iterations=12)
        gap[1, t] = errors[1]
    return state, command, gap


def convert(src, dst, path, checkpoint, workers=1, budget=None, angle_penalty=0.):
    with np.load(path) as data:
        meta = json.loads(str(data["metadata"]))
        q, a, done, limits = (data[k] for k in ("q", "actions", "done", "limits"))
        if data["joint_names"].tolist() != SOURCE:
            raise ValueError("Unexpected source order")
    protocol = meta["ppo_training"]
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    env = ck["env_state"]
    if (checkpoint.name != protocol["teacher"] or ck["frame"] != protocol["frame"]
            or protocol["ranges"] != {k: list(v["range"]) for k, v in env["adr_params"].items()}
            or protocol["action_ema"] != env["act_moving_average"] or protocol["zero_rnn_on_done"]):
        raise ValueError("Data do not match teacher training distribution")
    np.testing.assert_allclose(limits, src.limits, atol=1e-5)
    if q.shape != a.shape or q.shape != (*done.shape, 16) or not np.isfinite(q).all() or not (np.abs(a) <= 1).all():
        raise ValueError("Invalid joint trajectories")
    if budget is not None:
        valid = np.ones_like(done)
        valid[1:] = ~done[:-1]
        if not 0 < budget <= valid.sum():
            raise ValueError("Invalid budget")
        ticks = int(np.searchsorted(valid.sum(1).cumsum(), budget)) + 1
        q, a, done = q[:ticks], a[:ticks], done[:ticks]
        meta["ticks"] = ticks
    desired = limits[0] + (a + 1) * .5 * (limits[1] - limits[0])
    if workers == 1:
        state, command, gap = map_lanes((src, dst, q, desired, done, angle_penalty))
    else:
        # Each worker receives whole time series to keep the causal prior intact.
        chunks = zip(*(np.array_split(v, workers, axis=1) for v in (q, desired, done)))
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            results = pool.map(map_lanes, [(src, dst, *chunk, angle_penalty) for chunk in chunks])
        state, command, gap = [np.concatenate(parts, axis=axis)
                               for parts, axis in zip(zip(*results), (1, 1, 2))]
    lo, hi = dst.limits
    actions = (2 * (command - lo) / (hi - lo) - 1).astype(np.float32)
    states = np.zeros((*done.shape, 58), dtype=np.float32)
    states[..., :20] = 2 * (state - lo) / (hi - lo) - 1
    states[1:, :, -20:] = actions[:-1]
    valid = np.ones_like(done)
    valid[1:] = ~done[:-1]
    if budget is not None:
        extra = int(valid.sum()) - budget
        if extra:
            valid[-1, np.flatnonzero(valid[-1])[-extra:]] = False
        meta["unused_tail_labels"] = extra
    if not np.any(valid[1:]) or not (np.abs(actions) <= 1).all() or not (np.abs(states) <= 1).all():
        raise ValueError("Invalid Wuji pairs")
    tensors = dict(states=states, actions=actions, done=done, valid=valid,
                   action_mask=np.arange(20) < 16, input_mask=np.r_[np.ones(20), np.zeros(18), np.ones(20)].astype(bool))
    meta.update(source_joint_names=SOURCE, joint_names=TARGET, anchor="palm",
                state_fields=["normalized_measured_positions", "unused_18", "previous_normalized_command"],
                angle_prior_mm_per_rad=angle_penalty, state_prior_mm_per_rad=18, command_prior_mm_per_rad=12, usable=int(valid.sum()),
                state_gap_mae_mm=float(gap[0][valid].mean()), command_gap_mae_mm=float(gap[1][valid].mean()),
                largest_state_step_rad=float(np.abs(np.diff(state, axis=0))[valid[1:]].max()))
    print({k: meta[k] for k in ("split", "usable", "state_gap_mae_mm", "command_gap_mae_mm", "largest_state_step_rad")})
    return {k: torch.from_numpy(v) for k, v in tensors.items()}, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("allegro", "wuji", "checkpoint", "source", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--angle-penalty", type=float, default=0.)
    args = parser.parse_args()
    tensors, meta = convert(Hand(args.allegro, True), Hand(args.wuji, False), args.source, args.checkpoint, angle_penalty=args.angle_penalty)
    with args.output.open("xb") as stream:
        torch.save(tensors, stream)
    with args.output.with_suffix(".json").open("x") as stream:
        json.dump(meta, stream, indent=2, allow_nan=False)
