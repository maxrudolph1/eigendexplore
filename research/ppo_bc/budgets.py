"""Nested sample budgets for recurrent BC. Preserve complete reset histories."""

import torch

from student import normalize


def segments(done, samples, seed):
    """Extend shuffled lane prefixes in rounds, preserving all recurrent context."""
    ticks, lanes = done.shape
    block = min(ticks, 512)
    if ticks % block or lanes % 128:
        raise ValueError("Expected whole time blocks and groups of 128 lanes")
    order = torch.randperm(lanes, generator=torch.Generator().manual_seed(seed))
    valid = torch.ones_like(done)
    valid[1:] = ~done[:-1]
    # Within each round visit one group at a time, then each tick and lane.
    shape = (ticks // block, lanes // 128, block, 128)
    labels = valid[:, order].reshape(shape[0], block, shape[1], 128).transpose(1, 2).reshape(-1)
    positions = labels.nonzero().flatten()
    if not 0 < samples <= len(positions):
        raise ValueError("Requested sample count outside available training labels")
    rows = torch.arange(labels.numel()) <= positions[samples - 1]
    def counts(mask):
        return mask.view(shape).sum((0, 2)).flatten()
    lengths = counts(rows)
    context = counts(rows & ~labels)
    start = order * ticks
    result = torch.stack((start, start + lengths, context), 1)[lengths > 0]
    assert int((result[:, 1] - result[:, 0] - result[:, 2]).sum()) == samples
    return result


class BudgetStreams:
    """Assign the next prefix in cyclic order as each recurrent slot frees up."""

    def __init__(self, paths, device, length, samples, batch, seed):
        shards = [torch.load(p, weights_only=True, map_location="cpu", mmap=True) for p in paths]
        done = torch.cat([d["terminated"] | d["timeout"] for d in shards], 1)
        ticks = done.shape[0]
        self.intervals = segments(done, samples, seed)
        start, stop, _ = self.intervals.T
        lengths = stop - start
        offsets = lengths.cumsum(0) - lengths
        indices = torch.arange(int(lengths.sum())) + (start - offsets).repeat_interleave(lengths)
        # Keep only the selected rows on device, with each lane contiguous.
        lane, tick = indices // ticks, indices % ticks
        def gather(key):
            data = torch.cat([d[key] for d in shards], 1)
            return data[tick, lane].to(device)

        self.x, self.y = gather("states"), gather("actions")
        self.labels = ((tick == 0) | ~done[tick - 1, lane]).to(device)
        self.initialize(offsets, lengths, device, length, batch)

    def initialize(self, offsets, lengths, device, length, batch):
        self.starts = offsets.to(device)
        self.ends = (offsets + lengths).to(device)
        self.lanes = batch
        self.offset = torch.arange(length, device=device)[:, None]
        self.episode = torch.arange(batch, device=device) % len(offsets)
        self.next_id = torch.tensor(batch, device=device)
        self.cursor = self.starts[self.episode]
        self.memory = self.x.new_zeros(2, batch, 1024)

    def advance(self, actor, lanes, mean, std):
        ends = self.ends[self.episode]
        t = self.cursor + self.offset
        index = torch.minimum(t, ends - 1)
        valid = (t < ends) & self.labels[index]
        x = normalize(self.x[index], mean, std)
        z, memory = actor.encode(x, self.memory.chunk(2, dim=0))
        reset = self.cursor + len(self.offset) >= ends
        self.memory = torch.cat(memory).detach().masked_fill(reset[None, :, None], 0)
        rank = reset.long().cumsum(0)
        new = (self.next_id + rank - 1) % len(self.starts)
        self.next_id = (self.next_id + rank[-1]) % len(self.starts)
        self.episode = torch.where(reset, new, self.episode)
        self.cursor = torch.where(reset, self.starts[self.episode], self.cursor + len(self.offset))
        return z, self.y[index], valid
