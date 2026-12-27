"""DeXtreme training statistics shared by PPO and distributed DPPO."""
import json

INTERVAL = 983040
TERMS = ("dist_rew", "rot_rew", "action_penalty", "action_delta_penalty",
         "velocity_penalty", "reach_goal_rew", "fall_rew", "timeout_rew")


class Performance:
    """Each window counts every transition and every episode ending in it."""

    def __init__(self, directory, lanes, device, interval=INTERVAL, *, start=0, stop=None):
        import torch
        import torch.distributed as dist

        self.torch = torch
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self.primary = not dist.is_initialized() or dist.get_rank() == 0
        self.stride = lanes * self.world
        if interval <= 0 or interval % self.stride:
            raise ValueError("Logging interval must be divisible by the global environment count")
        self.interval = interval
        self.steps = self.window_start = start
        self.stop = stop
        # Per-lane return, length, goals and each native reward component.
        self.partial = torch.zeros((3 + len(TERMS), lanes), dtype=torch.float64, device=device)
        # Completed episode sums plus count, successes, squared returns, all tick rewards and goals.
        self.stats = self.partial.new_zeros((self.partial.shape[0] + 5, lanes))
        self.path = directory / "performance.jsonl"
        if self.primary:
            self.path.touch(exist_ok=False)

    def add(self, reward, done, extras):
        torch = self.torch
        done = done.bool()
        components = torch.stack([extras["episode_cumulative"][k] for k in TERMS])
        hits = components[TERMS.index("reach_goal_rew")] > 0
        p, s = self.partial, self.stats
        p[0].add_(reward)
        p[1].add_(1)
        p[2].add_(hits)
        p[3:].add_(components)
        s[:-5].add_(p * done)
        s[-5].add_(done)
        s[-4].add_(done & (p[2] > 0))
        s[-3].add_(p[0].square() * done)
        s[-2].add_(reward)
        s[-1].add_(hits)
        p.masked_fill_(done.unsqueeze(0), 0)
        self.steps += self.stride
        if self.steps % self.interval == 0 or self.steps == self.stop:
            sums = s.sum(dim=1)
            if self.world > 1:
                torch.distributed.reduce(sums, dst=0)
            if self.primary:
                row = summarize(sums.tolist(), self.steps, self.steps - self.window_start)
                with self.path.open("a") as f:
                    f.write(json.dumps(row, allow_nan=False) + "\n")
            self.window_start = self.steps
            s.zero_()


def summarize(values, steps, interval):
    returns, lengths, goals = values[:3]
    episodes, successes, squares, reward, hits = values[-5:]

    def mean(total):
        return total / episodes if episodes else None

    se = None
    if episodes > 1:
        se = (max(0, squares - returns**2 / episodes) / (episodes * (episodes - 1))) ** 0.5
    row = dict(environment_steps=steps, episodes=int(episodes),
               mean_step_reward=reward / interval, mean_episodic_return=mean(returns),
               mean_episode_length=mean(lengths), completed_goals=int(goals),
               goals_per_episode=mean(goals), goals_per_1000_steps=1000 * hits / interval,
               success_rate=mean(successes), return_se=se)
    row.update({"episode_cumulative/" + key: mean(value)
                for key, value in zip(TERMS, values[3:-5])})
    return row
