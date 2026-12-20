# Cross-hand DPPO handoff

**December 20, 2026 at 13:11 CST · main at `ec3747c`**
The immediate task is to monitor the existing 45 policies, verify online logging for the first newly dispatched job, and finish the rollout comparison. The [BC sweep](../cross-hand/README.md) is complete. Do not submit the full RL array again.

## Live snapshot

| State | Count | Evidence |
|---|---:|---|
| Full rollouts complete | 7 | [Seed totals](rollouts.csv), including three random controls, two target-only controls and two transfers |
| Training | 2 | Array 157665 task 5, Sharpa target20 at update 4,500. Task 6, Allegro target40 at 5,060 |
| Pending | 36 | Array 157665 tasks 7–8, 10–18 and 20–44 waiting for priority |

Tasks 2, 9 and 19 finished separately on interactive GPUs. The array throttle is 13. Respect the user's 16-job limit across allocations, including unrelated jobs. Check live counts before changing scheduling. The user wants W&B tracking, full rollout evaluations and research logbook updates.

**Check the reporting session first.** The tmux refresh loop and two live W&B publishers ran on an interactive node whose allocation had about 3 hours 36 minutes left at the snapshot. If the session disappears, Slurm jobs continue independently. Refresh the report manually or restart the loop once on an available allocation. The loop does not retry training.

## Inspect without changing jobs

Start in the checkout. Read `AGENTS.local.md` under “Recurrent cross-hand DPPO, December 19” for the private study root, tmux host and SDK details. Set `RUN_ROOT` to that directory. Simulator jobs use the frozen `code/research` tree there. Production used DPPO `fb6c91f`. The checkout has a pre-existing submodule mismatch. Preserve it and unrelated local work.

```bash
REPO=$(git rev-parse --show-toplevel)
git status -sb
git -C research/dppo status -sb
squeue -rh -j 157665 -o '%i %T %M %L %R'
cd "$RUN_ROOT"
source ./env.sh
tail -4 refresh.log
find runs -name complete | wc -l
grep -lE 'Traceback|CANCELLED|out of memory' rl-157665_*.log local-*.log || true
```

On the original host, inspect `tmux -S "$PWD/session" ls`. If the refresh process is gone, `python3 code/research/ppo_bc/cross_rl_report.py .` regenerates `rl-results.csv`. Avoid concurrent report writers because they share a temporary filename.

Use `plan.txt` to map each task ID to its output directory and starting checkpoint. Run these commands from the study root.

```bash
id=6
run=$(awk -v id="$id" '$1 == id {print $2}' plan.txt)
tail -2 "$run/metrics.jsonl"
tail -8 "rl-157665_$id.log"
ls -la "$run"
```

Use the JSON update counter, not simulator diagnostic ticks, to measure training progress. Each policy gets 6,144 updates, 100,663,296 RL steps and 64 calibration ticks. The trainer saves its latest checkpoint periodically. Check the final update before scoring. A job is complete only after three uncensored 1,024-lane evaluations at seeds 303, 404 and 505 and a `complete` marker. There is no automatic training resume. If a task fails, check for an active process, preserve the partial run and diagnose the log. A completed training checkpoint with missing scores only needs the missing evaluations. Follow the [launcher's scoring commands](../../../research/ppo_bc/cross_rl.slurm). The trainer requires a fresh output directory.

## W&B

The [cross-rl-20261219 group](https://wandb.ai/maxrudolph/dppo/groups/cross-rl-20261219) contains the seven backfilled histories and both live streams. Tasks 5 and 6 use separate publishers. Pending tasks load the updated trainer and final scorer through `env.sh`. The native path passed an offline SDK test. Verify the first new run's `wandb-url.txt`, advancing `train/*` metrics and eventual `eval/poses` online. The SDK summary can lag the history.

From the study root, `track-env/bin/python history.py` checks remote rows for runs with URLs. Check for missing URLs separately. If a writer has stopped, replay the local history with `bash publish.sh "$run"` after checking that no other writer is active. Stable IDs allow continuation. See [A070](../../agent_logbook.md#a070) for the verification record.

## Interpretation and final deliverables

The primary question is whether retargeted data helps RL **without expert actions from the target hand**. Compare `full` and `high` with `random` for each target. Both direct arms use 10M source labels and 20k BC updates. The former trains on all four steps, the latter only indices 1–3. The latter leaves index 0 untrained before RL. All four steps train during DPPO. Both mappings fit fingertips and the joint variant adds an angle penalty.

Keep `adapt` separate. It adds 20k cleanest-step BC updates on 100k native samples before RL. Compare with `target20` for equal target updates and `target40` for equal total BC updates. Compare the same initialization before and after RL where the BC score exists. The [interim plot](paired.png) covers just three pairs. All declined, including Allegro → Wuji from 6,486 to 1,017 poses. The only direct result so far was Wuji → Allegro with joint matching and full-range pretraining, one pose versus four for random. A single training seed, shared controls and the weak Sharpa teacher limit inference.

After all 45 finish, verify the refresh loop has exited, then run the final audit from the study root.

```bash
python3 code/research/ppo_bc/cross_rl_report.py . --final
wc -l rl-results.csv
```

Expect 46 lines including the header and 138,240 full episodes. Keep the seven-run snapshot intact. Add a separately named final CSV and a plot covering all directions and controls. [plot.py](plot.py) only reproduces the three interim pairs. Append a dated update to [E019](../../experiment_logbook.md#e019), document checks in the [agent logbook](../../agent_logbook.md), and report the direct and adapted comparisons separately. Keep raw runs, credentials and machine-specific paths outside git.
