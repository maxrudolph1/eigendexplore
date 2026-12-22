"""Rebuild the six-direction diffusion BC comparison from E016–E018."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parent


def read(path):
    with (ROOT / path).open() as stream:
        return list(csv.DictReader(stream))


scores = {}
for folder in ('.', '../wuji-transfer'):
    totals = {}
    for file in ('per-seed', 'comparison'):
        for r in read(f'{folder}/{file}.csv'):
            method = r.get('method', 'transfer')
            if method == 'teacher':
                continue
            key = (r.get('source', 'allegro'), r.get('target', 'wuji'),
                   int(r['samples']), r['mapping'], float(r['pre_min'] or 0),
                   float(r['fine_max'] or 0), method, int(r.get('target_updates', 20000)))
            if file == 'per-seed':
                seeds = totals.setdefault(key, {})
                assert int(r['seed']) not in seeds
                seeds[int(r['seed'])] = int(r['poses'])
            else:
                assert set(totals[key]) == {303, 404, 505}
                assert sum(totals[key].values()) == int(r['poses']) and key not in scores
                scores[key] = int(r['poses'])

budgets = [25000, 50000, 100000, 500000, 1000000]
pairs = [('wuji', 'allegro'), ('sharpa', 'allegro'), ('allegro', 'wuji'),
         ('sharpa', 'wuji'), ('allegro', 'sharpa'), ('wuji', 'sharpa')]
rows = []
for (s, t, n, mapping, pre, fine, method, updates), poses in scores.items():
    if method != 'transfer':
        continue
    row = dict(source=s, target=t, samples=n, mapping=mapping, pre_min=pre,
               fine_max=fine, poses=poses)
    for control in ('diffusion', 'gaussian'):
        for k in (20, 40):
            row[f'{control}_{k}k'] = scores['', t, n, '', 0, 0, control, k*1000]
    rows.append(row)
assert len(rows) == 600
with (ROOT / 'six-directions.csv').open('w', newline='') as out:
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)

fig, ax = plt.subplots(figsize=(10, 3.5))
grid = []
for s, t in pairs[:4]:
    grid.append([100*(scores[s,t,n,'joint',.25,.25,'transfer',20000] /
                      scores['',t,n,'',0,0,'diffusion',40000]-1) for n in budgets])
ax.imshow(grid, cmap='BrBG', norm=TwoSlopeNorm(0, -100, 160), aspect='auto')
for i, line in enumerate(grid):
    for j, value in enumerate(line):
        ax.text(j, i, f'{value:+.0f}%', ha='center', va='center', weight='bold',
                color='white' if value < -55 or value > 95 else '#172737', fontsize=13)
ax.set_xticks(range(5), ['25k','50k','100k','500k','1M'])
ax.set_yticks(range(4), [f'{s.title()} → {t.title()}' for s,t in pairs[:4]])
ax.tick_params(length=0, pad=8, labelsize=11)
ax.set_xlabel('Target training examples', labelpad=9)
ax.set_title('Change in completed poses vs. 40k target-only diffusion BC', pad=14, weight='bold')
for spine in ax.spines.values():
    spine.set_visible(False)
fig.tight_layout()
fig.savefig(ROOT / 'bc-gains.png', dpi=180)
