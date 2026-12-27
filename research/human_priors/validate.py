"""Select the retrained EMA and evaluate both reference poses with shared draws."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .noise import check, factor, normalized
from .predict import load_ema, predict


@torch.no_grad()
def validate(root):
    check()
    fit = json.loads((root/'fit.json').read_text())
    rows = [json.loads(line) for line in (root/'replica/metrics.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows] == list(range(1000, 100001, 1000))
    best = torch.load(root/'replica/best.pt', map_location='cpu', weights_only=False)
    c = best['config']
    assert c['manifest_sha256'] == fit['manifest_sha256']
    assert (c['architecture'], c['history'], c['previous'], c['horizon'], c['denoise'],
            c['hz'], c['stride'], c['seed']) == ('unet', 4, 0, 8, 20, 6, 1, 42)
    assert best['step'] == min(rows, key=lambda r: r['state_previous']['mae_rad'])['step']
    paired = np.load(root/'paired.npz')
    np.testing.assert_array_equal(paired['names'], best['joint_names'])
    np.testing.assert_array_equal(paired['limits'], best['joint_limits'])
    torch.save(best['ema'], root/'ema.pt')
    model = load_ema(root/'ema.pt', 'cuda', len(paired['names']))
    rng = torch.Generator(device='cuda').manual_seed(42)
    val = np.load(root/'validation.npz')
    h = torch.as_tensor(val['history'], device='cuda')
    v = torch.as_tensor(val['displacement'], device='cuda')
    y = torch.cat([predict(model, batch, rng) for batch in h.split(512)])
    assert torch.isfinite(y).all()
    keep = v.norm(dim=-1) >= 1e-6
    unit = torch.nn.functional.normalize(v, dim=-1)
    mean = torch.as_tensor(paired['mean'], device='cuda').expand_as(v)
    report = dict(replica_step=best['step'], config=c, excluded=int((~keep).sum()),
                  saturation=float((y.abs() == 1).float().mean()), count=len(h))
    for arm, ref in [('DP', mean), ('DT', h[:, -1])]:
        raw = factor(y, ref)
        L, fallback = normalized(raw)
        alignment = (unit[:, None] @ L).square().sum((1, 2))
        rank = L.shape[1]**2 / (L.mT @ L).square().sum((1, 2))
        report[arm] = dict(alignment=float(alignment.masked_fill(fallback.flatten(), 1)[keep].mean()),
                           participation_ratio=float(rank.masked_fill(fallback.flatten(), L.shape[1]).mean()),
                           fallback=float(fallback.float().mean()),
                           norm_quantiles=torch.quantile(raw.flatten(1).norm(dim=1),
                                                        y.new_tensor([0., .01, .5, 1.])).tolist())
    (root/'validation.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report)


if __name__ == '__main__':
    validate(Path(sys.argv[1]))
