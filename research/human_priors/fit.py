"""Fit paired EgoStand exploration factors in normalized hand coordinates."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from research.diffusion_bc.data import load


def windows(dataset):
    rows = [run for run in dataset.runs if len(run) >= dataset.length]
    history = np.concatenate([np.lib.stride_tricks.sliding_window_view(
        run[:-8], 4, axis=0).transpose(0, 2, 1) for run in rows])
    target = np.concatenate([run[4:-7] for run in rows])
    index = np.linspace(0, len(dataset)-1, 256, dtype=int)
    h, _, y = dataset.batch(index)
    np.testing.assert_array_equal(history[index], h)
    np.testing.assert_array_equal(target[index], y[:, 0])
    return history, target


def fit(manifest, out):
    split = json.loads(manifest.read_bytes())
    assert Counter(split['episodes'].values()) == {'train': 347, 'val': 61}
    sets, (names, limits) = load(manifest, 4, 0, 8, 1)
    assert len(sets['train']) == 511474
    h, y = windows(sets['train'])
    x = h[:, -1]
    shuffled = np.random.default_rng(42).permutation(y)
    np.testing.assert_allclose(np.cov(y.T), np.cov(shuffled.T), atol=1e-12)
    val, next_pose = windows(sets['val'])
    v = next_pose - val[:, -1]
    keep = np.linalg.norm(v, axis=1) >= 1e-6
    unit = v[keep] / np.linalg.norm(v[keep], axis=1, keepdims=True)
    result = dict(train=len(y), validation=len(v), excluded=int(sum(~keep)),
                  manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    factors = dict(mean=y.mean(0, dtype=np.float64).astype('f'), names=names, limits=limits)
    bases = {}
    for arm, data in [('P', y), ('T', y-x), ('permuted', shuffled-x)]:
        eig, vec = np.linalg.eigh(np.cov(data.T))
        bases[arm] = vec[:, -4:]
        factor = bases[arm] * np.sqrt(eig[-4:])
        factors[arm] = factor.astype('f')
        L = np.sqrt(len(names)) * factor / np.linalg.norm(factor)
        result[arm] = dict(spectrum=eig[::-1].tolist(), retained=eig[-4:].sum()/eig.sum(),
                           alignment=np.square(unit @ L).sum(1).mean(),
                           participation_ratio=len(names)**2 / np.square(L.T @ L).sum())
    result['movement_overlap'] = np.square(bases['T'].T @ bases['permuted']).sum()/4
    np.savez(out/'paired.npz', **factors)
    np.savez(out/'validation.npz', history=val, displacement=v)
    (out/'fit.json').write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == '__main__':
    fit(*map(Path, sys.argv[1:]))
