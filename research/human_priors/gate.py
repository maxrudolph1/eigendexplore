"""Verify all six paired runs before scheduling the next stage."""
import json
import math
import sys
from pathlib import Path

import torch


def gate(stage, updates):
    reference = None
    for arm in ('IID', 'EigenDExplore', 'P', 'T', 'DP', 'DT'):
        run = stage/arm
        assert int((run/'complete').read_text()) == updates
        assert float((run/'ratio-error').read_text()) <= 1e-4
        rows = [json.loads(r) for r in (run/'progress.jsonl').read_text().splitlines()]
        assert rows[-1]['update'] == updates
        assert all(math.isfinite(v) for row in rows for v in row.values())
        assert all(row['collection_fps'] > 0 and row['fallback'] < 1 for row in rows)
        for n in [0, updates]:
            ck = torch.load(run/f'update-{n}.pth', map_location='cpu', weights_only=False)
            assert ck['epoch'] == n and ck['frame'] == n*49152
            actor = {k: v for k,v in ck['model'].items() if 'eigendexplore' not in k}
            assert all(torch.isfinite(v).all() for v in actor.values())
            if n == 0:
                if reference is None:
                    reference = actor
                torch.testing.assert_close(actor, reference, atol=0, rtol=0)
            else:
                assert any('mu.weight' in k and not torch.equal(v, reference[k]) for k,v in actor.items())
        print(arm, rows[-1])


if __name__ == '__main__':
    gate(Path(sys.argv[1]), int(sys.argv[2]))
