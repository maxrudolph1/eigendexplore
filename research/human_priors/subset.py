"""Reconstruct the 408-recording split from a larger compatible 6 Hz archive."""
import csv
import hashlib
import json
import sys
from pathlib import Path


def subset(manifest, archive, output, hand='allegro', id_column='recording_id'):
    if hand not in ('allegro', 'wuji', 'sharpa'):
        raise ValueError(hand)
    with manifest.open() as stream:
        ids = {row[id_column] for row in csv.DictReader(stream)}
    meta = json.loads((archive/'split.json').read_text())
    assert len(ids) == 408 and ids <= meta['episodes'].keys()
    assert meta['hz'] == 6 and meta['seed'] == 42
    val = set(sorted(ids, key=lambda uid: hashlib.sha256(f'42:{uid}'.encode()).digest())[:61])
    split = {uid: 'val' if uid in val else 'train' for uid in sorted(ids)}
    for uid, group in split.items():
        for folder in ('joints' if hand == 'allegro' else 'keypoints', 'landmarks'):
            dst = output/folder/group/f'{uid}.npz'
            dst.parent.mkdir(parents=True, exist_ok=True)
            src = archive/folder/meta['episodes'][uid]/dst.name
            dst.symlink_to(src.resolve(strict=True))
    if hand != 'allegro':
        meta['hand'] = hand
    meta['episodes'] = split
    (output/'split.json').write_text(json.dumps(meta, indent=2))


if __name__ == '__main__':
    subset(*map(Path, sys.argv[1:4]), *sys.argv[4:])
