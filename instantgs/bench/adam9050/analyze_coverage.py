"""Dry run of angle-based frame thinning on registered Studio training poses."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def angles(a, b):
    return np.degrees(np.arccos(np.clip(a @ b.T, -1, 1)))


def scan(root, case, run):
    scene = root / case
    p = scene / run
    cams = read(p/'cameras.json')['cameras']
    front = read(p/'front.json')
    t = read(p/'training.json')
    split = read(scene/'split.json')
    if ([c['view'] for c in cams] != list(range(40)) or front['igsFrames'] != list(range(40))
            or len(split['train']) != 40 or t['seedViews'] != 40):
        raise ValueError(f'Unexpected input in {p}')
    poses = np.array([c['c2w'] for c in cams]).reshape(-1, 4, 4)
    eyes, axes = poses[:, :3, 3], unit(poses[:, :3, 2])
    proj = np.eye(3) - axes[:, :, None]*axes[:, None, :]
    center = np.linalg.solve(proj.sum(0), (proj @ eyes[..., None]).sum(0).ravel())
    if not np.all(np.sum(axes*(center-eyes), axis=1) > 0):
        raise ValueError('Convergence center behind camera')
    orbit = unit(eyes-center)
    with np.load(scene/'extra.npz') as data:
        held = unit(data['c2w'][:, :3, 3]-center)
    dist = angles(orbit, orbit)
    for gap in [0, 1, 2, 3, 4, 5]:
        keep = [0]
        for j in range(1, len(orbit)-1):
            if dist[keep[-1], j] >= gap:
                keep.append(j)
        keep.append(len(orbit)-1)
        nearest = np.min(angles(held, orbit[keep]), axis=1)
        yield dict(case=case, run=run, gap=gap, kept=len(keep),
                   adjacentMedian=round(float(np.median(np.diag(dist, 1))), 4),
                   adjacentMax=round(float(np.max(dist[keep[:-1], keep[1:]])), 4),
                   holdMean=round(float(nearest.mean()), 4), holdMax=round(float(nearest.max()), 4),
                   frontMs=front['totalMs'], matchMs=front['matchingMs'], sfmMs=front['sfmMs'],
                   baMs=front['baMs'], preprocMs=t['preprocMs'], seeds=t['initialGaussians'],
                   landmarks=t['landmarks'], trainIndices=' '.join(map(str, keep)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--run', default='Y')
    args = parser.parse_args()
    rows = [r for case in ('004', '034', '037') for r in scan(args.root, case, args.run)]
    with (args.root/'coverage.csv').open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(*(r[q] for q in ['case','gap','kept','adjacentMedian','adjacentMax','holdMean','holdMax']))


if __name__ == '__main__':
    main()
