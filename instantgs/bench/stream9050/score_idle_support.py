"""Compare depth spread at identical background pixels across idle snapshots."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

from collect_stream import read, save
from score_geometry import HERE, background, depth_maps


@torch.no_grad()
def score(root, groups, *, first=False):
    faces = read(HERE.parent/'face9050/face_boxes.json')
    rows = []
    for case, rects in read(HERE/'background_boxes.json').items():
        folder = root/case
        boxes = background(rects, faces[case])
        with np.load(folder/'extra.npz') as data:
            cameras = data['c2w'], data['K']
        frames = [r['index'] for r in read(folder/'split.json')['hold']]
        for group in groups:
            if first:
                # The controls can differ by scene (e.g. the default curve
                # is already one of the tested endpoints).
                group = ''.join(k for k in group if (folder/k/'ok').is_file())
                if len(group)<2:
                    continue
            samples = []
            common = boxes.copy()
            for tag in group:
                for step in ((0,) if first else (0, 80, 160, 240)):
                    base = folder/tag
                    ply = base/(f'refine{step}.ply' if step else 'scene.ply')
                    scores = base/f'step{step}' if step else base
                    assert hashlib.sha256(ply.read_bytes()).hexdigest() == read(scores/'scores.json')['sha256']
                    _, alpha, cv = depth_maps(ply, cameras)
                    mse = np.stack([np.load(scores/f'mse_{i+40}.npy') for i in range(5)])
                    common &= alpha.cpu().numpy() >= .9
                    samples.append((tag, step, cv.cpu().numpy(), mse))
            for tag, step, cv, mse in samples:
                for j, mask in enumerate(common):
                    assert mask.any() and np.isfinite(cv[j][mask]).all()
                    mixed = cv[j][mask] > .2
                    wrong = mse[j][mask] > .08**2
                    rows.append(dict(case=case, group=group, run=tag, extra=step, frame=frames[j],
                                     pixels=int(mask.sum()), mixed=round(100*mixed.mean(),6),
                                     mixedWrong=round(100*(mixed & wrong).mean(),6)))
    if not rows:
        raise ValueError('No matching trials')
    save(root/('common_first.csv' if first else 'common.csv'), rows)
    print(len(rows), 'fixed-support comparisons')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--groups', nargs='+', default=['ABCDE','PQ'])
    parser.add_argument('--first', action='store_true', help='Compare first displays on identical pixels')
    parser.add_argument('--cached-gsplat', action='store_true')
    args = parser.parse_args()
    if args.cached_gsplat:
        import gsplat_cuda
        sys.modules['gsplat.csrc'] = gsplat_cuda
    score(args.root, args.groups, first=args.first)
