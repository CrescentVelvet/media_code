"""Diagnose a fixed 004 regression offline. Never use the holdout for training."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch
from gsplat import rasterization
from verify_exports import vertices

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'im9050'))
from score_studio import tensor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline', type=Path)
    p.add_argument('--cached-gsplat', action='store_true')
    args = p.parse_args()
    if args.cached_gsplat:
        import gsplat_cuda
        sys.modules['gsplat.csrc'] = gsplat_cuda
    root = args.baseline/'004'
    with np.load(root/'extra.npz') as e:
        view = tensor(np.linalg.inv(e['c2w'][-1:]))
        k = tensor(e['K'][-1:])
        gt = tensor(e['rgb'][-1:])/255
    points = tensor(vertices(root/'A1'))
    sh = torch.cat([points[:, 6:9, None], points[:, 9:54].reshape(-1, 3, 15)], 2)
    opacity = points[:, 54].sigmoid().detach().requires_grad_(True)

    def render(alpha):
        image, _, meta = rasterization(
            points[:, :3].contiguous(), points[:, 58:62].contiguous(), points[:, 55:58].exp(),
            alpha, sh.transpose(1, 2).contiguous(), view, k, 336, 336,
            sh_degree=3, rasterize_mode='antialiased', eps2d=.1, packed=False)
        return (image.clamp(0, 1)-gt).square().mean(-1), meta

    err, meta = render(opacity)
    # Select by first-order contribution to the excess error in the top strip,
    # then check causality by actually re-rendering without this one vertex.
    err[0, :42, 84:210].sum().backward()
    with torch.no_grad():
        index = int((opacity.grad*opacity).argmax())
        print('PLY row (zero based)', index, 'opacity', float(opacity[index]))
        for key in ('depths', 'means2d', 'radii'):
            print(key, meta[key][0, index].tolist())
        opacity[index] = 0
        removed, _ = render(opacity)
        for label, mse in [('A1', err), ('without one point', removed)]:
            print(label, 'full PSNR', -10*float(mse.mean().log10()), 'top SSE', float(mse[0, :42].sum()))


if __name__ == '__main__':
    main()
