"""Measure opacity and depth dispersion on the same registered rays as PSNR."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def audit(folder, cameras, boxes):
    import torch
    from gsplat import rasterization
    body = (folder/'scene.ply').read_bytes()
    if hashlib.sha256(body).hexdigest() != json.loads((folder/'scores.json').read_bytes())['sha256']:
        raise ValueError(f'Stale scores for {folder}')

    def tensor(x):
        return torch.tensor(x, device='cuda', dtype=torch.float32)

    g = tensor(np.frombuffer(body.split(b'end_header\n', 1)[1], '<f4').reshape(-1, 62))
    xyz = g[:, :3].contiguous()
    frames = json.loads((folder.parent/'registration.json').read_bytes())
    for reg, pose, intr, box in zip(frames, cameras['c2w'], cameras['K'], boxes, strict=True):
        view = tensor(np.linalg.inv(pose))
        # Depth moments share the renderer's real alpha-compositing weights.
        z = xyz @ view[2, :3] + view[2, 3]
        features = torch.stack((z, z*z, torch.ones_like(z)), dim=1)
        image, alpha, _ = rasterization(
            xyz, g[:, 58:62].contiguous(), g[:, 55:58].exp(), g[:, 54].sigmoid(),
            features, view[None], tensor(intr[None]), 336, 336,
            rasterize_mode='antialiased', eps2d=.1, packed=False)
        alpha = alpha[0, :, :, 0]
        if not torch.isfinite(image).all() or (image[0, :, :, 2]-alpha).abs().max() > .0001:
            raise ValueError(f'Bad visibility weights for {folder}')
        moments = image[0, :, :, :2]/alpha.clamp_min(1e-6)[..., None]
        mean, second = moments.unbind(-1)
        cv = (second-mean.square()).clamp_min(0).sqrt()/mean.clamp_min(1e-6)
        a, cv = alpha.cpu().numpy(), cv.cpu().numpy()
        x, y, r, b = box
        for region, crop in [('inner', np.s_[17:-17, 17:-17]), ('face', np.s_[y:b, x:r])]:
            op, disp = a[crop], cv[crop]
            visible = op >= .9
            if not visible.any():
                raise ValueError(f'No visible pixels in {folder}')
            yield dict(case=folder.parent.name, run=folder.name, frame=reg['frame'], region=region,
                       pixels=op.size, alphaMean=round(float(op.mean()), 7),
                       lowAlphaPct=round(100*float((~visible).mean()), 6),
                       spreadPct=round(100*float((disp[visible] > .2).mean()), 6),
                       spreadMedian=round(float(np.median(disp[visible])), 7))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--cached-gsplat', action='store_true')
    parser.add_argument('--runs', nargs='+', default=['Z', 'P', 'M', 'G', 'H', 'U'])
    args = parser.parse_args()
    if args.cached_gsplat:
        import torch
        import gsplat_cuda
        sys.modules['gsplat.csrc'] = gsplat_cuda
    boxes = json.loads((Path(__file__).resolve().parents[1]/'face9050/face_boxes.json').read_bytes())
    rows = []
    for case in ('004', '034', '037'):
        root = args.root/case
        with np.load(root/'extra.npz') as data:
            for run in args.runs:
                rows.extend(audit(root/run, data, boxes[case]))
    with (args.root/'visibility.csv').open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} visibility measurements')


if __name__ == '__main__':
    main()
