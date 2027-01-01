"""Evaluate capture and idle refinement at 480² against original held-out RGB."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'raster9050'))
from score_detail import references


@torch.no_grad()
def score(root, originals, *, controls=False):
    from gsplat import rasterization
    boxes = json.loads((HERE/'background_boxes.json').read_bytes())

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device='cuda')

    def db(mse):
        return round(float(-10*np.log10(max(mse.mean(), 1.e-12))), 7)

    for case, rects in boxes.items():
        targets = list(references(root, originals, case, 480))
        mask = np.zeros((5,480,480), bool)
        for i, (regions, target) in enumerate(zip(rects, targets, strict=True)):
            for x,y,r,b in np.rint(np.array(regions)*480/336).astype(int):
                mask[i,y:b,x:r] = True
            x,y,r,b = target[-1]
            assert not mask[i,y:b,x:r].any() and mask[i].mean()>.15
        gt = np.stack([t[3] for t in targets])/255.
        for marker in sorted((root/case).glob('*/ok')):
            base = marker.parent
            paths = [base/'scene.ply', *sorted(base.glob('refine*.ply'))]
            if controls:
                paths = [base/(p.parent.name+'.ply') for p in sorted((base/'controls').glob('*/scores.json'))]
            for path in paths:
                if controls:
                    dest = base/'controls'/path.stem
                else:
                    dest = base if path.stem=='scene' else base/path.stem.replace('refine','step')
                if not (dest/'scores.json').exists():
                    raise ValueError(f'Run score_geometry.py first for {path}')
                raw = path.read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                assert json.loads((dest/'scores.json').read_bytes())['sha256'] == digest
                a = tensor(np.frombuffer(raw.split(b'end_header\n',1)[1], '<f4').reshape(-1,62).copy())
                sh = torch.cat([a[:,6:9,None], a[:,9:54].reshape(-1,3,15)], 2).transpose(1,2).contiguous()
                rgb, _, _ = rasterization(
                    a[:,:3].contiguous(), a[:,58:62].contiguous(), a[:,55:58].exp(), a[:,54].sigmoid(),
                    sh, tensor(np.stack([t[1] for t in targets])), tensor(np.stack([t[2] for t in targets])),
                    480,480, sh_degree=3, rasterize_mode='antialiased', eps2d=.1, packed=False)
                err = ((rgb.clamp(0,1).cpu().numpy()-gt)**2).mean(-1)
                if not np.isfinite(err).all():
                    raise ValueError(path)
                rows = []
                for i,(frame,_,_,_,(x,y,r,b)) in enumerate(targets):
                    rows.append(dict(frame=frame, full=db(err[i]), face=db(err[i,y:b,x:r]),
                                     background=db(err[i][mask[i]])))
                (dest/'detail480.json').write_text(json.dumps(dict(sha256=digest,frames=rows),allow_nan=False))
                print(case, base.name, path.stem, *(round(np.mean([row[k] for row in rows]),3)
                      for k in ('full','face','background')), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('originals', type=Path)
    parser.add_argument('--cached-gsplat', action='store_true')
    parser.add_argument('--controls', action='store_true', help='Only score matched score_local.py exports')
    args = parser.parse_args()
    if args.cached_gsplat:
        import gsplat_cuda
        sys.modules['gsplat.csrc'] = gsplat_cuda
    score(args.root, args.originals, controls=args.controls)
