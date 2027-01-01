"""Compare depth spread at fixed distant background pixels across mobile runs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from score_geometry import HERE, background, depth_maps, read


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(mu, opacity, cv, far, out):
    rows = []
    for i, mask in enumerate(far):
        a = opacity[i][mask]
        s = cv[i][mask]
        depth = mu[i][mask]
        mse = np.load(out/f'mse_{i+40}.npy')[mask]
        assert np.isfinite(depth).all() and np.isfinite(s).all()
        # Shared denominator. A newly transparent pixel cannot improve farClear.
        clear = (a >= .9) & (s <= .2)
        rows.append(dict(farPixels=int(mask.sum()), farLow=100*(a < .9).mean(),
                         farMixed=100*((a >= .9) & (s > .2)).mean(),
                         farClear=100*clear.mean(), farPSNR=-10*np.log10(max(1.e-12, mse.mean(dtype=np.float64))),
                         farError=100*((~clear) & (mse > .08**2)).mean()))
    return rows


def score(root, reference):
    faces = read(HERE.parent/'face9050/face_boxes.json')
    bounds = HERE / 'background_boxes.json'
    for case, rects in read(bounds).items():
        folder = root/case
        box = background(rects, faces[case])
        ref = reference/case
        assert sha(folder/'extra.npz') == sha(ref/'extra.npz')
        with np.load(folder/'extra.npz') as e:
            cameras = e['c2w'], e['K']
        anchor = ref/'X/scene.ply'
        mu, a, _ = depth_maps(anchor, cameras)
        z = mu.cpu().numpy()
        usable = box & (a.cpu().numpy() >= .9)
        far = np.stack([m & (d >= np.median(d[m])) for m,d in zip(usable,z,strict=True)])
        assert np.all(far.sum(axis=(1,2)) > 1000)
        fixed = hashlib.sha256(far.tobytes()).hexdigest()
        for ok in sorted(folder.glob('*/ok')):
            base = ok.parent
            for ply in [base/'scene.ply', *sorted(base.glob('refine*.ply'))]:
                out = base if ply.stem == 'scene' else base/ply.stem.replace('refine','step')
                if not (out/'geometry.json').exists():
                    continue
                dest = out/'far.json'
                digest = sha(ply)
                key = ':'.join([digest, sha(anchor), fixed])
                if dest.exists() and read(dest)['key'] == key:
                    continue
                assert read(out/'scores.json')['sha256'] == digest
                maps = [x.cpu().numpy() for x in depth_maps(ply, cameras)]
                rows = measure(*maps, far, out)
                dest.write_text(json.dumps(dict(key=key, frames=rows), allow_nan=False))
                print(case, base.name, ply.stem, *(round(np.mean([x[k] for x in rows]), 3)
                      for k in ('farClear','farLow','farPSNR')), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('reference', type=Path, help='Previous retention ablation root (X)')
    parser.add_argument('--cached-gsplat', action='store_true')
    args = parser.parse_args()
    if args.cached_gsplat:
        import gsplat_cuda
        sys.modules['gsplat.csrc'] = gsplat_cuda
    score(args.root, args.reference)
