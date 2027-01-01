"""Score unseen cameras, background coverage and depth spread on phone PLYs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'face9050'))
from measure import analyze, read, studio


def background(boxes, faces):
    mask = np.zeros((5, 336, 336), bool)
    for i, (rects, face) in enumerate(zip(boxes, faces, strict=True)):
        for x, y, r, b in rects:
            assert 0 <= x < r <= 336 and 0 <= y < b <= 336
            mask[i, y:b, x:r] = True
        x, y, r, b = face
        assert not mask[i, y:b, x:r].any() and mask[i].mean() > .15
    return mask


@torch.no_grad()
def depth_maps(ply, cameras):
    # Same antialiased rasterization as score_studio, but composite depth
    # moments rather than SH3. These are geometry proxies, not GT depths.
    t = studio.tensor
    g = t(np.frombuffer(ply.read_bytes().split(b'end_header\n', 1)[1], '<f4').reshape(-1, 62))
    xyz = g[:, :3].contiguous()
    w2c = t(np.linalg.inv(cameras[0][-5:]))
    depth = xyz @ w2c[:, 2, :3].T + w2c[:, 2, 3]
    z = depth.T.contiguous()
    features = torch.stack((z, z*z, torch.ones_like(z)), dim=-1)
    image, alpha, _ = studio.rasterization(
        xyz, g[:, 58:62].contiguous(), g[:, 55:58].exp(), g[:, 54].sigmoid(),
        features, w2c, t(cameras[1][-5:]), 336, 336,
        rasterize_mode='antialiased', eps2d=.1, packed=False)
    assert torch.isfinite(image).all() and (image[..., 2] - alpha[..., 0]).abs().max() < .0001
    mu, second = (image[..., :2]/alpha.clamp_min(1e-6)).unbind(-1)
    spread = (second-mu.square()).clamp_min(0).sqrt()/mu.clamp_min(1e-6)
    return mu, alpha[..., 0], spread


def audit(ply, cameras, mask, out):
    mu, alpha, spread = depth_maps(ply, cameras)
    # A thin, wrongly near layer may be visible even at high alpha. Only
    # count it when it is also wrong in the held-out RGB. Not depth GT.
    padded = torch.nn.functional.pad(mu[:, None], (3, 3, 3, 3), mode='replicate')
    patches = padded.unfold(2, 7, 1).unfold(3, 7, 1)
    local = patches.flatten(-2).median(-1).values.squeeze(1)
    near = ((mu > 0) & (mu < .8*local)).cpu().numpy()
    a, cv = alpha.cpu().numpy(), spread.cpu().numpy()
    rows = []
    for i, box in enumerate(mask):
        mse = np.load(out/f'mse_{i+40}.npy')
        visible = box & (a[i] >= .9)
        assert visible.any() and mse.shape == box.shape
        rows.append(dict(background=-10*np.log10(max(1.e-12, mse[box].mean(dtype=np.float64))),
                         pixels=int(box.sum()), lowAlpha=100*(1-visible.sum()/box.sum()),
                         low70=100*(a[i][box] < .7).mean(),
                         nearError=100*(near[i] & (a[i] >= .5) & (mse > .08**2))[box].mean(),
                         mixedError=100*((cv[i] > .2) & (a[i] >= .9) & (mse > .08**2))[box].mean(),
                         spread=100*(cv[i][visible] > .2).mean(), medianCV=float(np.median(cv[i][visible]))))
    return rows


def score(root, tags, dest):
    faces = read(HERE.parent/'face9050/face_boxes.json')
    bounds = HERE / 'background_boxes.json'
    for case, rects in read(bounds).items():
        folder = root/case
        mask = background(rects, faces[case])
        c2w, k, rgb = studio.read_input(folder/'input.bin')
        with np.load(folder/'extra.npz') as e:
            source = (np.concatenate([c2w, e['c2w']]), np.concatenate([k, e['K']]),
                      torch.cat([rgb, studio.tensor(e['rgb']) / 255.]))
        reg = read(folder/'registration.json')
        assert [x['frame'] for x in reg] == [x['index'] for x in read(folder/'split.json')['hold']]
        for ok in sorted(folder.glob('*/ok')):
            base = ok.parent
            if tags and base.name not in tags:
                continue
            assert read(base/'record.json')['cameras'] == 40
            files = [base/'scene.ply'] + sorted(base.glob('refine*.ply'))
            for ply in files:
                level = ply.stem.replace('refine', 'step')
                out = dest/case/base.name
                if level != 'scene':
                    out /= level
                out.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256(ply.read_bytes()).hexdigest()
                metric = out/'geometry.json'
                key = digest + ':' + hashlib.sha256(bounds.read_bytes()).hexdigest()
                if not ((out/'scores.json').exists() and read(out/'scores.json')['sha256'] == digest
                        and (out/'regions.json').exists() and (out/'mse_44.npy').exists()):
                    with tempfile.TemporaryDirectory() as tmp:
                        shutil.copyfile(ply, Path(tmp)/'scene.ply')
                        shutil.copyfile(base/'cameras.json', Path(tmp)/'cameras.json')
                        analyze(Path(tmp), source, out, faces[case], reg)
                cached = read(metric) if metric.exists() else {}
                if cached.get('key') == key and cached.get('version') == 2:
                    continue
                rows = audit(ply, source, mask, out)
                metric.write_text(json.dumps(dict(key=key, version=2, frames=rows), allow_nan=False))
                print(case, base.name, level, *(round(np.mean([x[k] for x in rows]), 3)
                      for k in ('background','lowAlpha','spread')), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('tags', nargs='*')
    parser.add_argument('--dest', type=Path)
    parser.add_argument('--cached-gsplat', action='store_true')
    args = parser.parse_args()
    if args.cached_gsplat:
        import gsplat_cuda
        sys.modules['gsplat.csrc'] = gsplat_cuda
    score(args.root, args.tags, args.dest or args.root)
