"""Score exported Studio SH3 PLYs against a fixed 40-camera IGSINP01 dump (gsplat 1.5.3)."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
import torch
from gsplat import rasterization
from torch.nn import functional as F


def tensor(x):
    return torch.tensor(x, device='cuda', dtype=torch.float32)


def read_input(path):
    data = path.read_bytes()
    magic, n, m, w = struct.unpack_from('<8siii', data)
    if (magic, n, w) != (b'IGSINP01', 40, 336) or len(data) != 20+n*(108+3*w*w)+m*12:
        raise ValueError('Expected 40 RGB cameras at 336 square')
    cams = np.frombuffer(data, '<f4', n*27, 20).reshape(n, 27)
    rgb = np.frombuffer(data, 'u1', n*w*w*3, 20+n*108).reshape(n, w, w, 3)
    return cams[:, :16].reshape(n, 4, 4), cams[:, 16:25].reshape(n, 3, 3), tensor(rgb)/255.


def ssim(x, y):
    # RGB, full image including replicated border, Gaussian 11x11 sigma 1.5.
    g = torch.arange(-5, 6, device=x.device).float()
    g = torch.softmax(-g.square()/4.5, dim=0)
    kernel = (g[:, None]*g[None, :]).expand(3, 1, 11, 11).contiguous()

    def blur(t):
        return F.conv2d(F.pad(t, (5, 5, 5, 5), mode='replicate'), kernel, groups=3)

    u, v = blur(x), blur(y)
    cov = blur(x*y) - u*v
    var = (blur(x*x)-u*u).clamp_min(0)+(blur(y*y)-v*v).clamp_min(0)
    return (((2*u*v+.0001)*(2*cov+.0009))/((u*u+v*v+.0001)*(var+.0009))).mean((1, 2, 3))


@torch.no_grad()
def score(folder, c2w, K, rgb, previews=False, *, report_dir=None, inspect=None):
    cameras = json.loads((folder/'cameras.json').read_text())['cameras']
    hold = [4, 12, 20, 28, 36] if len(cameras) == 35 else []
    if len(rgb) > 40:
        if len(cameras) != 40 or len(rgb) != len(c2w) or len(rgb) != len(K):
            raise ValueError('Extra frames require 40 training cameras and matched poses')
        hold = list(range(40, len(rgb)))
    train = [i for i in range(40) if i not in hold]
    if len(train) != len(cameras):
        raise ValueError('Unexpected camera count')
    for i, c in zip(train, cameras):
        np.testing.assert_allclose(np.ravel(c2w[i]), c['c2w'], atol=1e-5)
        np.testing.assert_allclose(np.ravel(K[i]), c['K'], atol=.001)
    raw = (folder/'scene.ply').read_bytes()
    header, data = raw.split(b'end_header\n', 1)
    fields = [s.split()[2] for s in header.decode().splitlines() if s.startswith('property float ')]
    if len(fields) != 62 or fields[54:59] != ['opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0']:
        raise ValueError('Expected Studio SH3 binary PLY')
    vertices = np.frombuffer(data, '<f4').reshape(-1, 62)
    if not np.isfinite(vertices).all():
        raise ValueError('Nonfinite PLY')
    a = tensor(vertices)
    sh = torch.cat([a[:, 6:9, None], a[:, 9:54].reshape(-1, 3, 15)], 2).transpose(1, 2).contiguous()
    predictions = []
    for i in range(0, len(rgb), 4):
        out, _, _ = rasterization(
            a[:, :3].contiguous(), a[:, 58:62].contiguous(), a[:, 55:58].exp(), a[:, 54].sigmoid(),
            sh, tensor(np.linalg.inv(c2w[i:i+4])), tensor(K[i:i+4]), 336, 336,
            sh_degree=3, rasterize_mode='antialiased', eps2d=.1, packed=False)
        predictions.append(out.clamp(0, 1))
    pred = torch.cat(predictions)
    if not torch.isfinite(pred).all():
        raise ValueError('Nonfinite render')
    report_dir = report_dir or folder
    if inspect is not None:
        inspect(pred, rgb, hold)
    if previews:
        from PIL import Image
        for i in hold or [4, 12, 20, 28, 36]:
            for source, path in [(rgb, report_dir.parent/f'gt_{i}.png'), (pred, report_dir/f'view_{i}.png')]:
                Image.fromarray((source[i]*255).round().byte().cpu().numpy()).save(path)
    db = -10*(pred-rgb).square().mean((1, 2, 3)).clamp_min(1e-12).log10()
    sim = ssim(pred.permute(0, 3, 1, 2), rgb.permute(0, 3, 1, 2))
    result = dict(sha256=hashlib.sha256(raw).hexdigest(), points=len(a), hold=hold,
                  perViewPsnr=db.tolist(), perViewSsim=sim.tolist())
    large_error = ((pred-rgb).abs().mean(3) > (32/255)).float().mean((1, 2))*100
    for label, ids in [('train', train), ('held', hold)]:
        if ids:
            result[label+'Psnr'] = db[ids].mean().item()
            result[label+'Ssim'] = sim[ids].mean().item()
            result[label+'ErrorPct'] = large_error[ids].mean().item()
    (report_dir/'scores.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(folder.name, {k: round(v, 5) for k, v in result.items() if isinstance(v, float)}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('runs', nargs='+')
    p.add_argument('--previews', action='store_true', help='Write local reference and SH3 render PNGs')
    p.add_argument('--extra', action='store_true', help='Append held-out raw views registered in extra.npz')
    p.add_argument('--cached-gsplat', action='store_true',
                   help='Use an existing matching gsplat_cuda extension on PYTHONPATH instead of JIT')
    args = p.parse_args()
    if args.cached_gsplat:
        # gsplat 1.5.3 looks for csrc lazily on the first rasterization call.
        import gsplat_cuda
        sys.modules['gsplat.csrc'] = gsplat_cuda
        print('Using', gsplat_cuda.__file__, flush=True)
    source = read_input(args.root/'input.bin')
    if args.extra:
        with np.load(args.root/'extra.npz') as extra:
            source = (np.concatenate([source[0], extra['c2w']]),
                      np.concatenate([source[1], extra['K']]),
                      torch.cat([source[2], tensor(extra['rgb'])/255.]))
    for name in args.runs:
        score(args.root/name, *source, previews=args.previews)
