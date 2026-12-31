"""Render fine models at the same scale against registered original holdouts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


def area(raw, side):
    # Independent overlap integral in units of 1/side of an original pixel.
    if side not in (432, 480):
        raise ValueError(side)
    x = np.arange(side)*1008
    i = x[:, None]//side + np.arange(3)
    w = np.minimum(x[:, None]+1008, side*(i+1))-np.maximum(x[:, None], side*i)
    assert np.all(w.sum(axis=1) == 1008)
    tmp = np.einsum('yixc,yi->yxc', raw[i].astype('i4'), w.astype('i4'))
    return ((np.einsum('yxic,xi->yxc', tmp[:, i], w.astype('i4'))+1008**2//2)//1008**2).astype('u1')


def area432(raw):
    return area(raw, 432)


def references(root, original, case, side=432):
    d = root/case
    split = json.loads((d/'split.json').read_bytes())
    frames = [r['index'] for r in split['hold']]
    boxes = json.loads((Path(__file__).resolve().parents[1]/'face9050/face_boxes.json').read_bytes())[case]
    if len(set(frames)) != 5 or set(frames).intersection(r['index'] for r in split['train']):
        raise ValueError('Expected five distinct holdouts')
    with np.load(d/'extra.npz') as data:
        for j, frame in enumerate(frames):
            raw = (original/case/'registration_raw'/f'raw_{frame:04d}.rgb').read_bytes()
            if struct.unpack_from('<4I', raw) != (0x31424752, 1008, 1008, 3):
                raise ValueError('Unexpected RGB1 header')
            image = np.frombuffer(raw, 'u1', offset=16).reshape(1008, 1008, 3)
            old = (image.reshape(336, 3, 336, 3, 3).sum((1, 3))+4)//9
            np.testing.assert_array_equal(old, data['rgb'][j])
            K = data['K'][j].copy()
            K[:2] *= side/336
            yield frame, np.linalg.inv(data['c2w'][j]), K, area(image, side), np.rint(
                np.array(boxes[j])*side/336).astype(int)


def score(root, source, case, *, pixels=432, variants=None):
    import torch
    from gsplat import rasterization
    from PIL import Image

    def tensor(x):
        return torch.tensor(x, device='cuda', dtype=torch.float32)

    def db(mse):
        return round(float(-10*np.log10(max(mse.mean(), 1e-12))), 7)

    targets = list(references(root, source, case, pixels))
    for key, side in variants or [('Lo', 336), ('Hi', 432), ('L0', 336), ('H0', 432), ('Guard', 432)]:
        folder = root/case/key
        t = json.loads((folder/'training.json').read_bytes())
        digest = json.loads((folder/'scores.json').read_bytes())['sha256']
        ply = (folder/'scene.ply').read_bytes()
        if (hashlib.sha256(ply).hexdigest() != digest or t['highSide'] != side
                or t['steps'] != 1600 or t['imTargetBytes'] != 40*16*(84**2+168**2+side**2)):
            raise ValueError(f'Invalid fine model {folder}')
        a = tensor(np.frombuffer(ply.split(b'end_header\n', 1)[1], '<f4').reshape(-1, 62))
        sh = torch.cat([a[:, 6:9, None], a[:, 9:54].reshape(-1, 3, 15)], 2).transpose(1, 2).contiguous()
        for frame, view, K, rgb, (x, y, r, b) in targets:
            pred, _, _ = rasterization(
                a[:, :3].contiguous(), a[:, 58:62].contiguous(), a[:, 55:58].exp(), a[:, 54].sigmoid(),
                sh, tensor(view[None]), tensor(K[None]), pixels, pixels,
                sh_degree=3, rasterize_mode='antialiased', eps2d=.1, packed=False)
            rendered = pred[0].clamp(0, 1).cpu().numpy()
            mse = ((rendered.astype('f8')-rgb/255.)**2).mean(-1)
            if not np.isfinite(mse).all() or not (0 <= x < r <= pixels and 0 <= y < b <= pixels):
                raise ValueError('Invalid rendered image or crop')
            Image.fromarray(rgb).save(root/case/f'ref{pixels}_{frame}.png')
            Image.fromarray(np.rint(rendered*255).astype('u1')).save(folder/f'out{pixels}_{frame}.png')
            yield dict(case=case, run=key, trainSide=side, frame=frame, full=db(mse), face=db(mse[y:b, x:r]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('--dense', action='store_true', help='Evaluate G/H/U on a 480px canvas')
    parser.add_argument('--cached-gsplat', action='store_true')
    args = parser.parse_args()
    if args.cached_gsplat:
        import sys
        import torch
        import gsplat_cuda
        sys.modules['gsplat.csrc'] = gsplat_cuda
    pixels = 480 if args.dense else 432
    variants = [('G', 432), ('H', 432), ('U', 480)] if args.dense else None
    rows = [row for case in ('004', '034', '037')
            for row in score(args.root, args.source, case, pixels=pixels, variants=variants)]
    with (args.root/f'detail{pixels}.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print('Verified and scored', len(rows), f'{pixels}px renders')


if __name__ == '__main__':
    main()
