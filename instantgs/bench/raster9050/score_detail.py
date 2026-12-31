"""Render both fine models at 432px against the original registered holdouts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


def area432(raw):
    # Independent integer area filter for the 7:3 ratio, no interpolated 336px targets.
    x = np.arange(432)*7
    i = x[:, None]//3 + np.arange(3)
    w = np.minimum(x[:, None]+7, 3*i+3)-np.maximum(x[:, None], 3*i)
    tmp = np.einsum('yixc,yi->yxc', raw[i].astype('i4'), w.astype('i4'))
    return ((np.einsum('yxic,xi->yxc', tmp[:, i], w.astype('i4'))+24)//49).astype('u1')


def references(root, original, case):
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
            K[:2] *= 432/336
            yield frame, np.linalg.inv(data['c2w'][j]), K, area432(image), np.rint(
                np.array(boxes[j])*432/336).astype(int)


def score(root, source, case):
    import torch
    from gsplat import rasterization
    from PIL import Image

    def tensor(x):
        return torch.tensor(x, device='cuda', dtype=torch.float32)

    def db(mse):
        return round(float(-10*np.log10(max(mse.mean(), 1e-12))), 7)

    targets = list(references(root, source, case))
    for key, side in [('Lo', 336), ('Hi', 432), ('L0', 336), ('H0', 432), ('Guard', 432)]:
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
                sh, tensor(view[None]), tensor(K[None]), 432, 432,
                sh_degree=3, rasterize_mode='antialiased', eps2d=.1, packed=False)
            pixels = pred[0].clamp(0, 1).cpu().numpy()
            mse = ((pixels.astype('f8')-rgb/255.)**2).mean(-1)
            if not np.isfinite(mse).all() or not (0 <= x < r <= 432 and 0 <= y < b <= 432):
                raise ValueError('Invalid rendered image or crop')
            Image.fromarray(rgb).save(root/case/f'ref432_{frame}.png')
            Image.fromarray(np.rint(pixels*255).astype('u1')).save(folder/f'out432_{frame}.png')
            yield dict(case=case, run=key, trainSide=side, frame=frame, full=db(mse), face=db(mse[y:b, x:r]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('--cached-gsplat', action='store_true')
    args = parser.parse_args()
    if args.cached_gsplat:
        import sys
        import torch
        import gsplat_cuda
        sys.modules['gsplat.csrc'] = gsplat_cuda
    rows = [row for case in ('004', '034', '037') for row in score(args.root, args.source, case)]
    with (args.root/'detail432.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print('Verified and scored', len(rows), '432px renders')


if __name__ == '__main__':
    main()
