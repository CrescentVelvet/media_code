"""Infer H+ depth from the 40 training frames only, never the holdouts."""
import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import struct
import sys
import time

import numpy as np


def training(folder):
    split = json.loads((folder/'split.json').read_bytes())
    ids = {x['index'] for x in split['train']}
    assert len(ids) == 40 and ids.isdisjoint(x['index'] for x in split['hold'])
    data = (folder/'input.bin').read_bytes()
    magic, n, m, side = struct.unpack_from('<8siii', data)
    assert (magic, n, side) == (b'IGSINP01', 40, 336) and m >= 24
    cams = np.frombuffer(data, '<f4', n*27, 20).reshape(n, 27).astype('f8')
    poses = cams[:, :16].reshape(n, 4, 4)
    K = cams[:, 16:25].reshape(n, 3, 3)
    rgb = np.frombuffer(data, 'u1', n*side*side*3, 20+n*108).reshape(n, side, side, 3)
    xyz = np.frombuffer(data, '<f4', offset=20+n*108+rgb.size).reshape(m, 3).astype('f8')
    return poses, K, rgb, xyz


def originals(folder, rgb):
    raw = folder/json.loads((folder/'split.json').read_bytes())['clip']/'raw'
    for i, ref in enumerate(rgb):
        data = (raw/f'raw_{i:04d}.rgb').read_bytes()
        assert struct.unpack_from('<4I', data) == (0x31424752, 1008, 1008, 3)
        im = np.frombuffer(data, 'u1', offset=16).reshape(1008, 1008, 3)
        np.testing.assert_array_equal((im.reshape(336,3,336,3,3).sum((1,3))+4)//9, ref)
        yield im.copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--repo', type=Path, default=Path.home()/'repos/ml-depth-pro-2')
    parser.add_argument('--weights', type=Path, default=Path.home()/'model/depth_pro_2')
    args = parser.parse_args()
    import torch
    sys.path.insert(0, str(args.repo/'src'))
    from depth_pro_2 import PRESETS, create_model_and_transforms
    cfg = dataclasses.replace(PRESETS['depthpro2-h'],
        checkpoint_uri=str(args.weights/'depthpro2-h-eivtm5w7m5.pt'),
        fov_checkpoint_uri=str(args.weights/'depthpro2-fov-ew55zg4kq7.pt'))
    start = time.perf_counter()
    model, transform = create_model_and_transforms(cfg, device='cuda')
    torch.cuda.synchronize()
    load = time.perf_counter()-start
    print('H+ loaded', load, flush=True)
    windows = [0, 8, 15, 23, 30]
    with torch.inference_mode():
        for case in ('004', '034', '037'):
            p = args.root/case
            _, K, rgb, _ = training(p)
            fx = K[:,0,0]*3
            assert np.allclose(fx, fx[0], rtol=1e-4)
            images = list(originals(p, rgb))
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            clips = []
            for first in windows:
                batch = torch.stack([transform(x) for x in images[first:first+10]])
                inv = model.infer(batch, f_px=float(fx[0]))['inverse_depth'].float().cpu().numpy()
                assert np.isfinite(inv).all() and (inv >= 0).all()
                z = np.divide(fx[0]/1008., inv, out=np.zeros_like(inv), where=inv>0)
                # Same central pixel as the 3x3 area target. Do not mix across edges.
                clips.append(z.reshape(10,1008,1008)[:,1::3,1::3].copy())
            torch.cuda.synchronize()
            stats = dict(case=case, model='depthpro2-h', windows=windows, loadSec=load,
                         inferSec=time.perf_counter()-start, peakGiB=torch.cuda.max_memory_allocated()/2**30,
                         inputSHA256=hashlib.sha256((p/'input.bin').read_bytes()).hexdigest())
            print(stats, flush=True)
            np.save(p/'clips.npy', np.stack(clips))
            (p/'depth.json').write_text(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
