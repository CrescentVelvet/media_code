"""Score both 103 models at both sets of unmodified held-out cameras."""
import argparse
from pathlib import Path
import runpy

import numpy as np
import torch

from collect_stream import read, save

bench = runpy.run_path(str(Path(__file__).with_name('130b_score_captures.py')))
studio, db = bench['studio'], bench['db']


@torch.no_grad()
def compare(root, arms):
    # Both front ends use the same AR world frame. Do not optimize the
    # test cameras, fit a similarity or perform per-image alignment here.
    rows = []
    focus, bg = bench['masks'](read(bench['REGIONS'])['103'],336)
    original = None
    poses = {}
    for source in arms:
        with np.load(root/source/'103/extra.npz') as data:
            poses[source] = data['c2w']
    # Symmetric perturbation check only. This is not a ground truth pose.
    mid = (poses[arms[0]] + poses[arms[1]]) / 2.
    u, _, vt = np.linalg.svd(mid[:,:3,:3])
    mid[:,:3,:3] = u @ vt
    assert np.all(np.linalg.det(mid[:,:3,:3]) > .9999)
    poses['mid'] = mid
    for source,cameras in poses.items():
        folder = root/(arms[0] if source=='mid' else source)/'103'
        with np.load(folder/'extra.npz') as data:
            k, gt = data['K'], data['rgb']
        frames = [r['frame'] for r in read(folder/'registration.json')]
        if original is None:
            original = frames,gt,k
        assert len(frames)==5 and frames==original[0]
        np.testing.assert_array_equal(gt,original[1])
        np.testing.assert_allclose(k,original[2],atol=1.e-5)
        for arm in arms:
            for export in ('scene','refine240'):
                path = root/arm/'103'/'S'/(export+'.ply')
                blob = path.read_bytes().split(b'end_header\n',1)[1]
                g = studio.tensor(np.frombuffer(blob,'<f4').reshape(-1,62))
                pred = bench['render'](g,cameras,k,336)
                mse = np.mean((pred-gt/255.)**2,axis=-1)
                for i,frame in enumerate(frames):
                    rows.append(dict(cameras=source,arm=arm,export=export,frame=frame,
                                     full336=db(mse[i]),subject336=db(mse[i][focus[i]]),
                                     background336=db(mse[i][bg[i]])))
                print(source,arm,export,*(round(np.mean([x[key] for x in rows[-5:]]),3)
                      for key in ('full336','subject336','background336')))
    save(root/'summary'/'cross.csv',rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('arms',nargs=2)
    args = parser.parse_args()
    compare(args.root,args.arms)
